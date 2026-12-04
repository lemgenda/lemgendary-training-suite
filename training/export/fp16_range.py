"""Bring FP32 ONNX constants into the range the FP16 converter keeps without truncation.

``onnxconverter_common.float16`` maps every nonzero finite constant with
``|x| <= 1e-7`` to ``+-1e-7`` and every one with ``|x| >= 1e4`` to ``+-1e4``, and warns
once per tensor that needs it (thousands of warnings for an LLM). Doing the same mapping
here, explicitly and before conversion, yields the same FP16 graph with no converter
warnings: the values are already inside the range, so the converter has nothing to
truncate.

Infinities: the converter's ``>= 1e4`` check also matches ``+-inf`` (it warns that inf
"will be truncated to 1e4") but then leaves them as inf. LLM graphs hold ``-inf`` causal
mask fills, so they are mapped to ``+-(1e4 - ulp)`` here: in FP16 ``exp(-1e4)`` is 0, so
masking is unchanged, and a fully masked row yields a uniform softmax instead of NaN.
NaN is left unchanged. Only the FP16 copy is affected; the FP32 graph is not modified.
"""

from __future__ import annotations

import logging

import numpy as np
import onnx
from onnx import numpy_helper

logger = logging.getLogger("lemtrain.export.fp16_range")

FP16_MIN_POSITIVE = 1e-7
"""Smallest magnitude the converter keeps (its ``min_positive_val`` default)."""
FP16_MAX_FINITE = 1e4
"""Largest magnitude the converter keeps (its ``max_finite_val`` default)."""

# The converter's checks are inclusive (``<= 1e-7``, ``>= 1e4``), so the replacement
# values sit one float32 step inside the range.
_LOW = np.nextafter(np.float32(FP16_MIN_POSITIVE), np.float32(np.inf))
_HIGH = np.nextafter(np.float32(FP16_MAX_FINITE), np.float32(0.0))


def fp16_safe_array(values: np.ndarray) -> np.ndarray | None:
    """``values`` with out-of-range entries moved inside; None when none are."""
    finite = np.isfinite(values)
    magnitude = np.abs(values)
    too_small = finite & (values != 0) & (magnitude <= FP16_MIN_POSITIVE)
    too_large = ~np.isnan(values) & (magnitude >= FP16_MAX_FINITE)
    if not (too_small.any() or too_large.any()):
        return None
    sign = np.sign(values)
    safe = np.where(too_small, sign * _LOW, values)
    safe = np.where(too_large, sign * _HIGH, safe)
    return safe.astype(np.float32)


def _clamp_tensor(tensor: onnx.TensorProto) -> int:
    """Clamp one FLOAT tensor in place; 1 when it changed, else 0."""
    if tensor.data_type != onnx.TensorProto.FLOAT:
        return 0
    safe = fp16_safe_array(numpy_helper.to_array(tensor))
    if safe is None:
        return 0
    tensor.CopyFrom(numpy_helper.from_array(safe, tensor.name))
    return 1


def _clamp_attribute(attr: onnx.AttributeProto) -> int:
    """Clamp the tensors (and subgraphs) held by one node attribute."""
    if attr.type == onnx.AttributeProto.TENSOR:
        return _clamp_tensor(attr.t)
    if attr.type == onnx.AttributeProto.TENSORS:
        return sum(_clamp_tensor(t) for t in attr.tensors)
    if attr.type == onnx.AttributeProto.GRAPH:
        return clamp_graph_for_fp16(attr.g)
    if attr.type == onnx.AttributeProto.GRAPHS:
        return sum(clamp_graph_for_fp16(g) for g in attr.graphs)
    return 0


def clamp_graph_for_fp16(graph: onnx.GraphProto) -> int:
    """Clamp initializers and constant attributes of ``graph`` (recursively); count changed."""
    changed = sum(_clamp_tensor(t) for t in graph.initializer)
    for node in graph.node:
        changed += sum(_clamp_attribute(attr) for attr in node.attribute)
    return changed


def clamp_model_for_fp16(model: onnx.ModelProto) -> int:
    """Clamp ``model`` in place before FP16 conversion; log and return the changed count."""
    changed = clamp_graph_for_fp16(model.graph)
    if changed:
        logger.info(
            "Clamped %d FP32 constant tensor(s) into the FP16 range [%g, %g] before conversion.",
            changed,
            FP16_MIN_POSITIVE,
            FP16_MAX_FINITE,
        )
    return changed
