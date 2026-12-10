"""Post-training target audit and diagnostic operator guidance.

Implements Pathology 16 (Universal Post-Training Target Audit & Interactive Guidance):
when a training run finishes its epoch budget, this utility audits achieved metrics
against the configured SOTA targets and outputs clear benchmark diagnostics.
"""

from __future__ import annotations

import csv
import logging
import math
from pathlib import Path
from typing import Any

from training.checkpoint.manager import CHECKPOINT_LOAD_ERRORS, safe_load_checkpoint
from training.fid_reeval.ledger import filter_metrics_row_for_fid_provenance
from training.governance.measurement import drop_target_echoes
from training.governance.metrics import (
    DEFAULT_METRIC_DIRECTIONS,
    is_lower_better,
    normalize_metric_name,
)
from training.utils.paths import get_model_hub_dir

logger = logging.getLogger("lemtrain.target_audit")


def _is_metric_higher_better(name: str) -> bool:
    """Return True if higher values indicate improvement."""
    clean = name.lower().replace(" ", "_")
    if clean in DEFAULT_METRIC_DIRECTIONS:
        return DEFAULT_METRIC_DIRECTIONS[clean]
    return not is_lower_better(clean)


def _update_metric_record(
    merged: dict[str, float],
    key: str,
    val: float,
) -> None:
    """Update merged best metrics dictionary with directional comparison."""
    if not math.isfinite(val):
        return
    norm_key = normalize_metric_name(key)
    lower_better = is_lower_better(norm_key)
    if lower_better and (val <= 0.0 or (norm_key == "perplexity" and val <= 1.0)):
        return
    curr = merged.get(norm_key)
    if curr is None or (lower_better and val < curr) or (not lower_better and val > curr):
        merged[norm_key] = val


def _extract_from_metrics_csv(
    hub_dir: Path,
    sota_targets: dict[str, Any] | None,
    merged: dict[str, float],
) -> None:
    """Extract metrics from model hub metrics.csv file."""
    metrics_csv = hub_dir / "metrics.csv"
    if not metrics_csv.exists():
        return
    try:
        with open(metrics_csv, "r", encoding="utf-8", errors="ignore") as f:
            raw_rows = list(csv.DictReader(f))
        rows = [filter_metrics_row_for_fid_provenance(r, hub_dir) for r in raw_rows]
        if sota_targets:
            rows = list(drop_target_echoes(rows, sota_targets, metrics_csv))
        for row in rows:
            for k, v in row.items():
                if not k or v is None or v == "":
                    continue
                try:
                    v_float = float(v)
                except (ValueError, TypeError):
                    continue
                _update_metric_record(merged, k, v_float)
    except (OSError, csv.Error) as exc:
        logger.debug("Failed reading metrics.csv for target audit: %s", exc)


def _extract_from_checkpoint(
    best_pth: Path,
    merged: dict[str, float],
) -> None:
    """Extract best metrics stored inside checkpoint dictionary."""
    if not best_pth.exists():
        return
    try:
        ckpt = safe_load_checkpoint(best_pth, map_location="cpu")
        if not isinstance(ckpt, dict):
            return
        ckpt_best = ckpt.get("best_metrics")
        if not isinstance(ckpt_best, dict):
            return
        for k, v in ckpt_best.items():
            try:
                _update_metric_record(merged, k, float(v))
            except (ValueError, TypeError):
                continue
    except (*CHECKPOINT_LOAD_ERRORS, TypeError, KeyError) as exc:
        logger.debug("Failed reading best.pth for target audit: %s", exc)


def resolve_all_time_best_metrics(
    model_name: str,
    achieved_metrics: dict[str, float] | None = None,
    sota_targets: dict[str, Any] | None = None,
    project_root: Path | None = None,
) -> dict[str, float]:
    """Resolve all-time best achieved metrics across active run, best checkpoint, and metrics.csv.

    Guarantees post-training target audit reports real achieved benchmark metrics instead
    of N/A when an execution ends (e.g. at a session deadline) without recording a new
    in-session best.
    """
    merged: dict[str, float] = {}
    hub_dir = get_model_hub_dir(model_name, project_root)

    _extract_from_metrics_csv(hub_dir, sota_targets, merged)
    _extract_from_checkpoint(hub_dir / "checkpoints" / "best.pth", merged)

    if achieved_metrics:
        for k, v in achieved_metrics.items():
            try:
                _update_metric_record(merged, k, float(v))
            except (ValueError, TypeError):
                continue

    return merged


def audit_final_targets(
    achieved_metrics: dict[str, float],
    sota_targets: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Compare achieved metrics against target thresholds.

    Returns a dict mapping metric names to:
        - achieved: float value
        - target: float value
        - higher_is_better: bool
        - met: bool
        - gap: float (positive indicates deficit)
    """
    results: dict[str, dict[str, Any]] = {}
    if not isinstance(sota_targets, dict):
        return results

    for key, target_val in sota_targets.items():
        if target_val is None:
            continue
        try:
            target_f = float(target_val)
        except (ValueError, TypeError):
            continue

        norm_target = normalize_metric_name(key)
        achieved = achieved_metrics.get(key)
        if achieved is None:
            achieved = achieved_metrics.get(norm_target)
        if achieved is None:
            # Check for prefixed variants, e.g. test_psnr
            for k, v in achieved_metrics.items():
                if k.endswith(f"_{key}") or normalize_metric_name(k).endswith(f"_{norm_target}"):
                    achieved = v
                    break

        higher_is_better = _is_metric_higher_better(key)
        if achieved is not None:
            achieved_f = float(achieved)
            if higher_is_better:
                met = achieved_f >= target_f
                gap = max(0.0, target_f - achieved_f)
            else:
                met = achieved_f <= target_f
                gap = max(0.0, achieved_f - target_f)
        else:
            achieved_f = None
            met = False
            gap = target_f

        results[key] = {
            "achieved": achieved_f,
            "target": target_f,
            "higher_is_better": higher_is_better,
            "met": met,
            "gap": gap,
        }
    return results


def format_post_training_audit(
    model_name: str,
    final_epoch: int,
    status: str,
    achieved_metrics: dict[str, float],
    sota_targets: dict[str, Any],
) -> str:
    """Format structured benchmark comparison table and diagnostic advice."""
    audit_results = audit_final_targets(achieved_metrics, sota_targets)
    lines: list[str] = [
        "",
        "============================================================",
        f"POST-TRAINING TARGET AUDIT: {model_name} (Epoch {final_epoch})",
        f"Execution Status: {status.upper()}",
        "------------------------------------------------------------",
    ]

    all_met = True
    if audit_results:
        lines.append(f"{'Metric':<16} {'Achieved':<12} {'Target':<12} {'Status':<10}")
        lines.append("-" * 52)
        for metric, data in audit_results.items():
            ach_str = f"{data['achieved']:.4f}" if data["achieved"] is not None else "N/A"
            tgt_str = f"{data['target']:.4f}"
            status_str = "[PASS]" if data["met"] else "[DEFICIT]"
            if not data["met"]:
                all_met = False
            lines.append(f"{metric:<16} {ach_str:<12} {tgt_str:<12} {status_str:<10}")
        lines.append("-" * 52)
    else:
        lines.append("No explicit sota_targets configured for this model.")

    if all_met and audit_results:
        if status.lower() == "completed":
            lines.append("[VERDICT] All SOTA benchmarks satisfied. Model is production-ready.")
        else:
            lines.append(
                "[VERDICT] SOTA metric thresholds met at current rung; remaining "
                "4-pillar completion criteria (resolution ladder / data fraction / "
                "min epochs) still pending."
            )
    else:
        lines.append("[DIAGNOSTIC GUIDANCE]")
        lines.append("  1. Escalate to Kaggle Cloud Hub for high-VRAM / larger batch training.")
        lines.append("  2. Resume locally with '--epochs N' to extend training budget.")
        lines.append("  3. Deploy targeted metric loss scaling in unified_models_v2.yaml.")
    lines.append("============================================================")
    lines.append("")
    return "\n".join(lines)
