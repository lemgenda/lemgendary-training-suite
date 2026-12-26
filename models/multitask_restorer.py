"""Multi-task restorer: shared encoder, soft task routing and per-task heads."""

import torch
import torch.nn.functional as F
from torch import nn

from models.encoder import SharedEncoder
from models.heads.deblur import DeblurHead
from models.heads.dehaze import DehazeHead
from models.heads.denoise import DenoiseHead
from models.heads.derain import DerainHead
from models.heads.faceparse import FaceParseHead
from models.heads.facerestore import FaceRestoreHead
from models.heads.lowlight import LowLightHead
from models.heads.superres import SuperResHead
from models.heads.vintage import VintageHead
from training.losses import MULTITASK_HEAD_NAMES


class TaskClassifier(nn.Module):
    """Predict task logits from pooled encoder features."""

    def __init__(self, in_ch=64, num_tasks=11):
        super().__init__()
        # Adaptive pooling replaced with dynamic spatial mean for ONNX export compatibility
        self.fc = nn.Linear(in_ch, num_tasks)

    def forward(self, x):
        """Return task logits of shape [B, num_tasks]."""
        x = x.mean(dim=(-2, -1))
        logits = self.fc(x)
        return logits


class MultiTaskRestorer(nn.Module):
    """Shared-encoder restorer that blends per-task heads by predicted task weights."""

    head_param_prefixes: tuple[str, ...] = ("classifier.", "heads.")
    """Task classifier and the per-task restoration heads."""

    def __init__(self, num_tasks=11, **kwargs):
        super().__init__()

        self.encoder = SharedEncoder()
        self.classifier = TaskClassifier(in_ch=64, num_tasks=num_tasks)

        self.heads = nn.ModuleList(
            [
                DenoiseHead(),  # denoise
                DeblurHead(),  # deblur
                DerainHead(),  # derain
                DehazeHead(),  # dehaze_indoor
                DehazeHead(),  # dehaze_outdoor
                LowLightHead(),  # lowlight
                LowLightHead(),  # exposure
                SuperResHead(),  # superres
                VintageHead(),  # vintage
                FaceRestoreHead(),  # face_restorer
                FaceParseHead(),  # face_parser
            ]
        )

        self.task_names = list(MULTITASK_HEAD_NAMES)
        self.router_balance_temp: float = 1.0
        self.last_head_metrics: dict[str, float] = {}
        self._head_weight_sum: torch.Tensor | None = None
        self._head_ent_sum: float = 0.0
        self._head_batches: int = 0

    def pop_head_metrics(self) -> dict[str, float]:
        """Return accumulated validation MoE head routing weights and reset."""
        if self._head_batches <= 0 or self._head_weight_sum is None:
            return {}
        mean_w = (self._head_weight_sum / float(self._head_batches)).tolist()
        router_ent = self._head_ent_sum / float(self._head_batches)
        active = sum(1 for w in mean_w if w >= 0.02)
        self._head_weight_sum = None
        self._head_ent_sum = 0.0
        self._head_batches = 0
        metrics: dict[str, float] = {
            "RouterEntropy": round(router_ent, 4),
            "ActiveHeads": float(active),
        }
        for name, val in zip(self.task_names, mean_w):
            metrics[name] = round(float(val), 4)
        self.last_head_metrics = dict(metrics)
        return metrics

    def heads_ready(self) -> bool:
        """Return True when MoE router activates >= 8/11 heads with healthy entropy."""
        h = self.last_head_metrics
        if not h:
            return False
        return (
            float(h.get("ActiveHeads", 0.0)) >= 8.0
            and float(h.get("RouterEntropy", 0.0)) >= 1.4
        )

    def _record_router_weights(self, w32: torch.Tensor) -> None:
        """Accumulate validation MoE routing weights and entropy."""
        with torch.no_grad():
            batch_w = w32.detach().mean(dim=0).cpu()
            self._head_weight_sum = (
                batch_w if self._head_weight_sum is None else self._head_weight_sum + batch_w
            )
            ent = -(w32 * w32.clamp_min(1e-8).log()).sum(dim=1).mean().item()
            self._head_ent_sum += float(ent)
            self._head_batches += 1

    def forward(self, x, task=None):
        """Return (restored image, task logits); ``task`` forces a single head."""
        feat = self.encoder(x)

        # Soft Routing (Mixture of Experts)
        # Compute softmax in FP32 to prevent numeric overflow under FP16/half-precision
        logits = self.classifier(feat)  # [B, num_tasks]
        temp = self.router_balance_temp if self.training else 1.0
        w32 = F.softmax(logits.float() / max(1.0, temp), dim=1)
        weights = w32.to(logits.dtype)
        if not self.training and not torch.jit.is_tracing():
            self._record_router_weights(w32)

        # If a specific task is requested (inference override), we can still support it
        # But by default, we use the learned weights
        if task is not None and task in self.task_names:
            idx = self.task_names.index(task)
            return self.heads[idx](feat), logits

        outputs = []
        for i, head in enumerate(self.heads):
            out = head(feat)
            outputs.append(out * weights[:, i].view(-1, 1, 1, 1))

        # Sum in FP32 accumulator to prevent FP16 summation overflow across 11 heads
        stacked = torch.stack(outputs)
        if stacked.dtype == torch.float16:
            blended = stacked.float().sum(dim=0).half().contiguous()
        else:
            blended = stacked.sum(dim=0).contiguous()

        return blended, logits
