"""Standardized, domain-aware epoch start and completion log formatters."""

from __future__ import annotations

from typing import Any


def format_epoch_start(ctx: Any, epoch: int, is_forex: bool) -> str:
    """Build a standardized, domain-aware epoch start banner."""
    gov = ctx.governance.governor
    lr = ctx.models.optimizer.param_groups[0]["lr"] if ctx.models.optimizer.param_groups else 0.0
    batch = getattr(ctx.data.train_loader, "batch_size", None) or 0
    accum = int(getattr(ctx.run, "grad_accum_steps", 1) or 1)
    frac = float(getattr(gov, "sample_fraction", 1.0) or 1.0) * 100.0
    temp = float(getattr(gov, "softmax_temp", 1.0) or 1.0)
    clamp = float(getattr(gov, "logit_clamp", 0.0) or 0.0)
    head = f"\n[EPOCH {epoch}/{ctx.run.total_epochs}] Starting {ctx.model_name}"
    if is_forex:
        fold = getattr(ctx.run, "fold", None)
        fold_s = f" | Fold: {fold}" if fold is not None else ""
        return (
            f"{head}{fold_s} | Data: {frac:.0f}% | LR: {lr:.6f} | "
            f"Batch: {batch}x{accum} | Temp: {temp:.2f} | Clamp: {clamp:.1f}"
        )
    if getattr(ctx.run, "is_llm", False):
        ctx_len = getattr(gov, "current_res", None) or ctx.run.model_info.get("input_size") or 2048
        return (
            f"{head} | Context: {ctx_len} tokens | Data: {frac:.0f}% | "
            f"LR: {lr:.6f} | Batch: {batch}x{accum}"
        )
    res = getattr(gov, "current_res", None) or ctx.run.model_info.get("input_size") or 224
    return (
        f"{head} | Res: {res}px | Data: {frac:.0f}% | LR: {lr:.6f} | "
        f"Batch: {batch}x{accum} | Temp: {temp:.2f} | Clamp: {clamp:.1f}"
    )


def format_val_info(ctx: Any, score: Any) -> str:
    """Render ValLoss plus every measured SOTA metric for the epoch summary."""
    combined = score.combined
    parts = [f"ValLoss: {score.current_loss:.4f}"]
    sota_keys = list((ctx.run.model_info.get("sota_targets") or {}).keys())
    shown: set[str] = set()
    for key in sota_keys:
        k_low = key.lower().strip()
        if k_low in combined and k_low not in shown:
            parts.append(f"{key}: {float(combined[k_low]):.4f}")
            shown.add(k_low)
    for fallback in ("psnr", "ssim", "lpips", "fid", "plcc", "srcc", "mae", "dir_acc", "win_rate"):
        if fallback in combined and fallback not in shown:
            parts.append(f"{fallback.upper()}: {float(combined[fallback]):.4f}")
            shown.add(fallback)
    return " | ".join(parts)


def format_epoch_summary(ctx: Any, epoch: int, score: Any) -> str:
    """Build the one-line epoch completion summary including train/val/total times."""
    sota_star = " [NEW BEST]" if score.is_best else ""
    gov = ctx.governance.governor
    stress = float(getattr(gov, "current_stress", getattr(gov, "stress", 0.0)))
    train_t = float(score.train_metrics.get("epoch_time", 0.0))
    val_t = float(score.combined.get("val_time", 0.0))
    return (
        f"[EPOCH {epoch}/{ctx.run.total_epochs} COMPLETE] "
        f"TrainLoss: {score.train_loss:.4f} | "
        f"{format_val_info(ctx, score)} | "
        f"Quality: {score.current_quality:.2f}{sota_star} | "
        f"Stress: {stress:.2f} | "
        f"TrainTime: {train_t:.1f}s | ValTime: {val_t:.1f}s | TotalTime: {train_t + val_t:.1f}s"
    )
