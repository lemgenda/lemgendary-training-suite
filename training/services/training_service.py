"""In-Process Training Service for LemGendary Model Training Suite.

Orchestrates training lifecycle, parameter resolution, hardware policies,
and execution loops without subprocess self-invocation.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

from training.core_loop import build_training_context
from training.environment.preflight import EnvironmentPreflight
from training.governance.yolo_governor import run_governed_yolo_training
from training.rl.train_admiral import run_default_admiral_training
from training.rl.train_shooter import run_default_shooter_training
from training.services.notebook_service import NotebookService
from training.training.engine import TrainingSummary, run_training
from training.utils.paths import get_project_root

logger = logging.getLogger("lemtrain.services.training_service")


def _train_shooter_summary(
    project_root: Path,
    args: argparse.Namespace,
    cancel_check: Callable[[], bool] | None,
) -> TrainingSummary:
    """Run shooter_agent_gru RL curriculum and map SOTA status to TrainingSummary."""
    _, last_ep, sota_met = run_default_shooter_training(
        project_root,
        epochs=int(getattr(args, "epochs", None) or 1000),
        cancel_check=cancel_check,
    )
    return TrainingSummary(
        model_name="shooter_agent_gru",
        final_epoch=last_ep,
        best_metrics={},
        total_time=0.0,
        status="completed" if sota_met else "halted",
        stop_reason="" if sota_met else "sota_not_reached",
    )


def _train_admiral_summary(
    project_root: Path,
    args: argparse.Namespace,
    on_epoch_end: Callable[[int, dict[str, float]], None] | None,
    cancel_check: Callable[[], bool] | None,
) -> TrainingSummary:
    """Run lemnet_admiral governed PPO and map DoD status to TrainingSummary."""
    _, last_ep, dod_met = run_default_admiral_training(
        project_root,
        epochs=int(getattr(args, "epochs", None) or 200),
        lr=getattr(args, "lr", None),
        on_epoch_end=on_epoch_end,
        cancel_check=cancel_check,
    )
    return TrainingSummary(
        model_name="lemnet_admiral",
        final_epoch=last_ep,
        best_metrics={},
        total_time=0.0,
        status="completed" if dod_met else "halted",
        stop_reason="" if dod_met else "dod_not_reached",
    )


@dataclass(frozen=True)
class TrainHyperparams:
    """Run-size overrides; ``None`` keeps the preset/config value.

    Attributes:
        epochs: Total training epochs (overrides preset/config if specified).
        batch_size: Physical batch size per gradient step.
        lr: Base learning rate.
        preset: Optional preset profile name from presets.yaml.
        resolution: Selected input spatial resolution or timeframe horizon.
    """

    epochs: int | None = None
    batch_size: int | None = None
    lr: float | None = None
    preset: str | None = None
    resolution: int | None = None


@dataclass(frozen=True)
class ResumeOptions:
    """How a run treats the checkpoints of an earlier run of the model.

    Attributes:
        clean: Whether to ignore prior checkpoints and start fresh from epoch 1.
        override_frozen: Resume although a frozen run setting changed (logged).
    """

    clean: bool = False
    override_frozen: bool = False


@dataclass(frozen=True)
class TrainRequest:
    """One in-process training run.

    Attributes:
        model_key: Target model key registered in unified_models.yaml.
        hyper: Epochs, batch size, learning rate, preset and resolution overrides.
        env: Execution environment ('local', 'kaggle', 'colab').
        resume: ``--clean`` and ``--override-frozen``.
        auto_sync: Enable automated cloud synchronization.
        parallel: Parallel strategy ('auto', 'single', 'dp', 'ddp').
        enable_sawtooth: Enable Sawtooth VRAM Governor memory protection.
    """

    model_key: str
    hyper: TrainHyperparams = TrainHyperparams()
    env: str = "local"
    resume: ResumeOptions = ResumeOptions()
    auto_sync: bool = False
    parallel: str = "auto"
    enable_sawtooth: bool = True

    @classmethod
    def from_options(cls, model_key: str, **options: Any) -> TrainRequest:
        """Build a request from flat keyword options (hyperparameters and run flags mixed)."""
        hyper_names = {f.name for f in fields(TrainHyperparams)}
        resume_names = {f.name for f in fields(ResumeOptions)}
        hyper = TrainHyperparams(**{k: v for k, v in options.items() if k in hyper_names})
        resume = ResumeOptions(**{k: v for k, v in options.items() if k in resume_names})
        flags = {k: v for k, v in options.items() if k not in hyper_names and k not in resume_names}
        return cls(model_key=model_key, hyper=hyper, resume=resume, **flags)


class TrainingService:
    """Orchestrates model training workflows in-process."""

    def __init__(self, project_root: Path | None = None) -> None:
        self.project_root = project_root or get_project_root()
        self.presets_path = self.project_root / "presets.yaml"
        self._cached_presets: dict[str, Any] | None = None

    def load_presets(self) -> dict[str, Any]:
        """Load canonical presets from presets.yaml."""
        if self._cached_presets is not None:
            return self._cached_presets

        presets: dict[str, Any] = {}
        if self.presets_path.exists():
            with open(self.presets_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
                if isinstance(data, dict):
                    loaded = data.get("presets")
                    if isinstance(loaded, dict):
                        presets = loaded

        self._cached_presets = presets
        return presets

    def get_preset(self, preset_name: str) -> dict[str, Any] | None:
        """Retrieve a specific preset configuration by name."""
        presets = self.load_presets()
        return presets.get(preset_name)

    def _sync_notebooks(self, model_key: str) -> None:
        """Regenerate the model's notebooks; failures only skip this pre-flight step."""
        try:
            nb_service = NotebookService(project_root=self.project_root)
            nb_service.generate_notebooks(model_key=model_key, platform="all")
        except (OSError, yaml.YAMLError, ValueError, KeyError, TypeError, AttributeError) as e:
            logger.warning("Pre-flight notebook generation skipped for %s: %s", model_key, e)

    def _with_preset(self, hyper: Any) -> tuple[Any, Any, Any]:
        """``(epochs, batch_size, lr)``; unset values come from ``hyper.preset`` if given."""
        epochs, batch_size, lr = hyper.epochs, hyper.batch_size, hyper.lr
        if hyper.preset:
            preset_cfg = self.get_preset(hyper.preset)
            if preset_cfg:
                if epochs is None:
                    epochs = preset_cfg.get("epochs")
                if batch_size is None:
                    batch_size = preset_cfg.get("batch_size")
                if lr is None:
                    lr = preset_cfg.get("learning_rate")
        return epochs, batch_size, lr

    def _run_preflight(self, env: str, model_key: str) -> None:
        report = EnvironmentPreflight(env=env).run_preflight(
            working_dir=self.project_root,
            model_key=model_key,
            strict=False,
        )
        if report.has_critical_failures:
            for issue in report.issues:
                if issue.critical:
                    logger.error(
                        "Preflight failure [%s]: %s (%s)",
                        issue.category,
                        issue.message,
                        issue.remediation,
                    )

    def train(
        self,
        request: TrainRequest,
        *,
        on_epoch_end: Callable[[int, dict[str, float]], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> TrainingSummary:
        """Execute a training job in-process.

        Args:
            request: Model key and run options (see :class:`TrainRequest`).
            on_epoch_end: Optional callback invoked after each epoch.
            cancel_check: Optional callable returning True when cancellation is requested.

        Returns:
            TrainingSummary: Completed run metrics and summary.
        """
        model_key, hyper = request.model_key, request.hyper
        self._run_preflight(request.env, model_key)
        # 0.1 Regenerate and sync fresh notebooks for this model across LemGendaryModels, manifolds,
        # and training dirs
        self._sync_notebooks(model_key)

        # 1. Resolve preset parameters if requested
        epochs, batch_size, lr = self._with_preset(hyper)

        # 2. Build synthetic CLI namespace for deterministic context builder
        args = argparse.Namespace(
            model=model_key,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            env=request.env,
            prefetch_datasets="",
            hub_user=None,
            hub_repo=None,
            auto_sync=request.auto_sync,
            reset_scheduler=False,
            clean=request.resume.clean,
            override_frozen=request.resume.override_frozen,
            phase=1,
            fold=1,
            pairs=None,
            timeframes=(
                [hyper.resolution] if hyper.resolution and model_key == "forex_predictor" else None
            ),
            resolution=hyper.resolution,
            enable_sawtooth=request.enable_sawtooth,
            num_workers=None,
            val_num_workers=None,
            enable_batch_growth=False,
            parallel=request.parallel,
        )

        # 3. Intercept yolov8n before building TrainingContext - it uses Ultralytics native trainer
        if model_key == "yolov8n":
            config_path = self.project_root / "config.yaml"
            with open(config_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f) or {}
            return run_governed_yolo_training(
                args,
                config,
                self.project_root,
                on_epoch_end=on_epoch_end,
                cancel_check=cancel_check,
            )

        # 3b. Intercept RL models - use Recurrent PPO / StarEaterRetro bridge
        if model_key == "shooter_agent_gru":
            return _train_shooter_summary(self.project_root, args, cancel_check)
        if model_key == "lemnet_admiral":
            return _train_admiral_summary(self.project_root, args, on_epoch_end, cancel_check)

        # 4. Construct deterministic TrainingContext
        ctx = build_training_context(args)

        # 5. Run training coordinator
        summary = run_training(ctx, on_epoch_end=on_epoch_end, cancel_check=cancel_check)
        return summary
