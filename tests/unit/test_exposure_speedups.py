"""Unit tests for mirnet_exposure Kaggle training speedup fixes 1-5."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from training.context_data import RunSpec
from training.context_resume import TrainState, _clamp_resumed_batch
from training.data.loaders import (
    LoaderPlacement,
    TrainLoaderOptions,
    WorkerOverrides,
    build_train_loader,
)
from training.data.locality import LocalityConfig
from training.data.locality_resume import LEGACY_LOCALITY, PAYLOAD_KEY, recorded_locality
from training.data.workers import WorkerTopology
from training.governance.curriculum import CurriculumState
from training.losses import CombinedLoss
from training.training.epoch import _maybe_release_cuda_cache


class _FakeMetricWithNet(nn.Module):
    """Fake torchmetrics LPIPS module exposing a pure .net backbone."""

    def __init__(self) -> None:
        super().__init__()
        self.metric_forward_calls = 0
        self.net_calls = 0
        self.net = self._net_forward

    def _net_forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        self.net_calls += 1
        return (x - y).abs().mean(dim=(1, 2, 3), keepdim=True)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Record a Metric.forward() call and delegate to the backbone."""
        self.metric_forward_calls += 1
        return self._net_forward(x, y)


class _DummyDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __len__(self) -> int:
        return 8

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.zeros(3, 8, 8), torch.zeros(3, 8, 8)


def test_lpips_calls_backbone_net_directly_not_metric_forward() -> None:
    """Fix 1: AutocastLPIPS must invoke perc_net.net directly to avoid Metric.forward() overhead."""
    fake_metric = _FakeMetricWithNet()
    with patch(
        "training.losses.LearnedPerceptualImagePatchSimilarity",
        return_value=fake_metric,
    ) as ctor:
        loss_fn = CombinedLoss(task_type="restoration", use_perc=True)

    ctor.assert_called_once_with(net_type="vgg", normalize=False, sync_on_compute=False)
    x = torch.rand(2, 3, 64, 64, requires_grad=True)
    y = torch.rand(2, 3, 64, 64)
    out = loss_fn(x, y)

    assert out.requires_grad
    assert fake_metric.net_calls == 1
    assert fake_metric.metric_forward_calls == 0


@pytest.mark.parametrize(
    ("model_key", "model_info", "hw_safe", "expected_batch", "expected_acc"),
    [
        ("mirnet_exposure", {"target_effective_batch": 32}, 16, 16, 2),
        ("mirnet_exposure", {"batch_size": 16, "target_effective_batch": 32}, 32, 16, 2),
        ("mirnet_lowlight", {"target_effective_batch": 32}, 32, 32, 1),
        ("nafnet_denoising", {"target_effective_batch": 32}, 16, 16, 2),
    ],
)
def test_clamp_resumed_batch_scales_up_within_vram_budget(
    model_key: str,
    model_info: dict[str, Any],
    hw_safe: int,
    expected_batch: int,
    expected_acc: int,
) -> None:
    """Fix 2: Any resumed model scales up from restored batch=2 using target_effective_batch."""
    curriculum = CurriculumState(
        current_res=512,
        current_fraction=0.75,
        current_batch=2,
        current_acc=16,
        target_effective_batch=32,
    )
    governor = SimpleNamespace(current_batch=2, curriculum=curriculum)
    spec = cast(
        RunSpec,
        SimpleNamespace(
            model_key=model_key,
            model_info=model_info,
            config={},
            device=torch.device("cuda:0"),
            args=SimpleNamespace(fold=None, pairs=None),
        ),
    )
    train = cast(TrainState, SimpleNamespace(governor=governor, model=nn.Identity()))
    fake_mem = SimpleNamespace(budget=lambda: 15.0)

    with (
        patch("training.context_resume.device_memory_for", return_value=fake_mem),
        patch("training.context_resume.audit_hardware_vram", return_value=hw_safe),
    ):
        result = _clamp_resumed_batch(spec, train, (512, 0.75), fallback_batch=2)

    assert result == expected_batch
    assert curriculum.current_batch == expected_batch
    assert curriculum.current_acc == expected_acc


def test_maybe_release_cuda_cache_gates_on_memory_pressure() -> None:
    """Fix 3: empty_cache is skipped below 85% reserved VRAM and called at/above 85%."""
    dev = torch.device("cuda:0")
    props = SimpleNamespace(total_memory=15 * 1024**3)

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_properties", return_value=props),
        patch("torch.cuda.memory_reserved", return_value=int(1.4 * 1024**3)),
        patch("torch.cuda.empty_cache") as empty_cache,
    ):
        assert _maybe_release_cuda_cache(dev) is False
        empty_cache.assert_not_called()

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_properties", return_value=props),
        patch("torch.cuda.memory_reserved", return_value=int(13.5 * 1024**3)),
        patch("torch.cuda.empty_cache") as empty_cache,
    ):
        assert _maybe_release_cuda_cache(dev) is True
        empty_cache.assert_called_once()


def test_recorded_locality_logs_legacy_fallback(caplog: pytest.LogCaptureFixture) -> None:
    """Fix 4: Legacy checkpoints log uniform-order fallback; modern ones keep window_shards."""
    with caplog.at_level(logging.INFO, logger="lemtrain.data.locality_resume"):
        legacy = recorded_locality({})
    assert legacy == LEGACY_LOCALITY
    assert "window_shards=0" in caplog.text

    modern = recorded_locality({PAYLOAD_KEY: {"window_shards": 4, "fraction_block_size": 256}})
    assert modern == LocalityConfig(window_shards=4, fraction_block_size=256)


def test_train_loader_caps_prefetch_factor_by_constrained_topology() -> None:
    """Fix 5: Constrained Kaggle/DDP topology prefetch_factor=2 caps YAML override=4."""
    topology = WorkerTopology(
        num_workers=2,
        val_num_workers=1,
        persistent_workers=False,
        pin_memory=False,
        prefetch_factor=2,
        num_threads=1,
    )
    captured: dict[str, Any] = {}

    def _fake_dataloader(_dataset: Any, **kwargs: Any) -> MagicMock:
        captured.update(kwargs)
        return MagicMock()

    with (
        patch("training.data.loaders.compute_worker_topology", return_value=topology),
        patch("training.data.loaders.DataLoader", side_effect=_fake_dataloader),
    ):
        build_train_loader(
            _DummyDataset(),
            batch_size=16,
            options=TrainLoaderOptions(workers=WorkerOverrides(prefetch_factor=4)),
            placement=LoaderPlacement(env="kaggle"),
        )

    assert captured["prefetch_factor"] == 2
