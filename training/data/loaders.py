"""Unified DataLoader factory functions and lifecycle management."""

import dataclasses
import logging
import os
import sys
from collections.abc import Sequence, Sized
from dataclasses import dataclass
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from training.data.locality import LocalityConfig, ShardWindow
from training.data.resumable_sampler import DEFAULT_SAMPLER_SEED, ResumableBatchSampler
from training.data.workers import (
    UserWorkerCounts,
    compute_worker_topology,
    dataloader_worker_init_fn,
    dispose_loader,
)

logger = logging.getLogger("lemtrain.loaders")


@dataclass(frozen=True)
class LoaderPlacement:
    """Where a loader runs: worker topology is derived from these."""

    device: torch.device | None = None
    env: str = "local"
    config: dict[str, Any] | None = None


@dataclass(frozen=True)
class WorkerOverrides:
    """Worker settings that replace the hardware topology defaults; ``None`` keeps the default.

    Both loaders honour ``persistent_workers``; without an override the validation loader
    keeps its workers alive under the same RAM gate as the train loader.
    """

    num_workers: int | None = None
    persistent_workers: bool | None = None
    pin_memory: bool | None = None
    prefetch_factor: int | None = None


@dataclass(frozen=True)
class TrainLoaderOptions:
    """Training loader settings."""

    sampler: Sampler[Any] | None = None
    shuffle: bool = True
    drop_last: bool = True
    collate_fn: Any | None = None
    workers: WorkerOverrides = WorkerOverrides()


@dataclass(frozen=True)
class ValLoaderOptions:
    """Validation loader settings."""

    is_constrained: bool = False
    collate_fn: Any | None = None
    workers: WorkerOverrides = WorkerOverrides()


def _positive_batch_size(batch_size: Any, fallback: int) -> int:
    """``batch_size`` as a positive int, or ``fallback`` when it cannot be one."""
    if not isinstance(batch_size, int) or batch_size <= 0:
        try:
            batch_size = int(batch_size)
            if batch_size <= 0:
                raise ValueError
        except (TypeError, ValueError):
            batch_size = fallback
    return batch_size


def _dataset_len(dataset: Dataset[Any]) -> int:
    """Sample count of a map-style dataset (batch samplers need one)."""
    if not isinstance(dataset, Sized):
        raise TypeError(f"{type(dataset).__name__} has no length; pass an explicit sampler.")
    return len(dataset)


def _shard_window(
    dataset: Dataset[Any], placement: LoaderPlacement, shuffle: bool
) -> ShardWindow | None:
    """Shard window of the train batch sampler (``None`` when off or unsupported).

    The window applies when ``data.locality.window_shards`` is positive, the loader
    shuffles and the dataset reports the shard of each sample (``sample_shard_keys``).
    """
    window = LocalityConfig.from_config(placement.config).window_shards
    shard_keys = getattr(dataset, "sample_shard_keys", None)
    if window <= 0 or not shuffle or not callable(shard_keys):
        return None
    keys = shard_keys()
    return ShardWindow(tuple(keys), window) if isinstance(keys, Sequence) else None


def _placement_device(placement: LoaderPlacement) -> torch.device:
    return placement.device or torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _resolve_mp_context() -> Any:
    """Resolve the multiprocessing context safely across platforms and DDP.

    On Windows and macOS, 'spawn' is mandatory.
    On Linux/POSIX, return the active multiprocessing context if set (or None)
    rather than forcing 'forkserver', which causes cross-context SemLock pickling
    failures under DDP / torchrun where the parent process uses fork.
    """
    if sys.platform in ("win32", "darwin"):
        try:
            return torch.multiprocessing.get_context("spawn")
        except (ValueError, RuntimeError) as exc:
            logger.debug("Failed getting spawn multiprocessing context: %s", exc)
            return None

    try:
        active_method = torch.multiprocessing.get_start_method(allow_none=True)
        if active_method:
            return torch.multiprocessing.get_context(active_method)
    except (ValueError, RuntimeError) as exc:
        logger.debug("Failed getting active multiprocessing context: %s", exc)

    return None


def _guard_host_ram_workers(
    workers: int, persistent: bool, is_forex: bool
) -> tuple[int, bool]:
    """Clamp DataLoader workers proactively when host RAM per DDP rank is tight."""
    if workers <= 0:
        return 0, False
    try:
        import psutil

        avail_gb = psutil.virtual_memory().available / (1024**3)
    except (ImportError, OSError):
        return workers, persistent
    world_size = max(1, int(os.environ.get("WORLD_SIZE", "1") or 1))
    per_rank_gb = avail_gb / world_size
    if (is_forex and per_rank_gb < 32.0) or per_rank_gb < 6.0:
        logger.warning(
            "[RAM-GUARD] Host RAM tight (%.1f GB avail / %d rank(s) = %.1f GB/rank); "
            "clamping DataLoader workers %d -> 0 to prevent cgroup OOM.",
            avail_gb,
            world_size,
            per_rank_gb,
            workers,
        )
        return 0, False
    if per_rank_gb < 10.0 and workers > 1:
        logger.warning(
            "[RAM-GUARD] Moderate host RAM (%.1f GB/rank); clamping workers %d -> 1.",
            per_rank_gb,
            workers,
        )
        return 1, False
    return workers, persistent


def build_train_loader(
    dataset: Dataset[Any],
    batch_size: int,
    options: TrainLoaderOptions | None = None,
    placement: LoaderPlacement | None = None,
) -> DataLoader[Any]:
    """Construct a standardized training DataLoader with hardware-tuned worker topology."""
    opts = options or TrainLoaderOptions()
    placement = placement or LoaderPlacement()
    dev = _placement_device(placement)
    is_forex = getattr(dataset, "task_type", "") == "forex"
    batch_size = _positive_batch_size(batch_size, 128 if is_forex else 16)

    topology = compute_worker_topology(
        env=placement.env,
        device=dev,
        is_forex=is_forex,
        user_workers=UserWorkerCounts(train=opts.workers.num_workers),
        config=placement.config,
    )

    over = opts.workers
    workers = topology.num_workers if over.num_workers is None else over.num_workers
    pin = topology.pin_memory if over.pin_memory is None else over.pin_memory
    persistent = (
        topology.persistent_workers if over.persistent_workers is None else over.persistent_workers
    )
    workers, persistent = _guard_host_ram_workers(workers, persistent, is_forex)
    if workers == 0:
        persistent = False

    kwargs: dict[str, Any] = {
        "num_workers": workers,
        "persistent_workers": persistent,
        "pin_memory": pin,
        # Own generator: starting an iteration (epoch start or resume) draws the worker base
        # seed from it, not from the global torch generator the training loop restores.
        "generator": torch.Generator().manual_seed(DEFAULT_SAMPLER_SEED),
    }

    if workers > 0:
        kwargs["worker_init_fn"] = dataloader_worker_init_fn
        mp_context = _resolve_mp_context()
        if mp_context is not None:
            kwargs["multiprocessing_context"] = mp_context

    if opts.collate_fn is not None:
        kwargs["collate_fn"] = opts.collate_fn
    elif is_forex:
        from data.forex_dataset import collate_forex_batch

        if hasattr(dataset, "_precollate_batches"):
            dataset._precollate_batches = True
        kwargs["collate_fn"] = collate_forex_batch

    if opts.sampler is not None:
        if hasattr(opts.sampler, "configure_workers"):
            opts.sampler.configure_workers(num_workers=workers, batch_size=batch_size)
        kwargs.update(sampler=opts.sampler, batch_size=batch_size, drop_last=opts.drop_last)
    else:
        # Epoch-seeded and resumable; shards across DDP ranks like DistributedSampler.
        batch_sampler = ResumableBatchSampler(
            _dataset_len(dataset), batch_size, shuffle=opts.shuffle, drop_last=opts.drop_last
        )
        batch_sampler.set_shard_window(_shard_window(dataset, placement, opts.shuffle))
        kwargs["batch_sampler"] = batch_sampler

    if workers > 0:
        if over.prefetch_factor is not None and topology.prefetch_factor is not None:
            kwargs["prefetch_factor"] = min(over.prefetch_factor, topology.prefetch_factor)
        else:
            kwargs["prefetch_factor"] = over.prefetch_factor or topology.prefetch_factor or 4

    logger.debug(
        "Building training DataLoader: batch_size=%d, num_workers=%d, pin_memory=%s, persistent=%s",
        batch_size,
        workers,
        pin,
        persistent,
    )
    return DataLoader(dataset, **kwargs)


def build_val_loader(
    dataset: Dataset[Any],
    batch_size: int,
    options: ValLoaderOptions | None = None,
    placement: LoaderPlacement | None = None,
) -> DataLoader[Any]:
    """Construct a standardized validation DataLoader with conservative worker overhead."""
    opts = options or ValLoaderOptions()
    placement = placement or LoaderPlacement()
    dev = _placement_device(placement)
    is_forex = getattr(dataset, "task_type", "") == "forex"
    batch_size = _positive_batch_size(batch_size, 256 if is_forex else 16)

    topology = compute_worker_topology(
        env=placement.env,
        device=dev,
        is_forex=is_forex,
        user_workers=UserWorkerCounts(val=opts.workers.num_workers),
        config=placement.config,
    )

    over = opts.workers
    workers = topology.val_num_workers if over.num_workers is None else over.num_workers
    pin = topology.pin_memory if over.pin_memory is None else over.pin_memory
    val_persistent = (
        topology.persistent_workers
        if over.persistent_workers is None
        else over.persistent_workers
    )
    workers, val_persistent = _guard_host_ram_workers(workers, val_persistent, is_forex)
    if workers == 0:
        val_persistent = False

    val_batch_sampler = ResumableBatchSampler(
        _dataset_len(dataset), batch_size, shuffle=False, drop_last=False
    )

    kwargs: dict[str, Any] = {
        # In order, resumable, sharded across DDP ranks like DistributedSampler.
        "batch_sampler": val_batch_sampler,
        "num_workers": workers,
        # Validation runs every epoch over a dataset that is never resized, so its workers
        # are kept alive instead of re-spawned (and the dataset re-pickled) each epoch, when
        # the host has the RAM for it (the train loader's persistent-worker gate).
        "persistent_workers": workers > 0 and val_persistent,
        "pin_memory": pin,
    }

    if workers > 0:
        kwargs["worker_init_fn"] = dataloader_worker_init_fn
        mp_context = _resolve_mp_context()
        if mp_context is not None:
            kwargs["multiprocessing_context"] = mp_context
        kwargs["prefetch_factor"] = _val_prefetch_factor(dataset, opts)
    if opts.collate_fn is not None:
        kwargs["collate_fn"] = opts.collate_fn
    elif is_forex:
        from data.forex_dataset import collate_forex_batch

        if hasattr(dataset, "_precollate_batches"):
            dataset._precollate_batches = True
        kwargs["collate_fn"] = collate_forex_batch

    logger.info(
        "Building validation DataLoader: batch_size=%d, num_workers=%d, pin_memory=%s",
        batch_size,
        workers,
        pin,
    )
    return DataLoader(dataset, **kwargs)


def _val_prefetch_factor(dataset: Dataset[Any], opts: ValLoaderOptions) -> int:
    """Explicit prefetch, else 4 for constrained runs or >=512px validation, else 6."""
    val_res = getattr(dataset, "size", (256, 256))
    val_h = val_res[0] if isinstance(val_res, (list, tuple)) else val_res
    if opts.workers.prefetch_factor is not None:
        return opts.workers.prefetch_factor
    if opts.is_constrained or (isinstance(val_h, int) and val_h >= 512):
        return 4
    return 6


def rebuild_train_loader(
    old_loader: DataLoader[Any] | None,
    dataset: Dataset[Any],
    batch_size: int,
    options: TrainLoaderOptions | None = None,
    placement: LoaderPlacement | None = None,
) -> DataLoader[Any]:
    """Safely dispose of previous DataLoader worker processes and return a fresh DataLoader.

    Without an explicit ``collate_fn`` the old loader's collate function is kept.
    """
    opts = options or TrainLoaderOptions()
    if old_loader is not None:
        if opts.collate_fn is None:
            opts = dataclasses.replace(opts, collate_fn=getattr(old_loader, "collate_fn", None))
        dispose_loader(old_loader)

    return build_train_loader(
        dataset=dataset,
        batch_size=batch_size,
        options=opts,
        placement=placement,
    )
