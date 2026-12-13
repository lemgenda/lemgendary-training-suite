"""
LemGendary RowGroupAwareSampler
================================
2026: Parquet-optimized training sampler.

Why this exists
---------------
Parquet is a columnar format with row-group granularity. Reading row N in
a row group of size G requires decompressing all G rows. Under `shuffle=True`,
PyTorch requests random rows, causing ~98% cache miss rate against the LRU
in ParquetRowGroupCache (12 cached groups / 700 total groups ~= 1.7% hit).

This sampler shuffles at the ROW GROUP level instead: it groups sample
indices by their parent row group, shuffles the group order, then yields
indices sequentially within each group. Result: after the first access to
a group, the next G-1 accesses are all cache hits. Hit rate climbs from
~2% to ~99%.

Compatible with
---------------
- Parquet-backed datasets (via `_parquet_meta[year]['rg_of_row']`)
- Legacy .npy shard datasets (each shard treated as one group)

Drop-in usage
-------------
    sampler = RowGroupAwareSampler(dataset, shuffle=True, seed=42)
    loader = DataLoader(dataset, batch_size=..., sampler=sampler, ...)

    # At the start of each epoch:
    sampler.set_epoch(epoch)
"""

import math
import os
from dataclasses import dataclass

import numpy as np
import torch.distributed as dist
from torch.utils.data import Sampler

_TEMPORAL_MICRO_CHUNK = 256


def _rank_world() -> tuple[int, int]:
    """Return ``(rank, world_size)`` from ``torch.distributed`` or ``torchrun`` environment."""
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world > 1 and 0 <= rank < world:
        return rank, world
    return 0, 1


def _shuffle_within_group(idxs: list[int], rng: np.random.Generator) -> list[int]:
    """Permute a row group in temporal micro-chunks so aligned M1/M5 row groups stay cached."""
    n = len(idxs)
    if n <= 1:
        return list(idxs)
    if n <= _TEMPORAL_MICRO_CHUNK:
        return rng.permutation(idxs).tolist()
    chunks = [idxs[i : i + _TEMPORAL_MICRO_CHUNK] for i in range(0, n, _TEMPORAL_MICRO_CHUNK)]
    rng.shuffle(chunks)
    out: list[int] = []
    for chunk in chunks:
        if len(chunk) > 1:
            out.extend(rng.permutation(chunk).tolist())
        else:
            out.extend(chunk)
    return out


def _interleave_worker_streams(stream: list[int], num_workers: int, batch_size: int) -> list[int]:
    """Interleave ``num_workers`` contiguous sub-streams at ``batch_size`` granularity.

    PyTorch ``DataLoader`` dispatches batch ``b`` to worker ``b % num_workers``. Interleaving
    ``num_workers`` disjoint segments of ``stream`` by ``batch_size`` ensures each worker reads
    its own contiguous sequence of row groups without duplicating another worker's cache misses.
    """
    if num_workers <= 1 or batch_size <= 0:
        return stream
    full_batches_per_worker = len(stream) // (num_workers * batch_size)
    if full_batches_per_worker <= 1:
        return stream
    span = full_batches_per_worker * batch_size
    sub_streams = [stream[w * span : (w + 1) * span] for w in range(num_workers)]
    out: list[int] = []
    for b in range(full_batches_per_worker):
        start = b * batch_size
        end = start + batch_size
        for w in range(num_workers):
            out.extend(sub_streams[w][start:end])
    tail_start = num_workers * span
    if tail_start < len(stream):
        out.extend(stream[tail_start:])
    return out


def _parquet_meta(dataset) -> dict:
    """The dataset's per-year Parquet metadata (empty for non-Parquet datasets)."""
    store = getattr(dataset, "parquet_store", None)
    return getattr(store, "meta", {})


def _locality_key(parquet_meta: dict, key, row):
    """Derive a cache-locality key for a dataset entry."""
    # Parquet branch: key is ('parquet', year_name)
    if isinstance(key, tuple) and len(key) == 2 and key[0] == "parquet":
        yr_name = key[1]
        meta = parquet_meta.get(yr_name, {})
        rg_of_row = meta.get("rg_of_row")
        if rg_of_row is not None and 0 <= row < len(rg_of_row):
            return ("parquet", yr_name, int(rg_of_row[row]))
        return ("parquet", yr_name, -1)

    # Legacy shard branch: key is (pair, tf, year_ident, chunk_idx)
    if isinstance(key, tuple):
        return ("shard",) + tuple(str(x) for x in key)

    # Fallback
    return ("unknown", str(key))


@dataclass
class _SamplerCursor:
    """Worker, batch-size, DDP rank, and intra-epoch resume offset state."""

    num_workers: int = 0
    batch_size: int = 0
    start_batch: int = 0
    rank: int = 0
    world_size: int = 1


class RowGroupAwareSampler(Sampler):
    """
    Shuffles at the row-group level with DDP rank sharding and per-worker stream locality.
    """

    def __init__(self, dataset, shuffle: bool = True, seed: int = 42):
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        rank, world_size = _rank_world()
        self._cursor = _SamplerCursor(rank=rank, world_size=world_size)

        # Bucket sample indices by their locality key.
        #   Parquet:     ('parquet', year, row_group_id)
        #   Legacy .npy: ('shard', pair, tf, year_ident, chunk_idx)
        self._groups = {}
        self._flat_order = []

        parquet_meta = _parquet_meta(dataset)
        index = getattr(dataset, "_index", [])
        for i, entry in enumerate(index):
            try:
                _p_idx, _tf, key, row = entry
            except (ValueError, TypeError):
                self._flat_order.append(i)
                continue

            locality_key = _locality_key(parquet_meta, key, row)
            self._groups.setdefault(locality_key, []).append(i)
            self._flat_order.append(i)

        self._group_keys = list(self._groups.keys())

    def configure_workers(self, num_workers: int, batch_size: int) -> None:
        """Record active DataLoader ``num_workers`` and ``batch_size`` for stream interleaving."""
        self._cursor.num_workers = max(0, num_workers)
        self._cursor.batch_size = max(0, batch_size)
        self._cursor.rank, self._cursor.world_size = _rank_world()

    @property
    def num_groups(self) -> int:
        """Number of cache-locality groups the sampler shuffles between."""
        return len(self._group_keys)

    def set_epoch(self, epoch: int):
        """Reseed shuffling for a new epoch."""
        self.epoch = epoch
        self._cursor.start_batch = 0
        self._cursor.rank, self._cursor.world_size = _rank_world()

    def set_start_batch(self, start_batch: int, batch_size: int | None = None) -> None:
        """Start the next iteration at ``start_batch`` without reading earlier batches."""
        if batch_size is not None and batch_size > 0:
            self._cursor.batch_size = batch_size
        self._cursor.start_batch = max(0, int(start_batch))

    def _fit_rank_length(self, stream: list[int], target_len: int) -> list[int]:
        """Pad or trim ``stream`` to ``target_len`` so every DDP rank runs identical step counts."""
        if target_len <= 0:
            return []
        if len(stream) >= target_len:
            return stream[:target_len]
        if not stream:
            return self._flat_order[:target_len]
        reps = math.ceil(target_len / len(stream))
        return (stream * reps)[:target_len]

    def __iter__(self):
        target_len = len(self)
        cur = self._cursor
        start_batch = cur.start_batch
        cur.start_batch = 0
        offset = start_batch * cur.batch_size if start_batch > 0 and cur.batch_size > 0 else 0
        if target_len == 0 or offset >= target_len:
            return
        if not self.shuffle:
            if cur.world_size > 1:
                base = self._flat_order[cur.rank :: cur.world_size]
                stream = self._fit_rank_length(base, target_len)
            else:
                stream = self._flat_order
            yield from stream[offset:]
            return

        rng = np.random.default_rng(self.seed + self.epoch)

        keys = list(self._group_keys)
        rng.shuffle(keys)
        if 1 < cur.world_size <= len(keys):
            rank_keys = keys[cur.rank :: cur.world_size]
        else:
            rank_keys = keys

        rank_rng = np.random.default_rng(self.seed + self.epoch * 1009 + cur.rank)
        stream: list[int] = []
        for k in rank_keys:
            stream.extend(_shuffle_within_group(self._groups[k], rank_rng))

        if cur.world_size > 1:
            if len(keys) < cur.world_size:
                stream = stream[cur.rank :: cur.world_size]
            stream = self._fit_rank_length(stream, target_len)

        stream = _interleave_worker_streams(stream, cur.num_workers, cur.batch_size)
        yield from stream[offset:]

    def __len__(self):
        total = len(self._flat_order)
        if total == 0 or self._cursor.world_size <= 1:
            return total
        return math.ceil(total / self._cursor.world_size)
