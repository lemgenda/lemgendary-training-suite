"""Forex shard loading: the Parquet row-group LRU cache and chunked .npy shards."""

from __future__ import annotations

from collections import OrderedDict
import logging
import os
from typing import Any, Literal

import numpy as np
import psutil
import pyarrow.parquet as pq
import torch

from data.forex_spec import (
    shard_file_paths,
)

logger = logging.getLogger("lemtrain.data.forex_dataset")


def _default_max_cached_groups() -> int:
    """Scale row-group LRU capacity to host RAM (32 on >=16 GB hosts like Kaggle, else 12)."""
    try:
        ram_gb = psutil.virtual_memory().total / (1024**3)
    except OSError:
        return 12
    world_size = max(1, int(os.environ.get("WORLD_SIZE", "1")))
    if ram_gb >= 24.0:
        return 32 if world_size <= 1 else 24
    if ram_gb >= 16.0:
        return 20 if world_size <= 1 else 16
    return 12


def safe_from_numpy(arr: np.ndarray) -> torch.Tensor:
    """Convert a NumPy array to a writable, C-contiguous float32 PyTorch tensor."""
    if arr.dtype == np.float32 and arr.flags["C_CONTIGUOUS"] and arr.flags["WRITEABLE"]:
        return torch.from_numpy(arr)
    return torch.from_numpy(np.array(arr, dtype=np.float32, copy=True))


class _DecodedRowGroup:
    """Flat contiguous float32 buffer + per-row slice metadata for one Parquet row group."""

    __slots__ = ("flat", "offsets", "seq_lens", "n_feats", "fallback_rows")

    def __init__(
        self,
        flat: np.ndarray | None,
        offsets: np.ndarray | None,
        seq_lens: np.ndarray,
        n_feats: np.ndarray,
        fallback_rows: list[np.ndarray] | None = None,
    ) -> None:
        self.flat = flat
        self.offsets = offsets
        self.seq_lens = seq_lens
        self.n_feats = n_feats
        self.fallback_rows = fallback_rows

    def row(self, rg_offset: int) -> np.ndarray:
        """Return a zero-copy float32 view of ``rg_offset`` with shape ``(seq_len, n_features)``."""
        if self.fallback_rows is not None:
            return self.fallback_rows[rg_offset]
        assert self.flat is not None and self.offsets is not None
        start = int(self.offsets[rg_offset])
        end = int(self.offsets[rg_offset + 1])
        s_len = int(self.seq_lens[rg_offset])
        n_f = int(self.n_feats[rg_offset])
        return self.flat[start:end].reshape(s_len, n_f)


class ParquetRowGroupCache:
    """
    Fork-safe, O(1) LRU cache for Parquet row groups.

    Opens ``pyarrow.parquet.ParquetFile`` lazily per worker PID (never shared
    across ``fork()`` and never pickled across ``spawn``), avoiding shared file-
    descriptor and Arrow thread-pool contention across DataLoader workers.

    Row groups are decoded in a single flat C buffer copy instead of a 5,000-row
    Python loop, and indexed in O(1) via precomputed ``_rg_of_row`` /
    ``_rg_offset_of_row`` arrays and an ``OrderedDict`` LRU.
    """

    def __init__(self, parquet_path: str, max_cached_groups: int | None = None):
        self.parquet_path = parquet_path
        self.max_cached = (
            max_cached_groups if max_cached_groups is not None else _default_max_cached_groups()
        )
        self._pf: pq.ParquetFile | None = None
        self._pf_pid: int | None = None
        self._cache: OrderedDict[int, _DecodedRowGroup] = OrderedDict()

        pf = pq.ParquetFile(parquet_path)
        metadata = pf.metadata
        num_rgs = pf.num_row_groups
        self.rg_starts: list[int] = []
        rg_lengths: list[int] = []
        curr = 0
        for i in range(num_rgs):
            n_r = metadata.row_group(i).num_rows
            self.rg_starts.append(curr)
            rg_lengths.append(n_r)
            curr += n_r
        self.total_rows = curr

        # Precompute O(1) row -> (rg_idx, rg_offset) lookup tables (shared CoW across fork).
        self._rg_of_row = np.empty(self.total_rows, dtype=np.int32)
        self._rg_offset_of_row = np.empty(self.total_rows, dtype=np.int32)
        for rg_idx, (rg_start, n_r) in enumerate(zip(self.rg_starts, rg_lengths, strict=False)):
            rg_end = rg_start + n_r
            self._rg_of_row[rg_start:rg_end] = rg_idx
            self._rg_offset_of_row[rg_start:rg_end] = np.arange(n_r, dtype=np.int32)
        del pf

    def __getstate__(self) -> dict[str, Any]:
        """Drop unpicklable Arrow reader and transient decoded cache when spawning workers."""
        state = self.__dict__.copy()
        state["_pf"] = None
        state["_pf_pid"] = None
        state["_cache"] = OrderedDict()
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)

    def _reader(self) -> pq.ParquetFile:
        """Return a process-local ParquetFile reader (reopened automatically after fork)."""
        pid = os.getpid()
        if self._pf is None or self._pf_pid != pid:
            self._pf = pq.ParquetFile(self.parquet_path)
            self._pf_pid = pid
            self._cache.clear()
        return self._pf

    @property
    def pf(self) -> pq.ParquetFile:
        """Process-local ParquetFile handle."""
        return self._reader()

    @property
    def num_row_groups(self) -> int:
        """Number of row groups in the Parquet file."""
        return len(self.rg_starts)

    @property
    def metadata(self):
        """Parquet file metadata."""
        return self._reader().metadata

    def row_group_of_rows(self) -> np.ndarray:
        """Return the row-group number of every row (``RowGroupAwareSampler`` input)."""
        return self._rg_of_row

    def _decode_row_group(self, rg_idx: int) -> _DecodedRowGroup:
        """Decode a full row group via single-copy Arrow buffer extraction."""
        rg_tbl = self._reader().read_row_group(
            rg_idx, columns=["features", "seq_len", "n_features"]
        )
        feats = rg_tbl["features"].combine_chunks()
        seq_lens = np.ascontiguousarray(rg_tbl["seq_len"].to_numpy())
        n_feats = np.ascontiguousarray(rg_tbl["n_features"].to_numpy())
        num_rows = len(seq_lens)

        buffers = feats.buffers()
        has_flat_buf = (
            feats.null_count == 0
            and len(buffers) >= 3
            and buffers[1] is not None
            and buffers[2] is not None
        )
        if has_flat_buf:
            off_dtype = np.int64 if feats.type.id == 35 else np.int32  # 35 = large_binary
            byte_off = feats.offset * np.dtype(off_dtype).itemsize
            byte_offsets = np.frombuffer(
                buffers[1], dtype=off_dtype, count=num_rows + 1, offset=byte_off
            )
            base_byte = int(byte_offsets[0])
            total_bytes = int(byte_offsets[-1]) - base_byte
            float_offsets = np.ascontiguousarray((byte_offsets - base_byte) >> 2, dtype=np.int32)
            flat = np.frombuffer(
                buffers[2], dtype=np.float32, count=total_bytes >> 2, offset=base_byte
            ).copy()
            return _DecodedRowGroup(
                flat=flat, offsets=float_offsets, seq_lens=seq_lens, n_feats=n_feats
            )

        decoded: list[np.ndarray] = []
        append = decoded.append
        for i in range(num_rows):
            buf = feats[i].as_buffer()
            arr = np.frombuffer(buf, dtype=np.float32).reshape(int(seq_lens[i]), int(n_feats[i]))
            append(np.ascontiguousarray(arr))
        return _DecodedRowGroup(
            flat=None, offsets=None, seq_lens=seq_lens, n_feats=n_feats, fallback_rows=decoded
        )

    def get_row_features(self, global_row_idx: int) -> np.ndarray:
        """Return the decoded feature window for a global row, filling the O(1) LRU on a miss."""
        rg_idx = int(self._rg_of_row[global_row_idx])
        rg_offset = int(self._rg_offset_of_row[global_row_idx])

        cache = self._cache
        cached = cache.get(rg_idx)
        if cached is None:
            cached = self._decode_row_group(rg_idx)
            cache[rg_idx] = cached
            if len(cache) > self.max_cached:
                cache.popitem(last=False)
        else:
            cache.move_to_end(rg_idx)

        return cached.row(rg_offset)


def load_shard(
    shard_dir: str,
    chunk_idx: int | None = None,
    mmap_mode: Literal["c", "r", "r+", "w+"] | None = None,
) -> tuple:
    """
    Loads OHLCV indicator tensor, direction targets, magnitude targets, and timestamps.
    Supports both unchunked shards (X.npy) and chunked shards (X_chunk{c}.npy).
    """
    x_path, ydir_path, ymag_path, ts_path = shard_file_paths(shard_dir, chunk_idx)

    if not (os.path.exists(x_path) and os.path.exists(ydir_path) and os.path.exists(ymag_path)):
        return (None, None, None, None)
    try:
        x_data = np.load(x_path, mmap_mode=mmap_mode)
        y_dir = np.load(ydir_path, mmap_mode=mmap_mode)
        y_mag = np.load(ymag_path, mmap_mode=mmap_mode)
        timestamps = np.load(ts_path, mmap_mode=mmap_mode) if os.path.exists(ts_path) else None
        return (x_data, y_dir, y_mag, timestamps)
    except (OSError, ValueError, EOFError) as e:
        # np.load: OSError for unreadable files; ValueError/EOFError for corrupt/truncated arrays.
        logger.warning("Failed to load shard from %s (chunk: %s): %s", shard_dir, chunk_idx, e)
        print(f" [WARNING] Failed to load shard from {shard_dir} (chunk: {chunk_idx}): {e}")
        return (None, None, None, None)
