from dataclasses import replace
from typing import Optional

import mlx.core as mx

from ..cache import CacheList, CacheMemory, RotatingKVCache, _BaseCache, cache_nbytes
from ..hy_v4.cache import HyV4KVCache


class EngramHistoryCache(_BaseCache):
    """Tracks the trailing `ngram_size - 1` raw token IDs for incremental Engram hashing."""

    def __init__(self, ngram_size: int = 3, pad_id: int = 120002):
        self.ngram_size = ngram_size
        self.pad_id = pad_id
        self.history: Optional[mx.array] = None
        self.offset: int = 0

    def memory_profile(self, token_count):
        size = cache_nbytes(self.history)
        return CacheMemory(source_bytes=size, fixed_bytes=size)

    def build_ngram_tokens(self, input_ids: mx.array) -> mx.array:
        batch_size, seq_len = input_ids.shape
        prefix_len = self.ngram_size - 1
        ids = input_ids.astype(mx.int32)
        if prefix_len == 0:
            self.offset += seq_len
            return ids[..., None]

        if self.history is None:
            prefix = mx.full((batch_size, prefix_len), self.pad_id, dtype=mx.int32)
        else:
            hist = self.history
            if hist.shape[1] < prefix_len:
                pad = mx.full(
                    (batch_size, prefix_len - hist.shape[1]),
                    self.pad_id,
                    dtype=mx.int32,
                )
                prefix = mx.concatenate([pad, hist], axis=1)
            else:
                prefix = hist[:, -prefix_len:]

        full = mx.concatenate([prefix, ids], axis=1)
        shifted = [
            full[:, (prefix_len - shift) : (prefix_len - shift + seq_len)]
            for shift in range(self.ngram_size)
        ]
        self.history = full[:, -prefix_len:]
        self.offset += seq_len
        return mx.stack(shifted, axis=-1)

    def is_trimmable(self) -> bool:
        return False

    def size(self) -> int:
        return self.offset

    def empty(self) -> bool:
        return self.history is None

    @property
    def nbytes(self) -> int:
        return 0 if self.history is None else self.history.nbytes

    @property
    def state(self):
        return [self.history]

    @state.setter
    def state(self, v):
        self.history = v[0] if v else None

    @property
    def meta_state(self):
        return tuple(map(str, (self.ngram_size, self.pad_id, self.offset)))

    @meta_state.setter
    def meta_state(self, v):
        self.ngram_size, self.pad_id, self.offset = map(int, v)


class CompressedIndexerCache(_BaseCache):
    """Stores pooled compressed indexer keys plus the partial-group uncompressed tail."""

    def __init__(self, compress_ratio: int = 4):
        self.compress_ratio = compress_ratio
        self.compressed_keys: Optional[mx.array] = None
        self.tail_keys: Optional[mx.array] = None
        self.tail_cos: Optional[mx.array] = None
        self.tail_sin: Optional[mx.array] = None
        self.offset: int = 0

    def memory_profile(self, token_count):
        size = self.nbytes
        pooled = self.compressed_keys
        pooled_bytes = cache_nbytes(pooled)
        capacity = 0 if pooled is None else pooled.shape[1]
        return CacheMemory(
            source_bytes=size,
            fixed_bytes=size - pooled_bytes,
            bytes_per_token=(
                pooled_bytes / capacity / self.compress_ratio if capacity else 0
            ),
            step=self.compress_ratio,
        )

    def is_trimmable(self) -> bool:
        return False

    def size(self) -> int:
        return self.offset

    def empty(self) -> bool:
        return self.compressed_keys is None and self.tail_keys is None

    @property
    def nbytes(self) -> int:
        return sum(
            cache_nbytes(arr)
            for arr in (
                self.compressed_keys,
                self.tail_keys,
                self.tail_cos,
                self.tail_sin,
            )
        )

    @property
    def state(self):
        return [
            self.compressed_keys,
            self.tail_keys,
            self.tail_cos,
            self.tail_sin,
        ]

    @state.setter
    def state(self, v):
        self.compressed_keys, self.tail_keys, self.tail_cos, self.tail_sin = v

    @property
    def meta_state(self):
        return tuple(map(str, (self.compress_ratio, self.offset)))

    @meta_state.setter
    def meta_state(self, v):
        self.compress_ratio, self.offset = map(int, v)

    def extract(self, idx):
        cache = CompressedIndexerCache(self.compress_ratio)
        cache.offset = self.offset
        if self.compressed_keys is not None:
            cache.compressed_keys = self.compressed_keys[idx : idx + 1]
        if self.tail_keys is not None:
            cache.tail_keys = self.tail_keys[idx : idx + 1]
        if self.tail_cos is not None:
            cache.tail_cos = self.tail_cos[idx : idx + 1]
        if self.tail_sin is not None:
            cache.tail_sin = self.tail_sin[idx : idx + 1]
        return cache


class HyV4FlashRotatingKVCache(RotatingKVCache):
    """Rotating SWA cache whose `is_trimmable()` returns False for HY4.1-Flash."""

    engram_history: Optional[EngramHistoryCache] = None

    def __init__(
        self,
        max_size: int,
        keep: int = 0,
        engram_history: Optional[EngramHistoryCache] = None,
    ):
        super().__init__(max_size=max_size, keep=keep)
        self.engram_history = engram_history

    def memory_profile(self, token_count):
        profile = super().memory_profile(token_count)
        extra = self.engram_history.nbytes if self.engram_history is not None else 0
        if extra:
            profile = replace(
                profile,
                source_bytes=profile.source_bytes + extra,
                fixed_bytes=profile.fixed_bytes + extra,
            )
        return profile

    def is_trimmable(self) -> bool:
        return False

    @property
    def nbytes(self) -> int:
        base = super().nbytes
        extra = self.engram_history.nbytes if self.engram_history is not None else 0
        return base + extra

    def prefix_cache_snapshot(self):
        snap = super().prefix_cache_snapshot()
        if self.engram_history is not None:
            snap["engram_history"] = self.engram_history.prefix_cache_snapshot()
        return snap

    def prefix_cache_restore(self, snapshot):
        super().prefix_cache_restore(snapshot)
        eh_snap = snapshot.get("engram_history")
        if eh_snap is not None:
            if self.engram_history is None:
                self.engram_history = EngramHistoryCache()
            self.engram_history.prefix_cache_restore(eh_snap)

    def prefix_cache_merge(self, rows, prefix_lens):
        return None


class HyV4FlashSparseCache(CacheList):
    """Sparse-layer CacheList holding HyV4KVCache, CompressedIndexerCache, and optional EngramHistoryCache."""

    engram_history: Optional[EngramHistoryCache] = None

    def __init__(
        self,
        kv_cache: Optional[HyV4KVCache] = None,
        indexer_cache: Optional[CompressedIndexerCache] = None,
        *,
        compress_ratio: int = 4,
        engram_history: Optional[EngramHistoryCache] = None,
    ):
        super().__init__(
            kv_cache if kv_cache is not None else HyV4KVCache(),
            (
                indexer_cache
                if indexer_cache is not None
                else CompressedIndexerCache(compress_ratio=compress_ratio)
            ),
        )
        self.engram_history = engram_history

    @classmethod
    def from_state(cls, state, meta_state):
        registry = {
            "HyV4KVCache": HyV4KVCache,
            "CompressedIndexerCache": CompressedIndexerCache,
            "EngramHistoryCache": EngramHistoryCache,
        }
        obj = cls.__new__(cls)
        obj.engram_history = None
        obj.caches = tuple(
            registry[name].from_state(s, m)
            for s, name, m in zip(state, *meta_state)
        )
        return obj

    def is_trimmable(self) -> bool:
        return False

    @property
    def nbytes(self) -> int:
        base = super().nbytes
        extra = self.engram_history.nbytes if self.engram_history is not None else 0
        return base + extra

    def prefix_cache_snapshot(self):
        snap = super().prefix_cache_snapshot()
        if self.engram_history is not None:
            snap["engram_history"] = self.engram_history.prefix_cache_snapshot()
        return snap

    def prefix_cache_restore(self, snapshot):
        super().prefix_cache_restore(snapshot)
        eh_snap = snapshot.get("engram_history")
        if eh_snap is not None:
            if self.engram_history is None:
                self.engram_history = EngramHistoryCache()
            self.engram_history.prefix_cache_restore(eh_snap)


__all__ = [
    "CompressedIndexerCache",
    "EngramHistoryCache",
    "HyV4FlashRotatingKVCache",
    "HyV4FlashSparseCache",
    "HyV4KVCache",
]
