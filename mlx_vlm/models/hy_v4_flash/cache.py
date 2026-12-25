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
        self.left_pad: int = 0
        self.right_pad: int = 0
        self.rope_delta: int = 0
        self.has_mrope: bool = False
        self.last_t_pos: int = -1

    def memory_profile(self, token_count):
        size = cache_nbytes(self.history)
        return CacheMemory(source_bytes=size, fixed_bytes=size)

    def build_ngram_tokens(
        self,
        input_ids: mx.array,
        valid_mask: Optional[mx.array] = None,
    ) -> mx.array:
        batch_size, seq_len = input_ids.shape
        prefix_len = self.ngram_size - 1
        ids = input_ids.astype(mx.int32)
        valid = None if valid_mask is None else valid_mask.astype(mx.bool_)
        if valid is not None:
            ids = mx.where(valid, ids, self.pad_id)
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
        if valid is None:
            shifted = [
                full[:, (prefix_len - shift) : (prefix_len - shift + seq_len)]
                for shift in range(self.ngram_size)
            ]
            self.history = full[:, -prefix_len:]
        else:
            prefix_valid = mx.ones((batch_size, prefix_len), dtype=mx.bool_)
            full_valid = mx.concatenate([prefix_valid, valid], axis=1)
            shifted = [full[:, prefix_len : prefix_len + seq_len]]
            blocked = mx.zeros((batch_size, seq_len), dtype=mx.bool_)
            for shift in range(1, self.ngram_size):
                start = prefix_len - shift
                prev_ids = full[:, start : start + seq_len]
                prev_valid = full_valid[:, start : start + seq_len]
                blocked = blocked | (~prev_valid)
                shifted.append(mx.where(blocked, self.pad_id, prev_ids))

            tail_ids = full[:, -prefix_len:]
            tail_valid = full_valid[:, -prefix_len:]
            seen_invalid = mx.zeros((batch_size,), dtype=mx.bool_)
            cols = []
            for j in range(prefix_len - 1, -1, -1):
                seen_invalid = seen_invalid | (~tail_valid[:, j])
                cols.append(mx.where(seen_invalid, self.pad_id, tail_ids[:, j]))
            self.history = mx.stack(list(reversed(cols)), axis=1)

        self.offset += seq_len
        return mx.stack(shifted, axis=-1)

    def extract(self, idx):
        cache = EngramHistoryCache(self.ngram_size, self.pad_id)
        cache.offset = self.offset
        cache.left_pad = self.left_pad
        cache.right_pad = self.right_pad
        cache.rope_delta = self.rope_delta
        cache.has_mrope = self.has_mrope
        cache.last_t_pos = self.last_t_pos
        if self.history is not None:
            cache.history = self.history[idx : idx + 1]
        return cache

    def is_trimmable(self) -> bool:
        return False

    def size(self) -> int:
        return self.offset

    def empty(self) -> bool:
        return (
            self.history is None
            and self.offset == 0
            and self.left_pad == 0
            and self.right_pad == 0
        )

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
        return tuple(
            map(
                str,
                (
                    self.ngram_size,
                    self.pad_id,
                    self.offset,
                    self.left_pad,
                    self.right_pad,
                    self.rope_delta,
                    int(self.has_mrope),
                    self.last_t_pos,
                ),
            )
        )

    @meta_state.setter
    def meta_state(self, v):
        vals = tuple(map(int, v))
        self.rope_delta = 0
        self.has_mrope = False
        self.last_t_pos = -1
        if len(vals) == 3:
            self.ngram_size, self.pad_id, self.offset = vals
            self.left_pad = 0
            self.right_pad = 0
        elif len(vals) == 4:
            self.ngram_size, self.pad_id, self.offset, self.left_pad = vals
            self.right_pad = 0
        elif len(vals) == 5:
            (
                self.ngram_size,
                self.pad_id,
                self.offset,
                self.left_pad,
                self.right_pad,
            ) = vals
        else:
            (
                self.ngram_size,
                self.pad_id,
                self.offset,
                self.left_pad,
                self.right_pad,
                self.rope_delta,
                has_mrope,
                self.last_t_pos,
            ) = vals[:8]
            self.has_mrope = bool(has_mrope)


class CompressedIndexerCache(_BaseCache):
    """Stores pooled compressed indexer keys plus the partial-group uncompressed tail."""

    def __init__(self, compress_ratio: int = 4):
        self.compress_ratio = compress_ratio
        self.compressed_keys: Optional[mx.array] = None
        self.tail_keys: Optional[mx.array] = None
        self.tail_cos: Optional[mx.array] = None
        self.tail_sin: Optional[mx.array] = None
        self.offset: int = 0
        self.left_pad: int = 0
        self.right_pad: int = 0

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
        return (
            self.compressed_keys is None
            and self.tail_keys is None
            and self.offset == 0
            and self.left_pad == 0
            and self.right_pad == 0
        )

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
        return tuple(
            map(
                str,
                (self.compress_ratio, self.offset, self.left_pad, self.right_pad),
            )
        )

    @meta_state.setter
    def meta_state(self, v):
        vals = tuple(map(int, v))
        if len(vals) == 2:
            self.compress_ratio, self.offset = vals
            self.left_pad = 0
            self.right_pad = 0
        elif len(vals) == 3:
            self.compress_ratio, self.offset, self.left_pad = vals
            self.right_pad = 0
        else:
            self.compress_ratio, self.offset, self.left_pad, self.right_pad = vals

    def extract(self, idx):
        cache = CompressedIndexerCache(self.compress_ratio)
        cache.offset = self.offset
        cache.left_pad = self.left_pad
        cache.right_pad = self.right_pad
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

    def __init__(self, max_size: int, keep: int = 0):
        super().__init__(max_size=max_size, keep=keep)
        self.left_pad: int = 0
        self.right_pad: int = 0
        self.rope_delta: int = 0
        self.has_mrope: bool = False
        self.last_t_pos: int = -1

    @property
    def meta_state(self):
        return tuple(
            map(
                str,
                (
                    self.keep,
                    self.max_size,
                    self.offset,
                    self._idx,
                    self.left_pad,
                    self.right_pad,
                    self.rope_delta,
                    int(self.has_mrope),
                    self.last_t_pos,
                ),
            )
        )

    @meta_state.setter
    def meta_state(self, v):
        vals = tuple(map(int, v))
        self.rope_delta = 0
        self.has_mrope = False
        self.last_t_pos = -1
        if len(vals) == 4:
            self.keep, self.max_size, self.offset, self._idx = vals
            self.left_pad = 0
            self.right_pad = 0
        elif len(vals) == 5:
            self.keep, self.max_size, self.offset, self._idx, self.left_pad = vals
            self.right_pad = 0
        elif len(vals) == 6:
            (
                self.keep,
                self.max_size,
                self.offset,
                self._idx,
                self.left_pad,
                self.right_pad,
            ) = vals
        else:
            (
                self.keep,
                self.max_size,
                self.offset,
                self._idx,
                self.left_pad,
                self.right_pad,
                self.rope_delta,
                has_mrope,
                self.last_t_pos,
            ) = vals[:9]
            self.has_mrope = bool(has_mrope)

    def is_trimmable(self) -> bool:
        return False

    def prefix_cache_merge(self, rows, prefix_lens):
        return None


class HyV4FlashSparseCache(CacheList):
    """Sparse-layer CacheList holding HyV4KVCache, CompressedIndexerCache, and optional EngramHistoryCache."""

    def __init__(
        self,
        kv_cache: Optional[HyV4KVCache] = None,
        indexer_cache: Optional[CompressedIndexerCache] = None,
        *,
        compress_ratio: int = 4,
        engram_history: Optional[EngramHistoryCache] = None,
    ):
        children = [
            kv_cache if kv_cache is not None else HyV4KVCache(),
            (
                indexer_cache
                if indexer_cache is not None
                else CompressedIndexerCache(compress_ratio=compress_ratio)
            ),
        ]
        if engram_history is not None:
            children.append(engram_history)
        super().__init__(*children)

    @property
    def engram_history(self) -> Optional[EngramHistoryCache]:
        for child in self.caches[2:]:
            if isinstance(child, EngramHistoryCache):
                return child
        return None

    @engram_history.setter
    def engram_history(self, value: Optional[EngramHistoryCache]) -> None:
        base = [c for c in self.caches if not isinstance(c, EngramHistoryCache)]
        if value is not None:
            base.append(value)
        self.caches = tuple(base)

    @classmethod
    def from_state(cls, state, meta_state):
        registry = {
            "HyV4KVCache": HyV4KVCache,
            "CompressedIndexerCache": CompressedIndexerCache,
            "EngramHistoryCache": EngramHistoryCache,
        }
        obj = cls.__new__(cls)
        obj.caches = tuple(
            registry[name].from_state(s, m) for s, name, m in zip(state, *meta_state)
        )
        return obj

    def is_trimmable(self) -> bool:
        return False


__all__ = [
    "CompressedIndexerCache",
    "EngramHistoryCache",
    "HyV4FlashRotatingKVCache",
    "HyV4FlashSparseCache",
    "HyV4KVCache",
]
