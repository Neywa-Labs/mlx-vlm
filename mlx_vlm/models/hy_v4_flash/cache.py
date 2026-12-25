from typing import Optional, Tuple

import mlx.core as mx

from ..cache import CacheList, CacheMemory, RotatingKVCache, _BaseCache, cache_nbytes
from ..hy_v4.cache import HyV4KVCache


def _encode_int_tuple(values: Tuple[int, ...]) -> str:
    return ",".join(str(int(v)) for v in values)


def _decode_int_tuple(raw: str) -> Tuple[int, ...]:
    if not raw:
        return ()
    return tuple(int(part) for part in raw.split(",") if part)


def _slice_row_tuple(values: Tuple[int, ...], idx: int) -> Tuple[int, ...]:
    if not values:
        return ()
    if len(values) == 1:
        return values
    return (values[idx],)


class EngramHistoryCache(_BaseCache):
    """Tracks the trailing `ngram_size - 1` raw token IDs for incremental Engram hashing."""

    def __init__(self, ngram_size: int = 3, pad_id: int = 120002):
        self.ngram_size = ngram_size
        self.pad_id = pad_id
        self.history: Optional[mx.array] = None
        self.offset: int = 0
        self.left_pad: int = 0
        self.right_pad: int = 0
        self.rope_deltas: Tuple[int, ...] = ()
        self.has_mrope: bool = False
        self.last_t_positions: Tuple[int, ...] = ()

    @property
    def rope_delta(self) -> int:
        return self.rope_deltas[0] if self.rope_deltas else 0

    @rope_delta.setter
    def rope_delta(self, value: int) -> None:
        self.rope_deltas = (int(value),)

    @property
    def last_t_pos(self) -> int:
        return self.last_t_positions[0] if self.last_t_positions else -1

    @last_t_pos.setter
    def last_t_pos(self, value: int) -> None:
        self.last_t_positions = (int(value),)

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
        if self.history is not None:
            batch_size = int(self.history.shape[0])
            row = idx + batch_size if idx < 0 else idx
            if row < 0 or row >= batch_size:
                raise IndexError(
                    f"EngramHistoryCache row index {idx} out of range for batch size {batch_size}"
                )
            cache.history = mx.contiguous(self.history[row : row + 1])
        else:
            batch_size = max(len(self.rope_deltas), len(self.last_t_positions), 1)
            row = idx + batch_size if idx < 0 else idx
            if row < 0 or row >= batch_size:
                raise IndexError(
                    f"EngramHistoryCache row index {idx} out of range for batch size {batch_size}"
                )
        cache.rope_deltas = _slice_row_tuple(self.rope_deltas, row)
        cache.has_mrope = self.has_mrope
        cache.last_t_positions = _slice_row_tuple(self.last_t_positions, row)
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
        return (
            str(self.ngram_size),
            str(self.pad_id),
            str(self.offset),
            str(self.left_pad),
            str(self.right_pad),
            _encode_int_tuple(self.rope_deltas),
            str(int(self.has_mrope)),
            _encode_int_tuple(self.last_t_positions),
        )

    @meta_state.setter
    def meta_state(self, v):
        raw = tuple(v)
        self.rope_deltas = ()
        self.has_mrope = False
        self.last_t_positions = ()
        if len(raw) == 3:
            self.ngram_size, self.pad_id, self.offset = map(int, raw)
            self.left_pad = 0
            self.right_pad = 0
        elif len(raw) == 4:
            self.ngram_size, self.pad_id, self.offset, self.left_pad = map(int, raw)
            self.right_pad = 0
        elif len(raw) == 5:
            (
                self.ngram_size,
                self.pad_id,
                self.offset,
                self.left_pad,
                self.right_pad,
            ) = map(int, raw)
        else:
            (
                self.ngram_size,
                self.pad_id,
                self.offset,
                self.left_pad,
                self.right_pad,
            ) = map(int, raw[:5])
            self.rope_deltas = _decode_int_tuple(str(raw[5]))
            self.has_mrope = bool(int(raw[6]))
            self.last_t_positions = _decode_int_tuple(str(raw[7]))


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
        first = next(
            (
                arr
                for arr in (
                    self.compressed_keys,
                    self.tail_keys,
                    self.tail_cos,
                    self.tail_sin,
                )
                if arr is not None
            ),
            None,
        )
        if first is None:
            if idx not in (0, -1):
                raise IndexError("CompressedIndexerCache row index out of range")
            return cache
        batch_size = int(first.shape[0])
        row = idx + batch_size if idx < 0 else idx
        if row < 0 or row >= batch_size:
            raise IndexError(
                f"CompressedIndexerCache row index {idx} out of range for batch size {batch_size}"
            )
        if self.compressed_keys is not None:
            cache.compressed_keys = mx.contiguous(self.compressed_keys[row : row + 1])
        if self.tail_keys is not None:
            cache.tail_keys = mx.contiguous(self.tail_keys[row : row + 1])
        if self.tail_cos is not None:
            cache.tail_cos = mx.contiguous(self.tail_cos[row : row + 1])
        if self.tail_sin is not None:
            cache.tail_sin = mx.contiguous(self.tail_sin[row : row + 1])
        return cache


class HyV4FlashRotatingKVCache(RotatingKVCache):
    """Rotating SWA cache whose `is_trimmable()` returns False for HY4.1-Flash."""

    def __init__(self, max_size: int, keep: int = 0):
        super().__init__(max_size=max_size, keep=keep)
        self.left_pad: int = 0
        self.right_pad: int = 0
        self.rope_deltas: Tuple[int, ...] = ()
        self.has_mrope: bool = False
        self.last_t_positions: Tuple[int, ...] = ()

    @property
    def rope_delta(self) -> int:
        return self.rope_deltas[0] if self.rope_deltas else 0

    @rope_delta.setter
    def rope_delta(self, value: int) -> None:
        self.rope_deltas = (int(value),)

    @property
    def last_t_pos(self) -> int:
        return self.last_t_positions[0] if self.last_t_positions else -1

    @last_t_pos.setter
    def last_t_pos(self, value: int) -> None:
        self.last_t_positions = (int(value),)

    def extract(self, idx):
        cache = HyV4FlashRotatingKVCache(max_size=self.max_size, keep=self.keep)
        cache.offset = self.offset
        cache._idx = self._idx
        cache.left_pad = self.left_pad
        cache.right_pad = self.right_pad
        if self.keys is not None:
            batch_size = int(self.keys.shape[0])
            row = idx + batch_size if idx < 0 else idx
            if row < 0 or row >= batch_size:
                raise IndexError(
                    f"HyV4FlashRotatingKVCache row index {idx} out of range for batch size {batch_size}"
                )
            cache.keys = mx.contiguous(self.keys[row : row + 1])
            cache.values = mx.contiguous(self.values[row : row + 1])
        else:
            if idx not in (0, -1):
                raise IndexError("HyV4FlashRotatingKVCache row index out of range")
            row = 0
        cache.rope_deltas = _slice_row_tuple(self.rope_deltas, row)
        cache.has_mrope = self.has_mrope
        cache.last_t_positions = _slice_row_tuple(self.last_t_positions, row)
        return cache

    @property
    def meta_state(self):
        return (
            str(self.keep),
            str(self.max_size),
            str(self.offset),
            str(self._idx),
            str(self.left_pad),
            str(self.right_pad),
            _encode_int_tuple(self.rope_deltas),
            str(int(self.has_mrope)),
            _encode_int_tuple(self.last_t_positions),
        )

    @meta_state.setter
    def meta_state(self, v):
        raw = tuple(v)
        self.rope_deltas = ()
        self.has_mrope = False
        self.last_t_positions = ()
        if len(raw) == 4:
            self.keep, self.max_size, self.offset, self._idx = map(int, raw)
            self.left_pad = 0
            self.right_pad = 0
        elif len(raw) == 5:
            self.keep, self.max_size, self.offset, self._idx, self.left_pad = map(
                int, raw
            )
            self.right_pad = 0
        elif len(raw) == 6:
            (
                self.keep,
                self.max_size,
                self.offset,
                self._idx,
                self.left_pad,
                self.right_pad,
            ) = map(int, raw)
        else:
            (
                self.keep,
                self.max_size,
                self.offset,
                self._idx,
                self.left_pad,
                self.right_pad,
            ) = map(int, raw[:6])
            self.rope_deltas = _decode_int_tuple(str(raw[6]))
            self.has_mrope = bool(int(raw[7]))
            self.last_t_positions = _decode_int_tuple(str(raw[8]))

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

    def extract(self, idx):
        extracted = [c.extract(idx) for c in self.caches]
        obj = type(self).__new__(type(self))
        obj.caches = tuple(extracted)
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
