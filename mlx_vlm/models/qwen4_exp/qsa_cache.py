"""Auxiliary raw index keys shared by Qwen4 sparse attention caches."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Optional

import mlx.core as mx

from ..cache import _kv_memory_profile


def _append_indexer_positions(
    cached: Optional[mx.array], position_ids: mx.array
) -> mx.array:
    if cached is None:
        return position_ids
    if cached.ndim == 3 and position_ids.ndim == 2:
        position_ids = mx.broadcast_to(
            position_ids[None],
            (cached.shape[0], *position_ids.shape),
        )
    elif cached.ndim == 2 and position_ids.ndim == 3:
        cached = mx.broadcast_to(cached[None], (position_ids.shape[0], *cached.shape))
    elif cached.ndim != position_ids.ndim:
        raise ValueError(
            "QSA position IDs must be 2-D text positions or 3-D MRoPE positions, "
            f"got cached={cached.shape} and current={position_ids.shape}."
        )
    return mx.concatenate([cached, position_ids], axis=-1)


def _qsa_memory_profile(c, token_count):
    profile = _kv_memory_profile(getattr(c, "kv_cache", c), token_count)
    length = c._index_length
    key_bytes = index_bytes = 0
    if length:
        key_bytes = c._index_keys.nbytes / c._index_keys.shape[1]
        position_bytes = c.index_position_ids.nbytes / length
        # Until the compression ratio is known, allow one summary per key.
        block_bytes = key_bytes / (c.index_block_ratio or 1)
        index_bytes = key_bytes + position_bytes + block_bytes
    return replace(
        profile,
        source_bytes=c.nbytes,
        fixed_bytes=math.ceil(
            (profile.step - 1) * profile.bytes_per_token + (c.step - 1) * key_bytes
        ),
        bytes_per_token=profile.bytes_per_token + index_bytes,
        step=1,
    )


class _QSAIndexCache:
    """Keep spare decode capacity private to the raw index keys."""

    memory_profile = _qsa_memory_profile

    @property
    def index_keys(self):
        if self._index_keys is None or self._index_length == self._index_keys.shape[1]:
            return self._index_keys
        return self._index_keys[:, : self._index_length]

    @index_keys.setter
    def index_keys(self, keys):
        self._index_keys = keys
        self._index_length = 0 if keys is None else keys.shape[1]

    def _trim_indexer(self, length):
        if length >= self._index_length:
            return
        if length == 0 or self._index_keys.shape[1] - length >= self.step:
            self.index_keys = self._index_keys[:, :length]
        else:
            # A full buffer may share its array handle with a saved state.
            self._index_keys = mx.array(self._index_keys)
            self._index_length = length
        self.index_position_ids = self.index_position_ids[..., :length]

    def update_indexer(self, keys: mx.array, position_ids: mx.array):
        start = self._index_length
        end = start + keys.shape[1]
        if self._index_keys is None:
            self._index_keys = keys
        elif (
            not 0 < keys.shape[1] < self.step
            or keys.dtype != self._index_keys.dtype
            or keys.shape[0] != self._index_keys.shape[0]
            or keys.shape[2] != self._index_keys.shape[2]
        ):
            # Keep bulk prefill and dtype promotion on the original path.
            self._index_keys = mx.concatenate([self.index_keys, keys], axis=1)
        elif end > self._index_keys.shape[1]:
            # Append and reserve the next decode slots in a single copy.
            # Landing exactly on a boundary should leave room for the next token.
            extra = (-end) % self.step or self.step - 1
            spare = mx.zeros((keys.shape[0], extra, keys.shape[2]), keys.dtype)
            self._index_keys = mx.concatenate([self.index_keys, keys, spare], axis=1)
        else:
            self._index_keys[:, start:end] = keys
        self._index_length = end
        self.index_position_ids = _append_indexer_positions(
            self.index_position_ids, position_ids
        )
        return self.index_keys, self.index_position_ids
