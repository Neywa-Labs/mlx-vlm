import fcntl
import json
import os
import struct
import threading
from pathlib import Path
from typing import List, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..deepseek_v41.engram import (
    NgramHashState,
    OffloadedEngramEmbedding,
    QuantizedEngramEmbedding,
)
from .config import TextConfig

_FP8_E4M3_MAX = 448.0
_TORCH_RMS_EPS = float(np.finfo(np.float32).eps)

_MX_TO_NP_DTYPE = {
    mx.uint32: np.uint32,
    mx.uint8: np.uint8,
    mx.bfloat16: np.uint16,
    mx.float16: np.float16,
    mx.float32: np.float32,
}


def _fp8_round_trip(x: mx.array) -> mx.array:
    """Per-vector dynamic FP8 (E4M3) round-trip matching HY4.1-Flash QAT."""
    dtype = x.dtype
    scale = mx.maximum(mx.max(mx.abs(x), axis=-1, keepdims=True), 1e-12) / _FP8_E4M3_MAX
    scaled = mx.clip(x / scale, -_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    quantized = mx.from_fp8(mx.to_fp8(scaled), dtype) * scale
    return quantized.astype(dtype)


def _pread_exact(fd: int, size: int, offset: int) -> bytes:
    buf = os.pread(fd, size, offset)
    if len(buf) == size:
        return buf
    chunks = [buf]
    read_so_far = len(buf)
    while read_so_far < size:
        chunk = os.pread(fd, size - read_so_far, offset + read_so_far)
        if not chunk:
            raise EOFError(
                f"Short pread at offset {offset + read_so_far}: expected {size}, got {read_so_far}"
            )
        chunks.append(chunk)
        read_so_far += len(chunk)
    return b"".join(chunks)


def _resolve_checkpoint_key(prefix: str, name: str, available_keys) -> str:
    candidates = [
        f"{prefix}.{name}",
        f"{prefix.removeprefix('language_model.')}.{name}",
    ]
    if name == "scales":
        candidates.append(f"{prefix}.scale")
        candidates.append(f"{prefix.removeprefix('language_model.')}.scale")
    for candidate in candidates:
        if candidate in available_keys:
            return candidate
    raise KeyError(
        f"Could not find Engram tensor {name!r} for prefix {prefix!r} in checkpoint"
    )


class HYV4FlashOffloadedEngramEmbedding(OffloadedEngramEmbedding):
    """Safetensors-backed SSD-offloaded Engram table with memmap and macOS F_NOCACHE pread backends."""

    _offloaded_parameters = True

    def __init__(
        self,
        path,
        prefix: str,
        source: nn.Module,
        *,
        use_pread_nocache: bool = False,
    ):
        nn.Module.__init__(self)
        object.__setattr__(self, "_source_embedding", source)
        object.__setattr__(self, "_io_cond", threading.Condition(threading.Lock()))
        object.__setattr__(self, "_active_reads", 0)
        object.__setattr__(self, "_closed", False)
        self._use_pread_nocache = bool(use_pread_nocache)
        self._pread_entries = {}
        self._fds = {}
        self._arrays = {}
        self._dtypes = {}

        try:
            path = Path(path)
            index_path = path / "model.safetensors.index.json"
            index = (
                json.loads(index_path.read_text())["weight_map"]
                if index_path.exists()
                else None
            )
            self._quantization = (
                dict(group_size=source.group_size, bits=source.bits, mode=source.mode)
                if isinstance(source, QuantizedEngramEmbedding)
                else None
            )
            if self._quantization is not None:
                for attr, val in self._quantization.items():
                    setattr(self, attr, val)

            headers = {}
            for name in ("weight", "scales", "biases"):
                value = getattr(source, name, None)
                if value is None:
                    continue
                if index is not None:
                    key = _resolve_checkpoint_key(prefix, name, index)
                    shard = path / index[key]
                else:
                    shard = path / "model.safetensors"
                    key = None

                if shard not in headers:
                    with shard.open("rb") as handle:
                        length = struct.unpack("<Q", handle.read(8))[0]
                        headers[shard] = (8 + length, json.loads(handle.read(length)))
                header_offset, header = headers[shard]
                if key is None or key not in header:
                    key = _resolve_checkpoint_key(prefix, name, header)
                tensor = header[key]
                np_dtype = np.dtype(_MX_TO_NP_DTYPE[value.dtype])
                start, end = tensor["data_offsets"]
                shape = tuple(tensor["shape"])
                if name == "weight" and tensor["dtype"] in ("F8_E4M3", "I8", "U8"):
                    shape = (shape[0], shape[1] // 4)
                if shape != value.shape or end - start != value.nbytes:
                    raise ValueError(
                        f"Engram checkpoint tensor {key!r} mismatch: "
                        f"header shape={shape} bytes={end - start}, "
                        f"expected shape={value.shape} bytes={value.nbytes}"
                    )

                byte_offset = header_offset + start
                self._dtypes[name] = value.dtype
                if self._use_pread_nocache:
                    shard_str = str(shard)
                    fd = self._fds.get(shard_str)
                    if fd is None:
                        fd = os.open(shard_str, os.O_RDONLY)
                        try:
                            f_nocache = getattr(fcntl, "F_NOCACHE", None)
                            if f_nocache is None:
                                raise OSError(
                                    "fcntl.F_NOCACHE is unavailable on this platform"
                                )
                            fcntl.fcntl(fd, f_nocache, 1)
                        except BaseException:
                            os.close(fd)
                            raise
                        self._fds[shard_str] = fd
                    row_shape = value.shape[1:]
                    row_nbytes = int(np.prod(row_shape)) * np_dtype.itemsize
                    self._pread_entries[name] = (
                        fd,
                        byte_offset,
                        value.shape[0],
                        row_shape,
                        row_nbytes,
                        np_dtype,
                    )
                else:
                    self._arrays[name] = np.memmap(
                        shard,
                        mode="r",
                        dtype=np_dtype,
                        offset=byte_offset,
                        shape=value.shape,
                    )
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _validate_indices(idx_arr: np.ndarray, num_rows: int) -> None:
        if not np.issubdtype(idx_arr.dtype, np.integer):
            raise TypeError(f"Engram row indices must be integers, got {idx_arr.dtype}")
        if idx_arr.size == 0:
            return
        min_idx = int(idx_arr.min())
        max_idx = int(idx_arr.max())
        if min_idx < 0 or max_idx >= num_rows:
            raise IndexError(
                f"Engram row index out of bounds for table with {num_rows} rows: "
                f"min={min_idx}, max={max_idx}"
            )

    def _read_rows_pread(self, indices):
        with self._io_cond:
            if self._closed or not self._pread_entries:
                raise RuntimeError(
                    "HYV4FlashOffloadedEngramEmbedding is closed and cannot be read."
                )
            entries = dict(self._pread_entries)
            object.__setattr__(self, "_active_reads", self._active_reads + 1)

        try:
            out = {}
            for name, (
                fd,
                base_offset,
                num_rows,
                row_shape,
                row_nbytes,
                np_dtype,
            ) in entries.items():
                if isinstance(indices, slice):
                    start, stop, step = indices.indices(num_rows)
                    if step == 1:
                        count = max(0, stop - start)
                        raw = (
                            _pread_exact(
                                fd, count * row_nbytes, base_offset + start * row_nbytes
                            )
                            if count > 0
                            else b""
                        )
                        arr = np.frombuffer(raw, dtype=np_dtype).reshape(
                            count, *row_shape
                        )
                    else:
                        idx_arr = np.arange(start, stop, step, dtype=np.int64)
                        arr = self._pread_indexed(
                            fd,
                            base_offset,
                            num_rows,
                            row_shape,
                            row_nbytes,
                            np_dtype,
                            idx_arr,
                        )
                else:
                    idx_arr = np.asarray(indices)
                    self._validate_indices(idx_arr, num_rows)
                    arr = self._pread_indexed(
                        fd,
                        base_offset,
                        num_rows,
                        row_shape,
                        row_nbytes,
                        np_dtype,
                        idx_arr.astype(np.int64, copy=False),
                    )
                out[name] = mx.array(arr).view(self._dtypes[name], stream=mx.cpu)
            return out
        finally:
            with self._io_cond:
                remaining = self._active_reads - 1
                object.__setattr__(self, "_active_reads", remaining)
                if remaining == 0:
                    self._io_cond.notify_all()

    @classmethod
    def _pread_indexed(
        cls, fd, base_offset, num_rows, row_shape, row_nbytes, np_dtype, idx_arr
    ):
        cls._validate_indices(idx_arr, num_rows)
        orig_shape = idx_arr.shape
        flat = idx_arr.reshape(-1)
        if flat.size == 0:
            return np.empty((*orig_shape, *row_shape), dtype=np_dtype)
        unique_rows, inverse = np.unique(flat, return_inverse=True)
        raw = bytearray(len(unique_rows) * row_nbytes)
        mv = memoryview(raw)
        for pos, row_idx in enumerate(unique_rows.tolist()):
            chunk = _pread_exact(fd, row_nbytes, base_offset + row_idx * row_nbytes)
            mv[pos * row_nbytes : (pos + 1) * row_nbytes] = chunk
        unique_arr = np.frombuffer(raw, dtype=np_dtype).reshape(
            len(unique_rows), *row_shape
        )
        return unique_arr[inverse].reshape(*orig_shape, *row_shape)

    def _read_rows(self, indices):
        if self._use_pread_nocache:
            return self._read_rows_pread(indices)
        with self._io_cond:
            if self._closed or not self._arrays:
                raise RuntimeError(
                    "HYV4FlashOffloadedEngramEmbedding is closed and cannot be read."
                )
            arrays = dict(self._arrays)
            object.__setattr__(self, "_active_reads", self._active_reads + 1)
        try:
            out = {}
            for name, rows in arrays.items():
                if not isinstance(indices, slice):
                    idx_arr = np.asarray(indices)
                    self._validate_indices(idx_arr, rows.shape[0])
                    selected = rows[idx_arr]
                else:
                    selected = rows[indices]
                out[name] = mx.array(selected).view(self._dtypes[name], stream=mx.cpu)
            return out
        finally:
            with self._io_cond:
                remaining = self._active_reads - 1
                object.__setattr__(self, "_active_reads", remaining)
                if remaining == 0:
                    self._io_cond.notify_all()

    def close(self):
        cond = getattr(self, "_io_cond", None)
        if cond is None:
            return
        with cond:
            object.__setattr__(self, "_closed", True)
            while getattr(self, "_active_reads", 0) > 0:
                cond.wait()
            pread_entries = getattr(self, "_pread_entries", None)
            if pread_entries is not None:
                pread_entries.clear()
            arrays = getattr(self, "_arrays", None)
            if arrays is not None:
                arrays.clear()
            fds = getattr(self, "_fds", None)
            if fds:
                to_close = list(fds.values())
                fds.clear()
            else:
                to_close = []
        for fd in to_close:
            try:
                os.close(fd)
            except OSError:
                pass

    def __del__(self):
        self.close()


class HYV4FlashEngramEmbedding(nn.Module):
    """Single contiguous multi-head hash embedding table addressed by per-head offsets."""

    def __init__(self, head_vocab_sizes: List[int], embedding_dim: int):
        super().__init__()
        self.head_vocab_sizes = list(head_vocab_sizes)
        self._offsets = mx.array(
            np.cumsum([0, *self.head_vocab_sizes[:-1]]), dtype=mx.int64
        )
        self.embedding = nn.Embedding(sum(self.head_vocab_sizes), embedding_dim)

    def __call__(self, hash_ids: mx.array) -> mx.array:
        indices = mx.maximum(hash_ids, 0) + self._offsets
        embeddings = self.embedding(indices)
        return mx.where(
            hash_ids[..., None] < 0,
            mx.array(0.0, dtype=embeddings.dtype),
            embeddings,
        )


class HYV4FlashEngramBranchScales(nn.Module):
    """Per-hyper-connection branch scales matching `unified_per_hc_scales.{0..hc_mult-1}`."""

    def __init__(self, hc_mult: int, hidden_size: int):
        super().__init__()
        self.hc_mult = hc_mult
        for i in range(hc_mult):
            self[str(i)] = mx.zeros((hidden_size,))

    def __call__(self, hidden_states: mx.array) -> mx.array:
        return mx.stack(
            [self[str(i)] * hidden_states for i in range(self.hc_mult)], axis=2
        )


class HYV4FlashEngramLayer(nn.Module):
    """HY4.1-Flash Engram / PLE memory block added to hidden streams before attention."""

    def __init__(self, config: TextConfig, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        self.hidden_size = config.hidden_size
        self.hc_mult = config.hc_mult
        self.ngram_size = config.engram_max_ngram_size
        self.heads_per_ngram = config.engram_n_head_per_ngram
        self.pad_id = config.engram_pad_id
        self.seed = config.engram_seed

        head_vocab_sizes = [
            size
            for order in config.engram_layer_head_vocab_sizes[str(layer_id)]
            for size in order
        ]
        self.config_head_vocab_sizes = head_vocab_sizes
        self.num_hash_heads = len(head_vocab_sizes)
        head_dim = config.engram_n_embed_per_ngram // self.heads_per_ngram
        engram_size = (self.ngram_size - 1) * config.engram_n_embed_per_ngram

        object.__setattr__(
            self,
            "_head_vocab_sizes",
            mx.array(head_vocab_sizes, dtype=mx.int64),
        )
        # Shipped frozen normalized-vocabulary lookup table (I32[120818]).
        self.lookup_table = mx.arange(config.engram_lookup_table_size, dtype=mx.int32)
        object.__setattr__(self, "_cached_lookup_table", None)
        object.__setattr__(self, "_hash_multipliers", None)

        self.multi_head_embedding = HYV4FlashEngramEmbedding(head_vocab_sizes, head_dim)
        self.lookup_per_head_norms = [
            nn.RMSNorm(head_dim, eps=_TORCH_RMS_EPS) for _ in range(self.num_hash_heads)
        ]
        self.value_proj = nn.Linear(engram_size, self.hidden_size, bias=True)
        self.key_projs = [
            nn.Linear(engram_size, self.hidden_size, bias=True)
            for _ in range(self.hc_mult)
        ]
        self.norm_key = [
            nn.RMSNorm(self.hidden_size, eps=_TORCH_RMS_EPS)
            for _ in range(self.hc_mult)
        ]
        self.norm_query = [
            nn.RMSNorm(self.hidden_size, eps=_TORCH_RMS_EPS)
            for _ in range(self.hc_mult)
        ]
        self.unified_pre_gamma = mx.ones((self.hidden_size,))
        self.unified_per_hc_scales = [
            mx.zeros((self.hidden_size,)) for _ in range(self.hc_mult)
        ]

    def draw_hash_multipliers(self, compressed_vocab_size: int) -> mx.array:
        half_bound = max(1, np.iinfo(np.int64).max // compressed_vocab_size // 2)
        generator = np.random.default_rng(self.seed + 10007 * self.layer_id)
        drawn = generator.integers(0, half_bound, size=self.ngram_size, dtype=np.int64)
        return mx.array(drawn * 2 + 1, dtype=mx.int64)

    def _get_hash_multipliers(self) -> mx.array:
        if (
            self._hash_multipliers is None
            or self._cached_lookup_table is not self.lookup_table
        ):
            compressed_vocab_size = int(mx.max(self.lookup_table).item()) + 1
            multipliers = self.draw_hash_multipliers(compressed_vocab_size)
            object.__setattr__(self, "_hash_multipliers", multipliers)
            object.__setattr__(self, "_cached_lookup_table", self.lookup_table)
        return self._hash_multipliers

    def hash_ngrams(self, ple_input_ids: mx.array) -> mx.array:
        """Mix `[B, L, ngram_size]` shifted token IDs into `[B, L, num_hash_heads]` hash IDs."""
        table_size = self.lookup_table.shape[0]
        clamped = mx.clip(ple_input_ids, 0, table_size - 1)
        compressed = self.lookup_table[clamped]
        pad_mapped = self.lookup_table[self.pad_id]
        in_range = (ple_input_ids >= 0) & (ple_input_ids < table_size)
        compressed = mx.where(in_range, compressed, pad_mapped)

        multipliers = self._get_hash_multipliers()
        mixed = compressed.astype(mx.int64) * multipliers
        hash_ids = []
        for order in range(2, self.ngram_size + 1):
            mix = mixed[..., 0]
            for offset in range(1, order):
                mix = mx.bitwise_xor(mix, mixed[..., offset])
            order_start = (order - 2) * self.heads_per_ngram
            moduli = self._head_vocab_sizes[
                order_start : order_start + self.heads_per_ngram
            ]
            hash_ids.append(mix[..., None] % moduli)
        return mx.concatenate(hash_ids, axis=-1)

    def __call__(
        self,
        hidden_states: mx.array,
        ple_input_ids: mx.array,
        ple_mask: Optional[mx.array] = None,
    ) -> mx.array:
        dtype = hidden_states.dtype
        hash_ids = self.hash_ngrams(ple_input_ids)
        embeddings = _fp8_round_trip(self.multi_head_embedding(hash_ids).astype(dtype))
        embeddings = mx.stack(
            [
                norm(embeddings[:, :, head])
                for head, norm in enumerate(self.lookup_per_head_norms)
            ],
            axis=2,
        )
        embeddings = embeddings.reshape(*embeddings.shape[:-2], -1)

        gates = []
        scale = self.hidden_size**-0.5
        for hc_index in range(self.hc_mult):
            key = self.norm_key[hc_index](self.key_projs[hc_index](embeddings))
            query = self.norm_query[hc_index](hidden_states[:, :, hc_index])
            gate = (key * query).sum(axis=-1) * scale
            gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
            gates.append(mx.sigmoid(gate))
        gates = mx.stack(gates, axis=2)[..., None]

        main_signal = self.unified_pre_gamma * mx.fast.rms_norm(
            self.value_proj(embeddings), None, _TORCH_RMS_EPS
        )
        branch = mx.stack(
            [scale * main_signal for scale in self.unified_per_hc_scales], axis=2
        )
        engram_output = gates * main_signal[:, :, None, :] + branch
        if ple_mask is not None:
            engram_output = mx.where(
                ple_mask[:, :, None, None],
                engram_output,
                mx.array(0.0, dtype=engram_output.dtype),
            )
        return engram_output.astype(dtype)


__all__ = [
    "HYV4FlashEngramBranchScales",
    "HYV4FlashEngramEmbedding",
    "HYV4FlashEngramLayer",
    "HYV4FlashOffloadedEngramEmbedding",
    "NgramHashState",
    "OffloadedEngramEmbedding",
    "QuantizedEngramEmbedding",
    "_fp8_round_trip",
]
