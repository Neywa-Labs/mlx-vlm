from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .cache import CompressedIndexerCache
from .config import TextConfig


def compute_mrope_cos_sin(
    position_ids: mx.array,
    inv_freq: mx.array,
    mrope_section: list[int],
) -> Tuple[mx.array, mx.array]:
    """Compute interleaved 3D M-RoPE half-dim cos/sin tables in float32.

    Args:
        position_ids: `[3, B, L]` integer position IDs (T, H, W).
        inv_freq: `[rope_dim // 2]` float32 inverse frequencies.
        mrope_section: 3-entry `[t, h, w]` section sizes summing to `rope_dim // 2`.

    Returns:
        `(cos_half, sin_half)` each of shape `[B, L, rope_dim // 2]` in float32.
    """
    freqs = position_ids[..., None].astype(mx.float32) * inv_freq
    cos = mx.cos(freqs)
    sin = mx.sin(freqs)

    dim_half = inv_freq.shape[0]
    idx = mx.arange(dim_half)
    h_mask = ((idx % 3) == 1) & (idx < mrope_section[1] * 3)
    w_mask = ((idx % 3) == 2) & (idx < mrope_section[2] * 3)

    cos_out = mx.where(h_mask, cos[1], cos[0])
    cos_out = mx.where(w_mask, cos[2], cos_out)
    sin_out = mx.where(h_mask, sin[1], sin[0])
    sin_out = mx.where(w_mask, sin[2], sin_out)
    return cos_out, sin_out


def apply_interleaved_mrope(
    x: mx.array,
    cos_half: mx.array,
    sin_half: mx.array,
    unsqueeze_dim: int = 1,
) -> mx.array:
    """Apply interleaved (even-odd) RoPE in float32 and cast back to input dtype."""
    orig_dtype = x.dtype
    x_f32 = x.astype(mx.float32)
    x_even = x_f32[..., 0::2]
    x_odd = x_f32[..., 1::2]

    cos = mx.expand_dims(cos_half.astype(mx.float32), axis=unsqueeze_dim)
    sin = mx.expand_dims(sin_half.astype(mx.float32), axis=unsqueeze_dim)

    out_even = x_even * cos - x_odd * sin
    out_odd = x_odd * cos + x_even * sin
    return mx.stack([out_even, out_odd], axis=-1).reshape(x.shape).astype(orig_dtype)


def _linear_fp32(x_f32: mx.array, proj: nn.Module) -> mx.array:
    if isinstance(proj, nn.QuantizedLinear):
        return proj(x_f32.astype(proj.scales.dtype)).astype(mx.float32)
    out = x_f32 @ proj.weight.astype(mx.float32).T
    if getattr(proj, "bias", None) is not None:
        out = out + proj.bias.astype(mx.float32)
    return out


class HYV4FlashKeyCompressor(nn.Module):
    """Strictly fp32 `compress_ratio`-token gated softmax key pooler + `intra_group_ape` -> `key_norm`."""

    def __init__(self, config: TextConfig):
        super().__init__()
        self.compress_ratio = config.compress_ratio
        self.head_dim = config.indexer_head_dim
        self.key_value_projection = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.key_gate_projection = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.intra_group_ape = mx.zeros(
            (self.compress_ratio, self.head_dim), dtype=mx.float32
        )
        self.key_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    @staticmethod
    def pool(
        grouped: mx.array,
        value_proj: nn.Module,
        gate_proj: nn.Module,
        intra_group_ape: mx.array,
        key_norm: nn.Module,
    ) -> mx.array:
        grouped_f32 = grouped.astype(mx.float32)
        values = _linear_fp32(grouped_f32, value_proj)
        gates = _linear_fp32(grouped_f32, gate_proj) + intra_group_ape.astype(
            mx.float32
        )
        weights = mx.softmax(gates, axis=2)
        pooled = (values * weights).sum(axis=2)
        return key_norm(pooled)

    def __call__(self, grouped: mx.array) -> mx.array:
        return self.pool(
            grouped,
            self.key_value_projection,
            self.key_gate_projection,
            self.intra_group_ape,
            self.key_norm,
        )


class HYV4FlashCompressedIndexer(nn.Module):
    """HY4.1-Flash compressed lightning indexer with incremental 4-token group pooling."""

    def __init__(self, config: TextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.q_lora_rank = config.q_lora_rank
        self.n_heads = config.indexer_num_heads
        self.head_dim = config.indexer_head_dim
        self.qk_rope_head_dim = config.layer_qk_rope_head_dim(layer_idx)
        self.nope_dim = self.head_dim - self.qk_rope_head_dim
        self.index_topk = config.indexer_topk
        self.compress_ratio = config.compress_ratio
        self.softmax_scale = self.head_dim**-0.5

        # Attribute names match `tencent/Hy4.1-flash` safetensors keys directly.
        self.query_projection = nn.Linear(
            self.q_lora_rank, self.n_heads * self.head_dim, bias=False
        )
        self.head_weight_projection = nn.Linear(
            self.hidden_size, self.n_heads, bias=False
        )
        self.token_key_projection = nn.Linear(
            self.hidden_size, self.head_dim, bias=False
        )
        self.token_key_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.key_value_projection = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.key_gate_projection = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.intra_group_ape = mx.zeros(
            (self.compress_ratio, self.head_dim), dtype=mx.float32
        )
        self.key_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def _rotate_trailing(
        self,
        x: mx.array,
        cos_half: mx.array,
        sin_half: mx.array,
        unsqueeze_dim: int,
    ) -> mx.array:
        x_pass, x_rot = mx.split(x, [self.nope_dim], axis=-1)
        x_rot = apply_interleaved_mrope(
            x_rot, cos_half, sin_half, unsqueeze_dim=unsqueeze_dim
        )
        return mx.concatenate([x_pass, x_rot], axis=-1)

    def _pool_groups(
        self,
        grouped_keys: mx.array,
        group_start_cos: mx.array,
        group_start_sin: mx.array,
        out_dtype: mx.Dtype,
    ) -> mx.array:
        pooled = HYV4FlashKeyCompressor.pool(
            grouped_keys,
            self.key_value_projection,
            self.key_gate_projection,
            self.intra_group_ape,
            self.key_norm,
        ).astype(out_dtype)
        return self._rotate_trailing(
            pooled[:, :, None, :],
            group_start_cos,
            group_start_sin,
            unsqueeze_dim=2,
        ).squeeze(2)

    def _update_compressed_keys(
        self,
        token_keys: mx.array,
        cos_half: mx.array,
        sin_half: mx.array,
        cache: Optional[CompressedIndexerCache],
    ) -> Tuple[Optional[mx.array], int]:
        batch_size, seq_len, _ = token_keys.shape
        g = self.compress_ratio

        if cache is not None:
            prev_offset = cache.offset
            if cache.tail_keys is not None:
                combined_keys = mx.concatenate([cache.tail_keys, token_keys], axis=1)
                combined_cos = mx.concatenate([cache.tail_cos, cos_half], axis=1)
                combined_sin = mx.concatenate([cache.tail_sin, sin_half], axis=1)
            else:
                combined_keys = token_keys
                combined_cos = cos_half
                combined_sin = sin_half
        else:
            prev_offset = 0
            combined_keys = token_keys
            combined_cos = cos_half
            combined_sin = sin_half

        total_buf = combined_keys.shape[1]
        n_new_groups = total_buf // g
        new_rem = total_buf % g

        new_compressed = None
        if n_new_groups > 0:
            complete_len = n_new_groups * g
            grouped_keys = combined_keys[:, :complete_len, :].reshape(
                batch_size, n_new_groups, g, self.head_dim
            )
            group_start_cos = combined_cos[:, 0:complete_len:g, :]
            group_start_sin = combined_sin[:, 0:complete_len:g, :]
            new_compressed = self._pool_groups(
                grouped_keys, group_start_cos, group_start_sin, token_keys.dtype
            )

        if cache is not None:
            if new_compressed is not None:
                if cache.compressed_keys is None:
                    cache.compressed_keys = new_compressed
                else:
                    cache.compressed_keys = mx.concatenate(
                        [cache.compressed_keys, new_compressed], axis=1
                    )
            if new_rem > 0:
                cache.tail_keys = combined_keys[:, -new_rem:, :]
                cache.tail_cos = combined_cos[:, -new_rem:, :]
                cache.tail_sin = combined_sin[:, -new_rem:, :]
            else:
                cache.tail_keys = None
                cache.tail_cos = None
                cache.tail_sin = None
            cache.offset = prev_offset + seq_len
            all_compressed = cache.compressed_keys
        else:
            all_compressed = new_compressed

        return all_compressed, prev_offset

    @staticmethod
    def _contiguous_span(valid_row: np.ndarray) -> Tuple[int, int]:
        nz = np.flatnonzero(valid_row)
        if nz.size == 0:
            return 0, 0
        return int(nz[0]), int(nz[-1]) + 1

    def _run_unpadded(
        self,
        hidden_states: mx.array,
        q_resid: mx.array,
        cos_half: mx.array,
        sin_half: mx.array,
        cache: Optional[CompressedIndexerCache] = None,
    ) -> Optional[Tuple[str, mx.array]]:
        batch_size, seq_len, _ = hidden_states.shape
        token_keys = self.token_key_norm(self.token_key_projection(hidden_states))
        k_groups, prev_offset = self._update_compressed_keys(
            token_keys, cos_half, sin_half, cache
        )

        total_kv_len = prev_offset + seq_len
        if total_kv_len <= self.index_topk or k_groups is None:
            return None

        g = self.compress_ratio
        q = self.query_projection(q_resid).reshape(
            batch_size, seq_len, self.n_heads, self.head_dim
        )
        q = self._rotate_trailing(q, cos_half, sin_half, unsqueeze_dim=2)

        # Score each compressed group: Σ_h (w[b,q,h] * ReLU(q[b,q,h] · k[b,g]))
        scores = mx.maximum(
            mx.einsum(
                "bqhd,bgd->bqhg",
                q.astype(mx.float32),
                k_groups.astype(mx.float32),
            ),
            0.0,
        )
        weights = (
            self.head_weight_projection(hidden_states).astype(mx.float32)
            * (self.n_heads**-0.5)
            * self.softmax_scale
        )
        group_scores = (scores * weights[..., None]).sum(axis=2)  # [B, L, G]

        num_groups = k_groups.shape[1]
        q_pos = mx.arange(prev_offset, total_kv_len, dtype=mx.int32)[None, :, None]
        own_group = q_pos // g
        g_idx = mx.arange(num_groups, dtype=mx.int32)[None, None, :]
        valid_group = g_idx < own_group
        neg_inf = mx.array(-float("inf"), dtype=mx.float32)
        masked_scores = mx.where(valid_group, group_scores, neg_inf)

        prior_group_budget = (self.index_topk - g) // g
        offsets = mx.arange(g, dtype=mx.int32)

        if seq_len == 1:
            own_group_val = prev_offset // g
            own_start = own_group_val * g
            own_tokens = mx.broadcast_to(
                mx.arange(own_start, prev_offset + 1, dtype=mx.int32)[None, None, :],
                (batch_size, 1, prev_offset - own_start + 1),
            )
            if prior_group_budget <= 0 or own_group_val == 0:
                return ("indices", own_tokens)

            k_sel = min(prior_group_budget, own_group_val)
            valid_scores = masked_scores[:, 0, :own_group_val]  # [B, own_group_val]
            if k_sel < own_group_val:
                top_groups = mx.argpartition(-valid_scores, kth=k_sel - 1, axis=-1)[
                    :, :k_sel
                ]
            else:
                top_groups = mx.broadcast_to(
                    mx.arange(own_group_val, dtype=mx.int32)[None, :],
                    (batch_size, own_group_val),
                )
            prior_tokens = (
                top_groups[:, :, None].astype(mx.int32) * g + offsets[None, None, :]
            ).reshape(batch_size, 1, k_sel * g)
            selected = mx.concatenate([prior_tokens, own_tokens], axis=-1)
            return ("indices", selected)

        # Multi-token prefill / chunked prefill: build causal group-aligned boolean mask.
        kv_pos = mx.arange(total_kv_len, dtype=mx.int32)[None, None, :]
        own_mask = (kv_pos >= own_group * g) & (kv_pos <= q_pos)

        if prior_group_budget > 0 and num_groups > 0:
            k_sel = min(prior_group_budget, num_groups)
            if k_sel < num_groups:
                top_groups = mx.argpartition(-masked_scores, kth=k_sel - 1, axis=-1)[
                    ..., :k_sel
                ]
            else:
                top_groups = mx.broadcast_to(
                    mx.arange(num_groups, dtype=mx.int32)[None, None, :],
                    (batch_size, seq_len, num_groups),
                )
            top_groups = mx.stop_gradient(top_groups)
            top_scores = mx.take_along_axis(masked_scores, top_groups, axis=-1)
            valid_sel = top_scores > neg_inf
            prior_tokens = (
                top_groups[..., None].astype(mx.int32) * g
                + offsets[None, None, None, :]
            )
            valid_tok = mx.broadcast_to(valid_sel[..., None], prior_tokens.shape)
            safe_tokens = mx.where(
                valid_tok,
                prior_tokens,
                mx.array(total_kv_len, dtype=mx.int32),
            ).reshape(batch_size, seq_len, k_sel * g)

            sparse_mask = mx.zeros(
                (batch_size, seq_len, total_kv_len + 1), dtype=mx.bool_
            )
            sparse_mask = mx.put_along_axis(
                sparse_mask, safe_tokens, mx.array(True), axis=-1
            )
            sparse_mask = sparse_mask[..., :total_kv_len] | own_mask
        else:
            sparse_mask = mx.broadcast_to(own_mask, (batch_size, seq_len, total_kv_len))

        sparse_mask = sparse_mask & (kv_pos <= q_pos)
        return ("mask", sparse_mask[:, None, :, :])

    def __call__(
        self,
        hidden_states: mx.array,
        q_resid: mx.array,
        cos_half: mx.array,
        sin_half: mx.array,
        cache: Optional[CompressedIndexerCache] = None,
        attention_mask: Optional[mx.array] = None,
    ) -> Optional[Tuple[str, mx.array]]:
        """Update compressed key cache and return sparse selection when `total_kv_len > index_topk`.

        Returns:
            - `None` when every query's causal history fits inside `index_topk`.
            - `("indices", idx)` of shape `[B, 1, K_sel]` for single-token decode (`L == 1`).
            - `("mask", sparse_mask)` of shape `[B, 1, L, total_kv_len]` (bool) for `L > 1`.
        """
        batch_size, seq_len, _ = hidden_states.shape
        if attention_mask is None and (
            cache is None or (cache.left_pad == 0 and cache.right_pad == 0)
        ):
            return self._run_unpadded(hidden_states, q_resid, cos_half, sin_half, cache)

        if cache is None:
            mask_np = np.asarray(attention_mask.astype(mx.bool_))
            if bool(mask_np.all()):
                return self._run_unpadded(
                    hidden_states, q_resid, cos_half, sin_half, None
                )
            row_masks = []
            for b in range(batch_size):
                v_start, v_end = self._contiguous_span(mask_np[b])
                v_len = v_end - v_start
                if v_len == 0:
                    row_masks.append(mx.zeros((1, 1, seq_len, seq_len), dtype=mx.bool_))
                    continue
                sub = self._run_unpadded(
                    hidden_states[b : b + 1, v_start:v_end],
                    q_resid[b : b + 1, v_start:v_end],
                    cos_half[b : b + 1, v_start:v_end],
                    sin_half[b : b + 1, v_start:v_end],
                    None,
                )
                if sub is None:
                    sub_mask = mx.tril(mx.ones((1, 1, v_len, v_len), dtype=mx.bool_))
                else:
                    _, sub_mask = sub
                row_mask = mx.pad(
                    sub_mask,
                    [
                        (0, 0),
                        (0, 0),
                        (v_start, seq_len - v_end),
                        (v_start, seq_len - v_end),
                    ],
                    constant_values=False,
                )
                row_masks.append(row_mask)
            return ("mask", mx.concatenate(row_masks, axis=0))

        if attention_mask is not None:
            raw_total_kv_len = int(attention_mask.shape[1])
            cur_mask_np = np.asarray(attention_mask[:, -seq_len:].astype(mx.bool_))
        else:
            raw_total_kv_len = cache.left_pad + cache.offset + cache.right_pad + seq_len
            cur_mask_np = np.ones((batch_size, seq_len), dtype=bool)

        if batch_size > 1 and not bool(np.all(cur_mask_np == cur_mask_np[0:1])):
            raise ValueError(
                "Heterogeneous per-row padding is not supported with stateful CompressedIndexerCache."
            )

        v_start, v_end = self._contiguous_span(cur_mask_np[0])
        v_len = v_end - v_start
        if cache.offset == 0:
            if v_len == 0:
                cache.left_pad += seq_len
                return None
            cache.left_pad += v_start
            left_pad = cache.left_pad
            cache.right_pad = seq_len - v_end
        else:
            if v_len == 0:
                cache.right_pad += seq_len
                return None
            if cache.right_pad > 0 or v_start > 0:
                raise ValueError(
                    "Padding tokens cannot appear after cached valid tokens."
                )
            left_pad = cache.left_pad
            cache.right_pad = seq_len - v_end

        sub = self._run_unpadded(
            hidden_states[:, v_start:v_end],
            q_resid[:, v_start:v_end],
            cos_half[:, v_start:v_end],
            sin_half[:, v_start:v_end],
            cache,
        )
        if sub is None:
            return None
        kind, payload = sub
        if kind == "indices" and seq_len == 1:
            return ("indices", payload + left_pad)

        if kind == "indices":
            sub_mask = mx.zeros((batch_size, 1, 1, cache.offset), dtype=mx.bool_)
            sub_mask = mx.put_along_axis(
                sub_mask, payload[:, :, None, :], mx.array(True), axis=-1
            )
        else:
            sub_mask = payload

        right_key_pad = raw_total_kv_len - (left_pad + cache.offset)
        full_mask = mx.pad(
            sub_mask,
            [
                (0, 0),
                (0, 0),
                (v_start, seq_len - v_end),
                (left_pad, max(0, right_key_pad)),
            ],
            constant_values=False,
        )
        return ("mask", full_mask)


__all__ = [
    "HYV4FlashCompressedIndexer",
    "HYV4FlashKeyCompressor",
    "apply_interleaved_mrope",
    "compute_mrope_cos_sin",
]
