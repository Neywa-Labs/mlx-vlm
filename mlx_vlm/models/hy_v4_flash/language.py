import itertools
from typing import Any, Dict, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..base import LanguageModelOutput, scaled_dot_product_attention
from ..cache import CacheList, create_causal_mask
from ..hy_v4.fused_switch_glu import FusedSwitchGLU
from ..hy_v4.moe import weighted_expert_sum
from ..mla import MultiLinear
from ..switch_layers import (
    EXPERT_WEIGHT_SUFFIXES,
    expand_expert_scales,
    stack_expert_projection,
)
from .cache import EngramHistoryCache, HyV4FlashRotatingKVCache, HyV4FlashSparseCache
from .config import TextConfig
from .engram import HYV4FlashEngramLayer
from .hyper_connection import IdentityHyperConnection, IdentityHyperHead, hc_expand
from .indexer import (
    HYV4FlashCompressedIndexer,
    apply_interleaved_mrope,
    compute_mrope_cos_sin,
)


class LimitedSwiGLU(nn.Module):
    """Asymmetric clamped SwiGLU matching HY4.1-Flash routed experts.

    Note `FusedSwitchGLU` calls `self.activation(up, gate)` with `up` first and
    `gate` second.
    """

    def __init__(self, limit: float = 10.0):
        super().__init__()
        self.limit = float(limit)

    def __call__(self, up: mx.array, gate: mx.array) -> mx.array:
        if self.limit > 0:
            gate = mx.minimum(gate, self.limit)
            up = mx.clip(up, -self.limit, self.limit)
        return nn.silu(gate) * up


class HyV4FlashMLP(nn.Module):
    """Plain SwiGLU MLP used for MoE shared experts and dense layer core."""

    def __init__(self, config: TextConfig, intermediate_size: Optional[int] = None):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = (
            config.intermediate_size if intermediate_size is None else intermediate_size
        )
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class HyV4FlashDenseMLP(HyV4FlashMLP):
    """Layer-0 dense SwiGLU MLP with sandwich `post_fc2_norm`."""

    def __init__(self, config: TextConfig):
        super().__init__(config, intermediate_size=config.intermediate_size)
        self.post_fc2_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def __call__(self, x: mx.array) -> mx.array:
        return self.post_fc2_norm(super().__call__(x))


class HyV4FlashTopkRouter(nn.Module):
    """Sigmoid top-k MoE router with fp32 `e_score_correction_bias`."""

    def __init__(self, config: TextConfig):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor
        self.weight = mx.zeros(
            (self.n_routed_experts, config.hidden_size), dtype=mx.float32
        )
        self.e_score_correction_bias = mx.zeros(
            (self.n_routed_experts,), dtype=mx.float32
        )

    def __call__(self, x: mx.array):
        router_logits = x.astype(mx.float32) @ self.weight.astype(mx.float32).T
        scores = mx.sigmoid(router_logits)
        scores_for_choice = scores + self.e_score_correction_bias.astype(mx.float32)

        if self.n_group > 1:
            experts_per_group = self.n_routed_experts // self.n_group
            grouped = scores_for_choice.reshape(
                *scores_for_choice.shape[:-1], self.n_group, experts_per_group
            )
            group_scores = mx.topk(grouped, 2, axis=-1).sum(axis=-1, keepdims=True)
            drop_groups = self.n_group - self.topk_group
            if drop_groups > 0:
                drop_idx = mx.argpartition(group_scores, kth=drop_groups - 1, axis=-2)[
                    ..., :drop_groups, :
                ]
                grouped = mx.put_along_axis(
                    grouped,
                    mx.stop_gradient(drop_idx),
                    mx.array(-float("inf"), dtype=mx.float32),
                    axis=-2,
                )
            scores_for_choice = grouped.reshape(scores_for_choice.shape)

        k = self.top_k
        if k < self.n_routed_experts:
            inds = mx.argpartition(-scores_for_choice, kth=k - 1, axis=-1)[..., :k]
        else:
            inds = mx.broadcast_to(
                mx.arange(self.n_routed_experts, dtype=mx.int32),
                (*scores_for_choice.shape[:-1], self.n_routed_experts),
            )
        inds = mx.stop_gradient(inds)
        topk_weights = mx.take_along_axis(scores, inds, axis=-1)
        if self.norm_topk_prob:
            denominator = topk_weights.sum(axis=-1, keepdims=True) + 1e-20
            topk_weights = topk_weights / denominator
        topk_weights = topk_weights * self.routed_scaling_factor
        return inds, topk_weights


class HyV4FlashMoE(nn.Module):
    """Latent MoE block: down-project -> routed FusedSwitchGLU -> up-project + shared expert -> norm."""

    def __init__(self, config: TextConfig):
        super().__init__()
        self.config = config
        self.gate = HyV4FlashTopkRouter(config)
        self.routed_expert_down_proj = nn.Linear(
            config.hidden_size, config.routed_expert_hidden_size, bias=False
        )
        self.switch_mlp = FusedSwitchGLU(
            config.routed_expert_hidden_size,
            config.moe_intermediate_size,
            config.n_routed_experts,
            activation=LimitedSwiGLU(config.swiglu_limit),
        )
        self.routed_expert_up_proj = nn.Linear(
            config.routed_expert_hidden_size, config.hidden_size, bias=False
        )
        self.shared_experts = (
            HyV4FlashMLP(
                config,
                intermediate_size=config.moe_intermediate_size
                * config.n_shared_experts,
            )
            if config.n_shared_experts
            else None
        )
        self.combine_output_norm = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def __call__(self, x: mx.array) -> mx.array:
        indices, scores = self.gate(x)
        routed_in = self.routed_expert_down_proj(x)
        routed_out = weighted_expert_sum(self.switch_mlp(routed_in, indices), scores)
        routed_out = self.routed_expert_up_proj(routed_out)
        if self.shared_experts is not None:
            routed_out = routed_out + self.shared_experts(x)
        return self.combine_output_norm(routed_out)


class HyV4FlashAttention(nn.Module):
    """Gated MLA supporting 32-head sparse (compressed indexer) and 64-head SWA layers."""

    def __init__(self, config: TextConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.is_sliding = config.is_sliding_layer(layer_idx)
        self.sliding_window = config.sliding_window

        self.hidden_size = config.hidden_size
        self.num_heads = config.layer_num_attention_heads(layer_idx)
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.layer_qk_nope_head_dim(layer_idx)
        self.qk_rope_head_dim = config.layer_qk_rope_head_dim(layer_idx)
        self.v_head_dim = config.layer_v_head_dim(layer_idx)
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.scale = self.qk_head_dim**-0.5

        self.q_a_proj = nn.Linear(
            self.hidden_size, self.q_lora_rank, bias=config.attention_bias
        )
        self.q_a_layernorm = nn.RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
        self.q_b_proj = nn.Linear(
            self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False
        )

        self.kv_a_proj_with_mqa = nn.Linear(
            self.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=config.attention_bias,
        )
        self.kv_a_layernorm = nn.RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)

        # Keep kv_lora_rank as the trailing (quantization) dimension for both
        # projections so quantized kv_b_proj splits along axis 0 without
        # dequantization, transpose, or re-quantization.
        self.embed_q = MultiLinear(
            self.kv_lora_rank, self.qk_nope_head_dim, self.num_heads
        )
        self.unembed_out = MultiLinear(
            self.kv_lora_rank, self.v_head_dim, self.num_heads
        )

        self.linear_gate = nn.Linear(
            self.hidden_size, self.num_heads * self.v_head_dim, bias=False
        )
        self.learnable_sink_param = mx.full(
            (self.num_heads,), config.learnable_sink_init, dtype=mx.float32
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.v_head_dim,
            self.hidden_size,
            bias=config.attention_bias,
        )
        self.post_proj_norm = nn.RMSNorm(self.hidden_size, eps=config.rms_norm_eps)

        self.compressed_indexer = (
            HYV4FlashCompressedIndexer(config, layer_idx)
            if (not self.is_sliding and config.use_compressed_indexer)
            else None
        )

    def __call__(
        self,
        x: mx.array,
        cos_half: mx.array,
        sin_half: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        kv_valid_mask: Optional[mx.array] = None,
    ) -> mx.array:
        batch_size, seq_len, _ = x.shape

        gate = self.linear_gate(x).reshape(
            batch_size, seq_len, self.num_heads, self.v_head_dim
        )
        gate = mx.sigmoid(gate).transpose(0, 2, 1, 3)

        qr = self.q_a_layernorm(self.q_a_proj(x))
        q = (
            self.q_b_proj(qr)
            .reshape(batch_size, seq_len, self.num_heads, self.qk_head_dim)
            .transpose(0, 2, 1, 3)
        )
        q_nope, q_pe = mx.split(q, [self.qk_nope_head_dim], axis=-1)

        compressed_kv = self.kv_a_proj_with_mqa(x)
        kv_pass, k_pe = mx.split(compressed_kv, [self.kv_lora_rank], axis=-1)
        kv_latent = mx.expand_dims(self.kv_a_layernorm(kv_pass), axis=1)
        k_pe = k_pe.reshape(batch_size, seq_len, 1, self.qk_rope_head_dim).transpose(
            0, 2, 1, 3
        )

        q_pe = apply_interleaved_mrope(q_pe, cos_half, sin_half, unsqueeze_dim=1)
        k_pe = apply_interleaved_mrope(k_pe, cos_half, sin_half, unsqueeze_dim=1)

        if self.is_sliding:
            kv_cache = cache[0] if isinstance(cache, CacheList) else cache
            if kv_cache is not None:
                if seq_len > 1:
                    mask = kv_cache.make_mask(
                        seq_len, window_size=self.sliding_window, return_array=True
                    )
                else:
                    mask = None
                kv_latent, k_pe = kv_cache.update_and_fetch(kv_latent, k_pe)
            elif seq_len > 1:
                mask = create_causal_mask(seq_len, 0, window_size=self.sliding_window)
            if kv_valid_mask is not None:
                kv_len = kv_latent.shape[2]
                if (
                    kv_cache is not None
                    and seq_len == 1
                    and kv_cache.offset >= kv_cache.max_size
                    and kv_cache.keep == 0
                ):
                    aligned = mx.roll(
                        kv_valid_mask[:, -kv_len:], shift=kv_cache._idx, axis=1
                    )
                else:
                    aligned = kv_valid_mask[:, -kv_len:]
                key_valid = aligned[:, None, None, :]
                mask = key_valid if mask is None else (mask & key_valid)
            kv_cache_for_sdpa = kv_cache
        else:
            kv_cache = cache[0] if cache is not None else None
            idx_cache = cache[1] if cache is not None else None
            if kv_cache is not None:
                kv_latent, k_pe = kv_cache.update_and_fetch(kv_latent, k_pe)

            used_indices = False
            if self.compressed_indexer is not None:
                selection = self.compressed_indexer(
                    x,
                    qr,
                    cos_half,
                    sin_half,
                    cache=idx_cache,
                    attention_mask=kv_valid_mask,
                )
                if selection is not None:
                    kind, payload = selection
                    if kind == "indices":
                        used_indices = True
                        gather_idx = payload[:, :, :, None]
                        kv_latent = mx.take_along_axis(
                            kv_latent,
                            mx.broadcast_to(
                                gather_idx,
                                (*payload.shape, kv_latent.shape[-1]),
                            ),
                            axis=2,
                        )
                        k_pe = mx.take_along_axis(
                            k_pe,
                            mx.broadcast_to(
                                gather_idx,
                                (*payload.shape, k_pe.shape[-1]),
                            ),
                            axis=2,
                        )
                        if kv_valid_mask is not None:
                            mask = mx.take_along_axis(
                                kv_valid_mask[:, None, :], payload, axis=-1
                            )[:, :, None, :]
                        else:
                            mask = None
                    else:
                        mask = payload if mask is None else (payload & mask)

                if kv_cache is not None and idx_cache is not None:
                    deps = [
                        arr
                        for arr in (idx_cache.compressed_keys, idx_cache.tail_keys)
                        if arr is not None
                    ]
                    if deps:
                        kv_cache.keys = mx.depends(kv_cache.keys, tuple(deps))
            if kv_valid_mask is not None and not used_indices:
                key_valid = kv_valid_mask[:, None, None, :]
                mask = key_valid if mask is None else (mask & key_valid)
            kv_cache_for_sdpa = kv_cache

        pe_scores = (q_pe * self.scale) @ k_pe.swapaxes(-1, -2)
        if mask is not None:
            pe_scores = mx.where(
                mask,
                pe_scores,
                mx.array(-mx.inf, dtype=pe_scores.dtype),
            )

        if seq_len == 1:
            q_attn = self.embed_q(q_nope, transpose=False)
            k = v = kv_latent
        else:
            q_attn = q_nope
            k = self.embed_q(kv_latent, transpose=True)
            v = self.unembed_out(kv_latent, transpose=True)

        output = scaled_dot_product_attention(
            q_attn,
            k,
            v,
            cache=kv_cache_for_sdpa,
            scale=self.scale,
            mask=pe_scores,
            sinks=self.learnable_sink_param.astype(q_attn.dtype),
        )
        if seq_len == 1:
            output = self.unembed_out(output, transpose=True)

        output = output * gate
        output = output.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, -1)
        return self.post_proj_norm(self.o_proj(output))


class HyV4FlashDecoderLayer(nn.Module):
    def __init__(self, config: TextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_sliding = config.is_sliding_layer(layer_idx)
        self.engram_layer = (
            HYV4FlashEngramLayer(config, layer_idx + 1)
            if config.has_engram_layer(layer_idx)
            else None
        )
        self.hc_attn_layer = IdentityHyperConnection(config)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = HyV4FlashAttention(config, layer_idx)
        self.hc_mlp_layer = IdentityHyperConnection(config)
        self.post_attention_layernorm = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.mlp = (
            HyV4FlashMoE(config)
            if config.is_sparse_mlp(layer_idx)
            else HyV4FlashDenseMLP(config)
        )

    def __call__(
        self,
        h: mx.array,
        cos_half: mx.array,
        sin_half: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        ple_input_ids: Optional[mx.array] = None,
        ple_mask: Optional[mx.array] = None,
        kv_valid_mask: Optional[mx.array] = None,
    ) -> mx.array:
        if self.engram_layer is not None and ple_input_ids is not None:
            h = h + self.engram_layer(h, ple_input_ids, ple_mask)

        residual = h
        x, post = self.hc_attn_layer(h)
        x = self.self_attn(
            self.input_layernorm(x),
            cos_half=cos_half,
            sin_half=sin_half,
            mask=mask,
            cache=cache,
            kv_valid_mask=kv_valid_mask,
        )
        h = hc_expand(x, residual, post)

        residual = h
        x, post = self.hc_mlp_layer(h)
        x = self.mlp(self.post_attention_layernorm(x))
        return hc_expand(x, residual, post)


class HyV4FlashModel(nn.Module):
    def __init__(self, config: TextConfig):
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [
            HyV4FlashDecoderLayer(config, idx)
            for idx in range(config.num_hidden_layers)
        ]
        self.hc_head = IdentityHyperHead(config)
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        sparse_rope = config.rope_parameters["deepseek_sparse_attention"]
        sliding_rope = config.rope_parameters["sliding_attention"]
        sparse_dim = config.qk_rope_head_dim
        sliding_dim = config.swa_qk_rope_head_dim or config.qk_rope_head_dim

        object.__setattr__(
            self,
            "_sparse_inv_freq",
            1.0
            / (
                float(sparse_rope["rope_theta"])
                ** (mx.arange(0, sparse_dim, 2, dtype=mx.float32) / sparse_dim)
            ),
        )
        object.__setattr__(
            self,
            "_sliding_inv_freq",
            1.0
            / (
                float(sliding_rope["rope_theta"])
                ** (mx.arange(0, sliding_dim, 2, dtype=mx.float32) / sliding_dim)
            ),
        )
        self._sparse_mrope_section = list(sparse_rope["mrope_section"])
        self._sliding_mrope_section = list(sliding_rope["mrope_section"])

    @staticmethod
    def _has_active_cache(cache) -> bool:
        return bool(cache) and any(c is not None for c in cache)

    def _cache_offset(self, cache) -> int:
        if not cache:
            return 0
        for entry in cache:
            if entry is None:
                continue
            if hasattr(entry, "caches"):
                return int(entry.caches[0].offset)
            return int(entry.offset)
        return 0

    def _find_engram_history(self, cache) -> Optional[EngramHistoryCache]:
        if not cache or cache[0] is None:
            return None
        first = cache[0]
        direct = getattr(first, "engram_history", None)
        if isinstance(direct, EngramHistoryCache):
            return direct
        if isinstance(first, CacheList):
            for child in first.caches:
                if isinstance(child, EngramHistoryCache):
                    return child
        return None

    def _get_or_create_engram_history(self, cache) -> EngramHistoryCache:
        engram_history = self._find_engram_history(cache)
        if engram_history is None:
            engram_history = EngramHistoryCache(
                ngram_size=self.config.engram_max_ngram_size,
                pad_id=self.config.engram_pad_id,
            )
            if cache and cache[0] is not None:
                first = cache[0]
                if isinstance(first, CacheList):
                    first.caches = (*first.caches, engram_history)
                else:
                    first.engram_history = engram_history
        return engram_history

    def _cache_padding_state(self, cache) -> Tuple[int, int]:
        if not cache:
            return 0, 0
        engram_history = self._find_engram_history(cache)
        if engram_history is not None:
            return int(engram_history.left_pad), int(engram_history.right_pad)
        for entry in cache:
            if entry is None:
                continue
            if isinstance(entry, CacheList):
                for child in entry.caches:
                    if hasattr(child, "left_pad") and hasattr(child, "right_pad"):
                        return int(child.left_pad), int(child.right_pad)
            elif hasattr(entry, "left_pad") and hasattr(entry, "right_pad"):
                return int(entry.left_pad), int(entry.right_pad)
        return 0, 0

    def _update_cache_padding_state(self, cache, left_pad: int, right_pad: int) -> None:
        if not cache:
            return
        engram_history = self._find_engram_history(cache)
        if engram_history is not None:
            engram_history.left_pad = left_pad
            engram_history.right_pad = right_pad
        for entry in cache:
            if entry is None:
                continue
            if isinstance(entry, CacheList):
                for child in entry.caches:
                    if isinstance(child, HyV4FlashRotatingKVCache):
                        child.left_pad = left_pad
                        child.right_pad = right_pad
            elif isinstance(entry, HyV4FlashRotatingKVCache):
                entry.left_pad = left_pad
                entry.right_pad = right_pad

    def _cache_rope_state(self, cache) -> Tuple[Tuple[int, ...], bool, Tuple[int, ...]]:
        if not cache:
            return (), False, ()
        engram_history = self._find_engram_history(cache)
        if engram_history is not None:
            return (
                tuple(engram_history.rope_deltas),
                bool(engram_history.has_mrope),
                tuple(engram_history.last_t_positions),
            )
        for entry in cache:
            if entry is None:
                continue
            if isinstance(entry, CacheList):
                for child in entry.caches:
                    if hasattr(child, "rope_deltas") and hasattr(child, "has_mrope"):
                        return (
                            tuple(child.rope_deltas),
                            bool(child.has_mrope),
                            tuple(getattr(child, "last_t_positions", ())),
                        )
            elif hasattr(entry, "rope_deltas") and hasattr(entry, "has_mrope"):
                return (
                    tuple(entry.rope_deltas),
                    bool(entry.has_mrope),
                    tuple(getattr(entry, "last_t_positions", ())),
                )
        return (), False, ()

    def _update_cache_rope_state(
        self,
        cache,
        rope_deltas: Tuple[int, ...],
        has_mrope: bool,
        last_t_positions: Tuple[int, ...],
    ) -> None:
        if not cache:
            return
        engram_history = self._find_engram_history(cache)
        if engram_history is not None:
            engram_history.rope_deltas = tuple(rope_deltas)
            engram_history.has_mrope = has_mrope
            engram_history.last_t_positions = tuple(last_t_positions)
        for entry in cache:
            if entry is None:
                continue
            if isinstance(entry, CacheList):
                for child in entry.caches:
                    if isinstance(child, HyV4FlashRotatingKVCache):
                        child.rope_deltas = tuple(rope_deltas)
                        child.has_mrope = has_mrope
                        child.last_t_positions = tuple(last_t_positions)
            elif isinstance(entry, HyV4FlashRotatingKVCache):
                entry.rope_deltas = tuple(rope_deltas)
                entry.has_mrope = has_mrope
                entry.last_t_positions = tuple(last_t_positions)

    def _build_ple_inputs(
        self,
        input_ids: Optional[mx.array],
        cache: Optional[Any],
        valid_mask: Optional[mx.array] = None,
    ):
        if not self.config.engram_layer_ids or input_ids is None:
            return None, None
        engram_history = self._get_or_create_engram_history(cache)
        ple_input_ids = engram_history.build_ngram_tokens(
            input_ids, valid_mask=valid_mask
        )
        ple_mask = (
            (input_ids != self.config.image_token_id)
            & (input_ids != self.config.video_token_id)
            & (input_ids != self.config.engram_pad_id)
        )
        if valid_mask is not None:
            ple_mask = ple_mask & valid_mask.astype(mx.bool_)
        return ple_input_ids, ple_mask

    @staticmethod
    def _validate_contiguous_mask(mask_np: np.ndarray) -> None:
        for row in mask_np:
            nz = np.flatnonzero(row)
            if nz.size > 0 and (int(nz[-1]) - int(nz[0]) + 1) != int(nz.size):
                raise ValueError(
                    "Non-contiguous or interior-padded attention_mask is not supported."
                )

    @staticmethod
    def _normalize_rope_deltas(
        rope_deltas: Optional[mx.array], batch_size: int
    ) -> Optional[mx.array]:
        if rope_deltas is None:
            return None
        if not isinstance(rope_deltas, mx.array):
            rope_deltas = mx.array(rope_deltas)
        delta = rope_deltas.astype(mx.int32)
        if delta.ndim == 0:
            delta = delta.reshape(1, 1)
        elif delta.ndim == 1:
            delta = delta[:, None]
        if delta.shape[0] == 1 and batch_size > 1:
            delta = mx.broadcast_to(delta, (batch_size, 1))
        elif delta.shape[0] != batch_size:
            raise ValueError(
                f"rope_deltas batch size {delta.shape[0]} does not match "
                f"input batch size {batch_size}."
            )
        return delta

    def _validate_mask_and_positions(
        self,
        attention_mask: Optional[mx.array],
        position_ids: Optional[mx.array],
        batch_size: int,
        seq_len: int,
        offset: int,
        *,
        cached_left_pad: int = 0,
        cached_right_pad: int = 0,
        has_cache: bool = False,
        rope_deltas: Optional[mx.array] = None,
        cached_rope_deltas: Tuple[int, ...] = (),
        cached_has_mrope: bool = False,
        cached_last_t_positions: Tuple[int, ...] = (),
    ) -> Tuple[
        Optional[mx.array],
        Optional[mx.array],
        mx.array,
        int,
        int,
        Tuple[int, ...],
        bool,
        Tuple[int, ...],
    ]:
        prev_valid_offset = offset - cached_left_pad - cached_right_pad
        if prev_valid_offset < 0:
            raise ValueError(
                f"Corrupt cache padding state: offset={offset}, "
                f"left_pad={cached_left_pad}, right_pad={cached_right_pad}."
            )

        prefix_mask_1d: Optional[np.ndarray] = None
        if offset > 0:
            prefix_mask_1d = np.zeros((offset,), dtype=bool)
            if prev_valid_offset > 0:
                prefix_mask_1d[
                    cached_left_pad : cached_left_pad + prev_valid_offset
                ] = True

        kv_valid_mask: Optional[mx.array] = None
        cur_valid_mask: Optional[mx.array] = None
        cur_valid_np: Optional[np.ndarray] = None
        new_left_pad = cached_left_pad
        new_right_pad = cached_right_pad

        if attention_mask is not None:
            if not isinstance(attention_mask, mx.array):
                attention_mask = mx.array(attention_mask)
            if attention_mask.ndim != 2:
                raise ValueError(
                    "hy_v4_flash only supports 2D [B, T] binary attention_mask; "
                    f"got shape {tuple(attention_mask.shape)}."
                )
            if attention_mask.shape[0] != batch_size:
                raise ValueError(
                    f"attention_mask batch size {attention_mask.shape[0]} does not "
                    f"match input batch size {batch_size}."
                )
            mask_len = int(attention_mask.shape[1])
            expected_total = offset + seq_len
            if offset == 0:
                if mask_len != seq_len:
                    raise ValueError(
                        f"attention_mask length {mask_len} does not match sequence length {seq_len}."
                    )
            elif mask_len not in (seq_len, expected_total):
                raise ValueError(
                    f"attention_mask length {mask_len} must match seq_len ({seq_len}) "
                    f"or offset + seq_len ({expected_total})."
                )
            if attention_mask.dtype != mx.bool_:
                is_binary = bool(
                    mx.all((attention_mask == 0) | (attention_mask == 1)).item()
                )
                if not is_binary:
                    raise ValueError(
                        "Unsupported attention_mask values; expected binary 0/1 validity mask."
                    )
            mask_bool = attention_mask.astype(mx.bool_)
            if mask_len == expected_total:
                kv_valid_mask = mask_bool
                cur_valid_mask = mask_bool[:, offset:]
                kv_valid_np = np.asarray(kv_valid_mask)
                if offset > 0 and has_cache and prefix_mask_1d is not None:
                    if not bool(
                        np.all(kv_valid_np[:, :offset] == prefix_mask_1d[None, :])
                    ):
                        raise ValueError(
                            "attention_mask prefix does not match cached padding state."
                        )
            else:
                cur_valid_mask = mask_bool
                prefix_mx = mx.broadcast_to(
                    mx.array(prefix_mask_1d)[None, :], (batch_size, offset)
                )
                kv_valid_mask = mx.concatenate([prefix_mx, mask_bool], axis=1)
                kv_valid_np = np.asarray(kv_valid_mask)

            self._validate_contiguous_mask(kv_valid_np)
            if has_cache and batch_size > 1:
                if not bool(np.all(kv_valid_np == kv_valid_np[0:1])):
                    raise ValueError(
                        "Heterogeneous per-row padding is not supported with stateful cache."
                    )
            cur_valid_np = kv_valid_np[:, offset:]
            nz = np.flatnonzero(kv_valid_np[0])
            if nz.size == 0:
                new_left_pad = offset + seq_len
                new_right_pad = 0
            else:
                new_left_pad = int(nz[0])
                new_right_pad = (offset + seq_len) - (int(nz[-1]) + 1)
        elif cached_left_pad > 0 or cached_right_pad > 0:
            if cached_right_pad > 0:
                raise ValueError(
                    "Non-contiguous or interior-padded attention_mask is not supported: "
                    "cannot continue with valid tokens after trailing padding."
                )
            prefix_mx = mx.broadcast_to(
                mx.array(prefix_mask_1d)[None, :], (batch_size, offset)
            )
            kv_valid_mask = mx.concatenate(
                [prefix_mx, mx.ones((batch_size, seq_len), dtype=mx.bool_)], axis=1
            )
            new_left_pad = cached_left_pad
            new_right_pad = 0

        delta_arr = self._normalize_rope_deltas(rope_deltas, batch_size)
        if delta_arr is None and has_cache and offset > 0 and cached_rope_deltas:
            if len(cached_rope_deltas) == 1 and batch_size > 1:
                resolved_cached = cached_rope_deltas * batch_size
            elif len(cached_rope_deltas) == batch_size:
                resolved_cached = cached_rope_deltas
            else:
                raise ValueError(
                    f"Cached rope_deltas batch size {len(cached_rope_deltas)} does not match "
                    f"input batch size {batch_size}."
                )
            if any(d != 0 for d in resolved_cached):
                delta_arr = mx.array(resolved_cached, dtype=mx.int32).reshape(
                    batch_size, 1
                )

        if delta_arr is not None:
            new_rope_deltas: Tuple[int, ...] = tuple(
                int(x) for x in np.asarray(delta_arr).reshape(-1).tolist()
            )
        elif cached_rope_deltas:
            new_rope_deltas = cached_rope_deltas
        else:
            new_rope_deltas = ()

        has_nonzero_delta = any(d != 0 for d in new_rope_deltas)
        new_has_mrope = (
            cached_has_mrope
            or has_nonzero_delta
            or (
                position_ids is not None
                and isinstance(position_ids, (mx.array, np.ndarray))
                and position_ids.ndim == 3
            )
        )
        new_last_t_positions: Tuple[int, ...] = cached_last_t_positions

        if position_ids is None:
            if kv_valid_mask is not None:
                pos_full = mx.maximum(
                    mx.cumsum(kv_valid_mask.astype(mx.int32), axis=-1) - 1, 0
                )
                pos_cur = pos_full[:, offset:]
                if delta_arr is not None:
                    pos_cur = mx.where(
                        kv_valid_mask[:, offset:], pos_cur + delta_arr, pos_cur
                    )
                pos_3d = mx.broadcast_to(pos_cur[None, :, :], (3, batch_size, seq_len))
            else:
                pos = mx.broadcast_to(
                    mx.arange(offset, offset + seq_len, dtype=mx.int32)[None, :],
                    (batch_size, seq_len),
                )
                if delta_arr is not None:
                    pos = pos + delta_arr
                pos_3d = mx.broadcast_to(pos[None, :, :], (3, batch_size, seq_len))
            if has_cache:
                t_rows = np.asarray(pos_3d[0])
                updated_t = []
                for b in range(batch_size):
                    prev_t_b = (
                        cached_last_t_positions[b]
                        if b < len(cached_last_t_positions)
                        else (
                            cached_last_t_positions[0]
                            if len(cached_last_t_positions) == 1
                            else -1
                        )
                    )
                    valid_t = (
                        t_rows[b][cur_valid_np[b]]
                        if cur_valid_np is not None
                        else t_rows[b]
                    )
                    updated_t.append(int(valid_t[-1]) if valid_t.size > 0 else prev_t_b)
                new_last_t_positions = tuple(updated_t)
        else:
            if not isinstance(position_ids, mx.array):
                position_ids = mx.array(position_ids)
            is_strict_1d_text = False
            is_4row_pos = False
            if position_ids.ndim == 2:
                if position_ids.shape != (batch_size, seq_len):
                    raise ValueError(
                        f"Expected 2D position_ids shape {(batch_size, seq_len)}, "
                        f"got {tuple(position_ids.shape)}."
                    )
                pos_text = position_ids
                pos_3d = mx.broadcast_to(
                    position_ids[None, :, :], (3, batch_size, seq_len)
                )
                is_strict_1d_text = True
            elif position_ids.ndim == 3 and position_ids.shape[0] == 4:
                if position_ids.shape[1:] != (batch_size, seq_len):
                    raise ValueError(
                        f"Expected 4-row position_ids shape {(4, batch_size, seq_len)}, "
                        f"got {tuple(position_ids.shape)}."
                    )
                pos_text = position_ids[0]
                pos_3d = position_ids[1:]
                is_strict_1d_text = True
                is_4row_pos = True
                new_has_mrope = True
            elif position_ids.ndim == 3 and position_ids.shape[0] == 3:
                if position_ids.shape[1:] != (batch_size, seq_len):
                    raise ValueError(
                        f"Expected 3D position_ids shape {(3, batch_size, seq_len)}, "
                        f"got {tuple(position_ids.shape)}."
                    )
                pos_text = position_ids[0]
                pos_3d = position_ids
                new_has_mrope = True
            else:
                raise ValueError(
                    f"Unsupported position_ids shape {tuple(position_ids.shape)}."
                )

            pos_text_np = np.asarray(pos_text)
            delta_np = np.asarray(delta_arr) if delta_arr is not None else None
            for b in range(batch_size):
                valid_pos = (
                    pos_text_np[b][cur_valid_np[b]]
                    if cur_valid_np is not None
                    else pos_text_np[b]
                )
                if valid_pos.size == 0:
                    continue
                if valid_pos.size >= 2 and bool(np.any(np.diff(valid_pos) < 0)):
                    raise ValueError(
                        "Packed multi-document position_ids are not supported without a block-diagonal mask."
                    )
                if has_cache:
                    if is_strict_1d_text:
                        row_delta = (
                            0
                            if (is_4row_pos or delta_np is None)
                            else int(delta_np[b, 0])
                        )
                        expected_start = prev_valid_offset + row_delta
                        if int(valid_pos[0]) != expected_start:
                            raise ValueError(
                                f"Cross-call position_ids start ({int(valid_pos[0])}) does not "
                                f"match expected next logical position ({expected_start}); "
                                "document resets or position jumps are not supported on a stateful cache."
                            )
                        expected_seq = np.arange(
                            expected_start,
                            expected_start + valid_pos.size,
                            dtype=valid_pos.dtype,
                        )
                        if not bool(np.array_equal(valid_pos, expected_seq)):
                            raise ValueError(
                                "Non-sequential position_ids are not supported on a stateful cache."
                            )
                    elif prev_valid_offset > 0:
                        prev_t_b = (
                            cached_last_t_positions[b]
                            if b < len(cached_last_t_positions)
                            else (
                                cached_last_t_positions[0]
                                if len(cached_last_t_positions) == 1
                                else -1
                            )
                        )
                        if (
                            cached_has_mrope
                            or has_nonzero_delta
                            or delta_np is not None
                        ):
                            if prev_t_b >= 0 and int(valid_pos[0]) < prev_t_b:
                                raise ValueError(
                                    f"Cross-call 3D position_ids start ({int(valid_pos[0])}) regressed "
                                    f"before previous temporal position ({prev_t_b})."
                                )
                        elif int(valid_pos[0]) != prev_valid_offset:
                            raise ValueError(
                                f"Cross-call position_ids start ({int(valid_pos[0])}) does not "
                                f"match expected next logical position ({prev_valid_offset}); "
                                "document resets or position jumps are not supported on a stateful cache."
                            )
            if has_cache:
                t_rows = np.asarray(pos_3d[0])
                updated_t = []
                for b in range(batch_size):
                    prev_t_b = (
                        cached_last_t_positions[b]
                        if b < len(cached_last_t_positions)
                        else (
                            cached_last_t_positions[0]
                            if len(cached_last_t_positions) == 1
                            else -1
                        )
                    )
                    valid_t = (
                        t_rows[b][cur_valid_np[b]]
                        if cur_valid_np is not None
                        else t_rows[b]
                    )
                    updated_t.append(int(valid_t[-1]) if valid_t.size > 0 else prev_t_b)
                new_last_t_positions = tuple(updated_t)

        return (
            kv_valid_mask,
            cur_valid_mask,
            pos_3d,
            new_left_pad,
            new_right_pad,
            new_rope_deltas,
            new_has_mrope,
            new_last_t_positions,
        )

    def __call__(
        self,
        inputs: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        inputs_embeds: Optional[mx.array] = None,
        position_ids: Optional[mx.array] = None,
        ple_input_ids: Optional[mx.array] = None,
        ple_mask: Optional[mx.array] = None,
        attention_mask: Optional[mx.array] = None,
        rope_deltas: Optional[mx.array] = None,
    ) -> mx.array:
        if inputs is None and inputs_embeds is None:
            raise ValueError(
                "Either `inputs` (`input_ids`) or `inputs_embeds` must be provided."
            )
        if self.config.engram_layer_ids and ple_input_ids is None and inputs is None:
            raise ValueError(
                "HY4.1-Flash Engram layers require `input_ids` (or explicit `ple_input_ids`) "
                "when `inputs_embeds` is passed."
            )

        if inputs_embeds is None:
            h_in = self.embed_tokens(inputs)
        else:
            h_in = inputs_embeds

        batch_size, seq_len, hidden_size = h_in.shape
        if inputs is not None and tuple(inputs.shape) != (batch_size, seq_len):
            raise ValueError(
                f"Expected inputs shape {(batch_size, seq_len)}, got {tuple(inputs.shape)}."
            )
        if ple_input_ids is not None:
            if not isinstance(ple_input_ids, mx.array):
                ple_input_ids = mx.array(ple_input_ids)
            expected_ple_shape = (
                batch_size,
                seq_len,
                self.config.engram_max_ngram_size,
            )
            if tuple(ple_input_ids.shape) != expected_ple_shape:
                raise ValueError(
                    f"Expected ple_input_ids shape {expected_ple_shape}, "
                    f"got {tuple(ple_input_ids.shape)}."
                )
        if ple_mask is not None:
            if not isinstance(ple_mask, mx.array):
                ple_mask = mx.array(ple_mask)
            if tuple(ple_mask.shape) != (batch_size, seq_len):
                raise ValueError(
                    f"Expected ple_mask shape {(batch_size, seq_len)}, "
                    f"got {tuple(ple_mask.shape)}."
                )

        has_cache = self._has_active_cache(cache)
        offset = self._cache_offset(cache)
        cached_left_pad, cached_right_pad = self._cache_padding_state(cache)
        cached_rope_deltas, cached_has_mrope, cached_last_t_positions = (
            self._cache_rope_state(cache)
        )

        (
            kv_valid_mask,
            cur_valid_mask,
            pos_3d,
            new_left_pad,
            new_right_pad,
            new_rope_deltas,
            new_has_mrope,
            new_last_t_positions,
        ) = self._validate_mask_and_positions(
            attention_mask,
            position_ids,
            batch_size,
            seq_len,
            offset,
            cached_left_pad=cached_left_pad,
            cached_right_pad=cached_right_pad,
            has_cache=has_cache,
            rope_deltas=rope_deltas,
            cached_rope_deltas=cached_rope_deltas,
            cached_has_mrope=cached_has_mrope,
            cached_last_t_positions=cached_last_t_positions,
        )

        cos_sparse, sin_sparse = compute_mrope_cos_sin(
            pos_3d, self._sparse_inv_freq, self._sparse_mrope_section
        )
        cos_sliding, sin_sliding = compute_mrope_cos_sin(
            pos_3d, self._sliding_inv_freq, self._sliding_mrope_section
        )

        if self.config.engram_layer_ids:
            if ple_input_ids is None:
                ple_input_ids, ple_mask = self._build_ple_inputs(
                    inputs, cache, valid_mask=cur_valid_mask
                )
            else:
                if has_cache:
                    history_tokens = (
                        inputs if inputs is not None else ple_input_ids[..., 0]
                    )
                    engram_history = self._get_or_create_engram_history(cache)
                    engram_history.build_ngram_tokens(
                        history_tokens, valid_mask=cur_valid_mask
                    )
                if cur_valid_mask is not None:
                    cur_valid_bool = cur_valid_mask.astype(mx.bool_)
                    ple_mask = (
                        cur_valid_bool
                        if ple_mask is None
                        else (ple_mask.astype(mx.bool_) & cur_valid_bool)
                    )

        h = mx.broadcast_to(
            h_in[:, :, None, :],
            (batch_size, seq_len, self.config.hc_mult, hidden_size),
        )
        h = mx.contiguous(h)

        if cache is None:
            cache = [None] * len(self.layers)

        sparse_mask = (
            create_causal_mask(seq_len, offset=offset)[None, None, :, :]
            if seq_len > 1
            else None
        )

        for idx, layer in enumerate(self.layers):
            if layer.is_sliding:
                h = layer(
                    h,
                    cos_half=cos_sliding,
                    sin_half=sin_sliding,
                    mask=None,
                    cache=cache[idx],
                    ple_input_ids=ple_input_ids,
                    ple_mask=ple_mask,
                    kv_valid_mask=kv_valid_mask,
                )
            else:
                h = layer(
                    h,
                    cos_half=cos_sparse,
                    sin_half=sin_sparse,
                    mask=sparse_mask,
                    cache=cache[idx],
                    ple_input_ids=ple_input_ids,
                    ple_mask=ple_mask,
                    kv_valid_mask=kv_valid_mask,
                )

        if has_cache:
            self._update_cache_padding_state(cache, new_left_pad, new_right_pad)
            self._update_cache_rope_state(
                cache, new_rope_deltas, new_has_mrope, new_last_t_positions
            )

        return self.norm(self.hc_head(h))


def _pack_mxfp8_if_raw_bytes(weight: mx.array) -> mx.array:
    if weight.dtype in (mx.uint8, mx.int8):
        return weight.view(mx.uint32)
    return weight


class LanguageModel(nn.Module):
    uses_token_padding_mask = True

    def __init__(self, config: TextConfig, full_config: Optional[Any] = None):
        super().__init__()
        if full_config is not None:
            if getattr(full_config, "image_token_id", None) is not None:
                config.image_token_id = int(full_config.image_token_id)
            if getattr(full_config, "video_token_id", None) is not None:
                config.video_token_id = int(full_config.video_token_id)
        self.args = config
        self.config = config
        self._full_config = full_config
        self.model_type = config.model_type
        self.model = HyV4FlashModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self._rope_deltas: Optional[mx.array] = None
        self._position_ids: Optional[mx.array] = None

    def _spatial_merge_size(self) -> int:
        if self._full_config is not None:
            vc = getattr(self._full_config, "vision_config", None)
            if vc is not None and getattr(vc, "spatial_merge_size", None):
                return int(vc.spatial_merge_size)
            if getattr(self._full_config, "spatial_merge_size", None):
                return int(self._full_config.spatial_merge_size)
        return 2

    @staticmethod
    def get_vision_position_ids(
        start_position: int,
        grid_thw,
        temp_merge_size: int = 1,
        spatial_merge_size: int = 2,
    ) -> np.ndarray:
        """Compute 3D M-RoPE positions `(3, T * H_m * (W_m + 1))` for one image or video.

        Matches upstream `HYV4FlashModel.get_vision_position_ids`: every merged row
        appends one newline token (`W_m + 1` columns) and each frame advances all
        three axes by `max(H_m, W_m + 1)`.
        """
        llm_grid_t = int(grid_thw[0]) // int(temp_merge_size)
        llm_grid_h = int(grid_thw[1]) // int(spatial_merge_size)
        llm_grid_w = int(grid_thw[2]) // int(spatial_merge_size)

        block_stride = max(llm_grid_h, llm_grid_w + 1)
        pos_t = np.arange(llm_grid_t, dtype=np.int32) * block_stride
        pos_h = np.arange(llm_grid_h, dtype=np.int32)
        pos_w = np.arange(llm_grid_w + 1, dtype=np.int32)

        t_grid, h_grid, w_grid = np.meshgrid(pos_t, pos_h, pos_w, indexing="ij")
        vision_pos = np.stack(
            [t_grid, h_grid + t_grid, w_grid + t_grid], axis=0
        ).reshape(3, -1)
        return vision_pos + int(start_position)

    def get_rope_index(
        self,
        input_ids: mx.array,
        image_grid_thw: Optional[mx.array] = None,
        video_grid_thw: Optional[mx.array] = None,
        attention_mask: Optional[mx.array] = None,
        mm_token_type_ids: Optional[mx.array] = None,
    ) -> Tuple[mx.array, mx.array]:
        """Compute 3D M-RoPE `position_ids` `(3, B, L)` and `rope_deltas` `(B, 1)`."""
        batch_size, seq_len = input_ids.shape
        if image_grid_thw is None and video_grid_thw is None:
            if attention_mask is not None:
                mask_arr = (
                    attention_mask
                    if isinstance(attention_mask, mx.array)
                    else mx.array(attention_mask)
                )
                pos = mx.cumsum(mask_arr.astype(mx.int32), axis=-1) - 1
                pos = mx.where(mask_arr == 0, mx.zeros_like(pos), pos)
                pos_3d = mx.broadcast_to(pos[None, :, :], (3, batch_size, seq_len))
            else:
                pos = mx.arange(seq_len, dtype=mx.int32)[None, None, :]
                pos_3d = mx.broadcast_to(pos, (3, batch_size, seq_len))
            return pos_3d, mx.zeros((batch_size, 1), dtype=mx.int32)

        spatial_merge_size = self._spatial_merge_size()
        ids_np = np.asarray(input_ids, dtype=np.int64)
        mask_np = (
            np.asarray(attention_mask, dtype=bool)
            if attention_mask is not None
            else None
        )
        if mm_token_type_ids is None:
            mm_np = np.zeros_like(ids_np, dtype=np.int32)
            mm_np[ids_np == self.config.image_token_id] = 1
            mm_np[ids_np == self.config.video_token_id] = 2
        else:
            mm_np = np.asarray(mm_token_type_ids, dtype=np.int32)
            if mm_np.shape != ids_np.shape:
                raise ValueError(
                    f"mm_token_type_ids shape {mm_np.shape} does not match "
                    f"input_ids shape {ids_np.shape}."
                )

        img_grids = (
            np.asarray(image_grid_thw, dtype=np.int64).reshape(-1, 3).tolist()
            if image_grid_thw is not None
            else []
        )
        vid_grids = (
            np.asarray(video_grid_thw, dtype=np.int64).reshape(-1, 3).tolist()
            if video_grid_thw is not None
            else []
        )
        grid_iters = {1: iter(img_grids), 2: iter(vid_grids)}

        position_ids = np.zeros((3, batch_size, seq_len), dtype=np.int32)
        mrope_position_deltas = []

        for batch_idx in range(batch_size):
            token_types = mm_np[batch_idx]
            if mask_np is not None:
                valid_cols = mask_np[batch_idx]
                token_types = token_types[valid_cols]
            else:
                valid_cols = None

            if token_types.size == 0:
                mrope_position_deltas.append(0)
                continue

            groups = []
            for key, grp in itertools.groupby(
                enumerate(token_types.tolist()), lambda x: x[1]
            ):
                items = list(grp)
                groups.append((int(key), items[0][0], items[-1][0] + 1))

            current_pos = 0
            pos_parts = []
            for modality_type, start_idx, end_idx in groups:
                run_len = end_idx - start_idx
                if modality_type == 0:
                    text_pos = np.arange(run_len, dtype=np.int32) + current_pos
                    pos_parts.append(np.broadcast_to(text_pos[None, :], (3, run_len)))
                    current_pos += run_len
                elif modality_type in (1, 2):
                    consumed = 0
                    while consumed < run_len:
                        try:
                            grid = next(grid_iters[modality_type])
                        except StopIteration as exc:
                            kind = "image" if modality_type == 1 else "video"
                            raise ValueError(
                                f"More {kind} token spans in input_ids than {kind}_grid_thw entries."
                            ) from exc
                        vis_pos = self.get_vision_position_ids(
                            current_pos,
                            grid,
                            temp_merge_size=1,
                            spatial_merge_size=spatial_merge_size,
                        )
                        pos_parts.append(vis_pos)
                        consumed += vis_pos.shape[1]
                        current_pos = int(vis_pos.max()) + 1
                    if consumed != run_len:
                        kind = "image" if modality_type == 1 else "video"
                        raise ValueError(
                            f"{kind.capitalize()} placeholder span length ({run_len}) does not match "
                            f"vision grid token count ({consumed})."
                        )
                else:
                    raise ValueError(
                        f"Unsupported mm_token_type_ids value: {modality_type!r}."
                    )

            llm_positions = np.concatenate(pos_parts, axis=1)
            if valid_cols is not None:
                position_ids[:, batch_idx, valid_cols] = llm_positions
            else:
                position_ids[:, batch_idx, :] = llm_positions
            mrope_position_deltas.append(
                int(llm_positions.max()) + 1 - int(token_types.size)
            )

        for modality_type, label in ((1, "image"), (2, "video")):
            if next(grid_iters[modality_type], None) is not None:
                raise ValueError(
                    f"Unused {label}_grid_thw entries remaining after indexing input_ids."
                )

        return (
            mx.array(position_ids, dtype=mx.int32),
            mx.array(mrope_position_deltas, dtype=mx.int32).reshape(batch_size, 1),
        )

    def __call__(
        self,
        inputs: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        inputs_embeds: Optional[mx.array] = None,
        **kwargs,
    ) -> LanguageModelOutput:
        if inputs is None:
            inputs = kwargs.get("input_ids")
        position_ids = kwargs.get("position_ids")
        rope_deltas = kwargs.get("rope_deltas")
        ple_input_ids = kwargs.get("ple_input_ids")
        ple_mask = kwargs.get("ple_mask")
        mask = kwargs.get("mask")
        attention_mask = kwargs.get("attention_mask")
        if mask is not None and attention_mask is not None:
            if mask.shape != attention_mask.shape or not bool(
                mx.array_equal(
                    mask.astype(mx.bool_), attention_mask.astype(mx.bool_)
                ).item()
            ):
                raise ValueError(
                    "Conflicting `mask` and `attention_mask` passed to hy_v4_flash.LanguageModel."
                )
        effective_mask = attention_mask if attention_mask is not None else mask
        return_hidden = kwargs.pop("return_hidden", False)
        skip_logits = kwargs.pop("skip_logits", False)
        logits_to_keep = kwargs.pop("logits_to_keep", None)

        offset = self.model._cache_offset(cache)
        seq_len = (
            inputs_embeds.shape[1]
            if inputs_embeds is not None
            else (inputs.shape[1] if inputs is not None else 0)
        )
        if position_ids is not None and offset == 0:
            self._position_ids = position_ids
        if rope_deltas is not None:
            self._rope_deltas = rope_deltas
        if (
            position_ids is not None
            and seq_len > 0
            and position_ids.shape[-1] > seq_len
        ):
            position_ids = position_ids[..., offset : offset + seq_len]

        hidden = self.model(
            inputs=inputs,
            cache=cache,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            ple_input_ids=ple_input_ids,
            ple_mask=ple_mask,
            attention_mask=effective_mask,
            rope_deltas=rope_deltas,
        )
        if skip_logits:
            logits = None
        else:
            if logits_to_keep:
                if logits_to_keep < 0:
                    raise ValueError("logits_to_keep must be nonnegative")
                hidden_for_logits = hidden[:, -logits_to_keep:, :]
            else:
                hidden_for_logits = hidden
            if isinstance(self.lm_head, nn.QuantizedLinear):
                logits = self.lm_head(hidden_for_logits)
            elif self.config.enable_lm_head_fp32:
                logits = self.lm_head(
                    hidden_for_logits.astype(self.lm_head.weight.dtype)
                )
            else:
                logits = self.lm_head(hidden_for_logits)

        return LanguageModelOutput(
            logits=logits,
            hidden_states=[hidden] if return_hidden else None,
        )

    @property
    def layers(self):
        return self.model.layers

    @property
    def cast_predicate(self):
        enable_lm_head_fp32 = self.config.enable_lm_head_fp32

        def predicate(path: str) -> bool:
            if (
                "e_score_correction_bias" in path
                or path.endswith(".mlp.gate.weight")
                or "learnable_sink_param" in path
                or ".hc_attn_layer." in path
                or ".hc_mlp_layer." in path
                or ".hc_head." in path
                or ".compressed_indexer.key_value_projection" in path
                or ".compressed_indexer.key_gate_projection" in path
                or ".compressed_indexer.intra_group_ape" in path
                or "engram_layer.lookup_table" in path
            ):
                return False
            if enable_lm_head_fp32 and (path == "lm_head" or path.endswith(".lm_head")):
                return False
            return True

        return predicate

    def make_cache(self):
        caches = []
        has_engram = bool(self.config.engram_layer_ids)
        for idx, layer in enumerate(self.layers):
            engram_history = (
                EngramHistoryCache(
                    ngram_size=self.config.engram_max_ngram_size,
                    pad_id=self.config.engram_pad_id,
                )
                if (idx == 0 and has_engram)
                else None
            )
            if layer.is_sliding:
                rot = HyV4FlashRotatingKVCache(max_size=self.config.sliding_window)
                if engram_history is not None:
                    caches.append(CacheList(rot, engram_history))
                else:
                    caches.append(rot)
            else:
                caches.append(
                    HyV4FlashSparseCache(
                        compress_ratio=self.config.compress_ratio,
                        engram_history=engram_history,
                    )
                )
        return caches

    def sanitize(self, weights: Dict[str, mx.array]) -> Dict[str, mx.array]:
        """Idempotently sanitize raw HF, smt-quantized, or mlx-vlm weights."""
        weights = dict(weights)

        # Normalize optional language_model prefix so sanitize works both standalone
        # and when invoked from top-level Model.sanitize().
        has_lm_prefix = any(k.startswith("language_model.") for k in weights)
        prefix = "language_model." if has_lm_prefix else ""

        # Drop serving-only draft layers (dfly / mtp).
        weights = {
            k: v
            for k, v in weights.items()
            if not (
                k.startswith(f"{prefix}model.dfly_layers.")
                or k.startswith("model.dfly_layers.")
                or k.startswith(f"{prefix}model.mtp.")
                or k.startswith("model.mtp.")
                or k.startswith("mtp.")
            )
        }

        for layer_idx in range(self.config.num_hidden_layers):
            mlp_prefix = f"{prefix}model.layers.{layer_idx}.mlp"
            switch_prefix = f"{mlp_prefix}.switch_mlp"

            if self.config.is_sparse_mlp(layer_idx):
                # 1. Raw HF / smt fused expert tensors: experts.{gate_up_proj,down_proj}[.{weight,scales,biases}]
                for proj in ("gate_up_proj", "down_proj"):
                    bare_key = f"{mlp_prefix}.experts.{proj}"
                    bare_scale_key = f"{mlp_prefix}.experts.{proj}_scale"
                    dot_scale_key = f"{mlp_prefix}.experts.{proj}.scales"
                    if bare_key in weights:
                        w = weights.pop(bare_key)
                        if bare_scale_key in weights:
                            weights[f"{switch_prefix}.{proj}.weight"] = (
                                _pack_mxfp8_if_raw_bytes(w)
                            )
                            weights[f"{switch_prefix}.{proj}.scales"] = weights.pop(
                                bare_scale_key
                            )
                        elif dot_scale_key in weights:
                            weights[f"{switch_prefix}.{proj}.weight"] = (
                                _pack_mxfp8_if_raw_bytes(w)
                            )
                        else:
                            weights[f"{switch_prefix}.{proj}.weight"] = w

                    for suffix in EXPERT_WEIGHT_SUFFIXES:
                        src_key = f"{mlp_prefix}.experts.{proj}.{suffix}"
                        if src_key in weights:
                            val = weights.pop(src_key)
                            if suffix == "weight":
                                val = _pack_mxfp8_if_raw_bytes(val)
                            weights[f"{switch_prefix}.{proj}.{suffix}"] = val

                # 2. Optional per-expert unstacked layout: experts.{e}.{gate_proj,up_proj,down_proj}.*
                for name in ("gate_proj", "up_proj", "down_proj"):
                    stack_expert_projection(
                        weights,
                        f"{mlp_prefix}.experts",
                        name,
                        f"{switch_prefix}.{name}",
                        self.config.n_routed_experts,
                    )
                expand_expert_scales(
                    weights,
                    [f"{switch_prefix}.{name}" for name in ("gate_proj", "up_proj")],
                )
                for suffix in EXPERT_WEIGHT_SUFFIXES:
                    gate_key = f"{switch_prefix}.gate_proj.{suffix}"
                    up_key = f"{switch_prefix}.up_proj.{suffix}"
                    if gate_key in weights and up_key in weights:
                        weights[f"{switch_prefix}.gate_up_proj.{suffix}"] = (
                            mx.concatenate(
                                [weights.pop(gate_key), weights.pop(up_key)], axis=1
                            )
                        )

            # 3. Split MLA kv_b_proj into embed_q / unembed_out for absorbed decode.
            attn_prefix = f"{prefix}model.layers.{layer_idx}.self_attn"
            kv_w_key = f"{attn_prefix}.kv_b_proj.weight"
            if kv_w_key in weights:
                kv_s_key = f"{attn_prefix}.kv_b_proj.scales"
                kv_b_key = f"{attn_prefix}.kv_b_proj.biases"
                kv_alt_scale_key = f"{attn_prefix}.kv_b_proj.weight_scale"
                num_heads = self.config.layer_num_attention_heads(layer_idx)
                qk_nope = self.config.layer_qk_nope_head_dim(layer_idx)
                v_dim = self.config.layer_v_head_dim(layer_idx)
                kv_rank = self.config.kv_lora_rank

                kv_w = weights.pop(kv_w_key)
                scales = weights.pop(kv_s_key, None)
                if scales is None:
                    scales = weights.pop(kv_alt_scale_key, None)
                biases = weights.pop(kv_b_key, None)

                if scales is not None:
                    # Slice quantized kv_b_proj strictly along axis 0 (head/channel)
                    # without touching the packed kv_lora_rank quantization axis.
                    packed_w = _pack_mxfp8_if_raw_bytes(kv_w).reshape(
                        num_heads, qk_nope + v_dim, -1
                    )
                    scales_r = scales.reshape(num_heads, qk_nope + v_dim, -1)
                    weights[f"{attn_prefix}.embed_q.weight"] = mx.contiguous(
                        packed_w[:, :qk_nope, :]
                    )
                    weights[f"{attn_prefix}.embed_q.scales"] = mx.contiguous(
                        scales_r[:, :qk_nope, :]
                    )
                    weights[f"{attn_prefix}.unembed_out.weight"] = mx.contiguous(
                        packed_w[:, qk_nope:, :]
                    )
                    weights[f"{attn_prefix}.unembed_out.scales"] = mx.contiguous(
                        scales_r[:, qk_nope:, :]
                    )
                    if biases is not None:
                        biases_r = biases.reshape(num_heads, qk_nope + v_dim, -1)
                        weights[f"{attn_prefix}.embed_q.biases"] = mx.contiguous(
                            biases_r[:, :qk_nope, :]
                        )
                        weights[f"{attn_prefix}.unembed_out.biases"] = mx.contiguous(
                            biases_r[:, qk_nope:, :]
                        )
                else:
                    kv_f = kv_w.reshape(num_heads, qk_nope + v_dim, kv_rank)
                    weights[f"{attn_prefix}.embed_q.weight"] = mx.contiguous(
                        kv_f[:, :qk_nope, :]
                    )
                    weights[f"{attn_prefix}.unembed_out.weight"] = mx.contiguous(
                        kv_f[:, qk_nope:, :]
                    )

        # 4. Promote unquantized fp32-sensitive parameters once at load time.
        for key in list(weights):
            val = weights[key]
            if not mx.issubdtype(val.dtype, mx.floating):
                continue
            stem = key[: -len(".weight")] if key.endswith(".weight") else key
            if f"{stem}.scales" in weights:
                continue
            if (
                key.endswith(".mlp.gate.weight")
                or key.endswith(".mlp.gate.e_score_correction_bias")
                or key.endswith(".self_attn.learnable_sink_param")
                or ".hc_attn_layer." in key
                or ".hc_mlp_layer." in key
                or ".hc_head." in key
                or key.endswith(".compressed_indexer.intra_group_ape")
                or key.endswith(".compressed_indexer.key_value_projection.weight")
                or key.endswith(".compressed_indexer.key_gate_projection.weight")
                or (
                    self.config.enable_lm_head_fp32
                    and key in ("lm_head.weight", "language_model.lm_head.weight")
                )
            ):
                weights[key] = val.astype(mx.float32)

        return weights


__all__ = [
    "HyV4FlashAttention",
    "HyV4FlashDecoderLayer",
    "HyV4FlashDenseMLP",
    "HyV4FlashMLP",
    "HyV4FlashMoE",
    "HyV4FlashModel",
    "HyV4FlashTopkRouter",
    "LanguageModel",
    "LimitedSwiGLU",
]
