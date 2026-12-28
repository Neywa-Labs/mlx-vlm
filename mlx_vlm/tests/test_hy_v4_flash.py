import errno
import fcntl
import importlib.util
import json
import os
import sys
import threading
import types
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mlx_vlm import apc
from mlx_vlm.models.cache import CacheList, RotatingKVCache
from mlx_vlm.models.hy_v4_flash import Model, ModelConfig, TextConfig, VisionConfig
from mlx_vlm.models.hy_v4_flash.cache import (
    CompressedIndexerCache,
    EngramHistoryCache,
    HyV4FlashRotatingKVCache,
    HyV4FlashSparseCache,
)
from mlx_vlm.models.hy_v4_flash.engram import (
    HYV4FlashOffloadedEngramEmbedding,
    QuantizedEngramEmbedding,
)
from mlx_vlm.models.hy_v4_flash.language import HyV4FlashAttention
from mlx_vlm.models.mla import QuantizedMultiLinear
from mlx_vlm.tools import load_tool_module, process_tool_calls
from mlx_vlm.tools.registry import _infer_tool_parser
from mlx_vlm.utils import load_model


def _tiny_config_dict(*, skip_vision: bool = False, use_pread_nocache: bool = False):
    """4-layer synthetic HY4.1-Flash config exercising every sublayer type:
    L0: dense MLP + sparse MLA (compressed indexer)
    L1: Engram (1-based id=2) + SWA MoE
    L2: SWA MoE
    L3: sparse MoE (compressed indexer)
    """
    return {
        "model_type": "hy_v4_flash",
        "image_token_id": 58,
        "video_token_id": 59,
        "skip_vision": skip_vision,
        "engram_use_pread_nocache": use_pread_nocache,
        "vision_config": {
            "model_type": "hy_v4_flash",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "out_hidden_size": 64,
            "max_image_size": 128,
            "skip_vision": skip_vision,
        },
        "text_config": {
            "model_type": "hy_v4_flash",
            "vocab_size": 64,
            "hidden_size": 64,
            "intermediate_size": 128,
            "moe_intermediate_size": 32,
            "routed_expert_hidden_size": 32,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "swa_num_attention_heads": 8,
            "swa_pattern": [0, 1, 1, 0],
            "layer_types": [
                "deepseek_sparse_attention",
                "sliding_attention",
                "sliding_attention",
                "deepseek_sparse_attention",
            ],
            "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
            "first_k_dense_replace": 1,
            "n_routed_experts": 4,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "routed_scaling_factor": 2.5,
            "norm_topk_prob": True,
            "n_group": 1,
            "topk_group": 1,
            "swiglu_limit": 10.0,
            "q_lora_rank": 32,
            "kv_lora_rank": 32,
            "qk_nope_head_dim": 32,
            "qk_rope_head_dim": 16,
            "v_head_dim": 32,
            "sliding_window": 8,
            "max_position_embeddings": 1024,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {
                "sliding_attention": {
                    "mrope_interleaved": True,
                    "mrope_section": [3, 3, 2],
                    "rope_theta": 10000.0,
                    "rope_type": "default",
                },
                "deepseek_sparse_attention": {
                    "mrope_interleaved": True,
                    "mrope_section": [3, 3, 2],
                    "rope_theta": 10000000.0,
                    "rope_type": "default",
                },
            },
            "hc_mult": 4,
            "hc_eps": 1e-6,
            "hc_magnitude": 2.0,
            "enable_lm_head_fp32": True,
            "use_compressed_indexer": True,
            "index_head_dim": 32,
            "index_n_heads": 4,
            "index_topk": 8,
            "compressed_indexer_compress_ratio": 4,
            "engram_layer_ids": [2],
            "engram_max_ngram_size": 3,
            "engram_n_embed_per_ngram": 64,
            "engram_n_head_per_ngram": 2,
            "engram_pad_id": 60,
            "engram_seed": 0,
            "engram_lookup_table_size": 62,
            "engram_layer_head_vocab_sizes": {
                "2": [[17, 19], [23, 29]],
            },
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 60,
        },
    }


def _make_random_raw_weights(cfg: ModelConfig, seed: int = 1234):
    """Build deterministic raw HF-format weights (fp32) for a tiny HY4.1-Flash config."""
    rng = np.random.default_rng(seed)
    tc = cfg.text_config

    def randn(shape, scale=0.08):
        return mx.array(rng.standard_normal(shape).astype(np.float32) * scale)

    def rand_norm(dim):
        return mx.array((1.0 + 0.1 * rng.standard_normal((dim,))).astype(np.float32))

    weights = {
        "model.embed_tokens.weight": randn((tc.vocab_size, tc.hidden_size), 0.2),
        "model.norm.weight": rand_norm(tc.hidden_size),
        "lm_head.weight": randn((tc.vocab_size, tc.hidden_size), 0.1),
        "model.hc_head.hc_head_fn": randn(
            (tc.hc_mult, tc.hc_mult * tc.hidden_size), 0.05
        ),
        "model.hc_head.hc_head_base": randn((tc.hc_mult,), 0.2),
        "model.hc_head.hc_head_scale": mx.array([0.15], dtype=mx.float32),
    }

    for idx in range(tc.num_hidden_layers):
        p = f"model.layers.{idx}"
        num_heads = tc.layer_num_attention_heads(idx)
        qk_nope = tc.layer_qk_nope_head_dim(idx)
        qk_rope = tc.layer_qk_rope_head_dim(idx)
        v_dim = tc.layer_v_head_dim(idx)
        qk_dim = qk_nope + qk_rope

        weights[f"{p}.input_layernorm.weight"] = rand_norm(tc.hidden_size)
        weights[f"{p}.post_attention_layernorm.weight"] = rand_norm(tc.hidden_size)

        for hc in ("hc_attn_layer", "hc_mlp_layer"):
            weights[f"{p}.{hc}.hc_pre.hc_fn"] = randn(
                (2 * tc.hc_mult, tc.hc_mult * tc.hidden_size), 0.05
            )
            weights[f"{p}.{hc}.hc_pre.hc_base"] = randn((2 * tc.hc_mult,), 0.2)
            weights[f"{p}.{hc}.hc_pre.hc_scale"] = mx.array(
                [0.12, 0.18], dtype=mx.float32
            )

        ap = f"{p}.self_attn"
        weights[f"{ap}.q_a_proj.weight"] = randn((tc.q_lora_rank, tc.hidden_size))
        weights[f"{ap}.q_a_layernorm.weight"] = rand_norm(tc.q_lora_rank)
        weights[f"{ap}.q_b_proj.weight"] = randn((num_heads * qk_dim, tc.q_lora_rank))
        weights[f"{ap}.kv_a_proj_with_mqa.weight"] = randn(
            (tc.kv_lora_rank + qk_rope, tc.hidden_size)
        )
        weights[f"{ap}.kv_a_layernorm.weight"] = rand_norm(tc.kv_lora_rank)
        weights[f"{ap}.kv_b_proj.weight"] = randn(
            (num_heads * (qk_nope + v_dim), tc.kv_lora_rank)
        )
        weights[f"{ap}.linear_gate.weight"] = randn((num_heads * v_dim, tc.hidden_size))
        weights[f"{ap}.learnable_sink_param"] = randn((num_heads,), 0.3)
        weights[f"{ap}.o_proj.weight"] = randn((tc.hidden_size, num_heads * v_dim))
        weights[f"{ap}.post_proj_norm.weight"] = rand_norm(tc.hidden_size)

        if not tc.is_sliding_layer(idx):
            ip = f"{ap}.compressed_indexer"
            ih = tc.indexer_num_heads
            idim = tc.indexer_head_dim
            weights[f"{ip}.query_projection.weight"] = randn(
                (ih * idim, tc.q_lora_rank)
            )
            weights[f"{ip}.head_weight_projection.weight"] = randn((ih, tc.hidden_size))
            weights[f"{ip}.token_key_projection.weight"] = randn((idim, tc.hidden_size))
            weights[f"{ip}.token_key_norm.weight"] = rand_norm(idim)
            weights[f"{ip}.key_value_projection.weight"] = randn((idim, idim))
            weights[f"{ip}.key_gate_projection.weight"] = randn((idim, idim))
            weights[f"{ip}.intra_group_ape"] = randn((tc.compress_ratio, idim), 0.2)
            weights[f"{ip}.key_norm.weight"] = rand_norm(idim)

        mp = f"{p}.mlp"
        if tc.is_sparse_mlp(idx):
            weights[f"{mp}.gate.weight"] = randn(
                (tc.n_routed_experts, tc.hidden_size), 0.1
            )
            weights[f"{mp}.gate.e_score_correction_bias"] = randn(
                (tc.n_routed_experts,), 0.15
            )
            weights[f"{mp}.routed_expert_down_proj.weight"] = randn(
                (tc.routed_expert_hidden_size, tc.hidden_size)
            )
            # Large scale on experts to actively exercise asymmetric LimitedSwiGLU(10.0).
            weights[f"{mp}.experts.gate_up_proj"] = randn(
                (
                    tc.n_routed_experts,
                    2 * tc.moe_intermediate_size,
                    tc.routed_expert_hidden_size,
                ),
                0.8,
            )
            weights[f"{mp}.experts.down_proj"] = randn(
                (
                    tc.n_routed_experts,
                    tc.routed_expert_hidden_size,
                    tc.moe_intermediate_size,
                ),
                0.1,
            )
            weights[f"{mp}.routed_expert_up_proj.weight"] = randn(
                (tc.hidden_size, tc.routed_expert_hidden_size)
            )
            weights[f"{mp}.shared_experts.gate_proj.weight"] = randn(
                (tc.moe_intermediate_size * tc.n_shared_experts, tc.hidden_size)
            )
            weights[f"{mp}.shared_experts.up_proj.weight"] = randn(
                (tc.moe_intermediate_size * tc.n_shared_experts, tc.hidden_size)
            )
            weights[f"{mp}.shared_experts.down_proj.weight"] = randn(
                (tc.hidden_size, tc.moe_intermediate_size * tc.n_shared_experts)
            )
            weights[f"{mp}.combine_output_norm.weight"] = rand_norm(tc.hidden_size)
        else:
            weights[f"{mp}.gate_proj.weight"] = randn(
                (tc.intermediate_size, tc.hidden_size)
            )
            weights[f"{mp}.up_proj.weight"] = randn(
                (tc.intermediate_size, tc.hidden_size)
            )
            weights[f"{mp}.down_proj.weight"] = randn(
                (tc.hidden_size, tc.intermediate_size)
            )
            weights[f"{mp}.post_fc2_norm.weight"] = rand_norm(tc.hidden_size)

        if tc.has_engram_layer(idx):
            ep = f"{p}.engram_layer"
            sizes = [
                s
                for order in tc.engram_layer_head_vocab_sizes[str(idx + 1)]
                for s in order
            ]
            head_dim = tc.engram_n_embed_per_ngram // tc.engram_n_head_per_ngram
            engram_size = (tc.engram_max_ngram_size - 1) * tc.engram_n_embed_per_ngram
            # Non-trivial compressed vocab map: collapses tokens into 0..40 (< table_size=62).
            lookup = np.array(
                [(i * 7 + 3) % 41 for i in range(tc.engram_lookup_table_size)],
                dtype=np.int32,
            )
            weights[f"{ep}.lookup_table"] = mx.array(lookup)
            weights[f"{ep}.multi_head_embedding.embedding.weight"] = randn(
                (sum(sizes), head_dim), 0.25
            )
            for h in range(len(sizes)):
                weights[f"{ep}.lookup_per_head_norms.{h}.weight"] = rand_norm(head_dim)
            weights[f"{ep}.value_proj.weight"] = randn((tc.hidden_size, engram_size))
            weights[f"{ep}.value_proj.bias"] = randn((tc.hidden_size,), 0.05)
            for c in range(tc.hc_mult):
                weights[f"{ep}.key_projs.{c}.weight"] = randn(
                    (tc.hidden_size, engram_size)
                )
                weights[f"{ep}.key_projs.{c}.bias"] = randn((tc.hidden_size,), 0.05)
                weights[f"{ep}.norm_key.{c}.weight"] = rand_norm(tc.hidden_size)
                weights[f"{ep}.norm_query.{c}.weight"] = rand_norm(tc.hidden_size)
                weights[f"{ep}.unified_per_hc_scales.{c}"] = randn(
                    (tc.hidden_size,), 0.05
                )
            weights[f"{ep}.unified_pre_gamma"] = rand_norm(tc.hidden_size)

    if not cfg.skip_vision and cfg.vision_config is not None:
        vc = cfg.vision_config
        pos_edge = vc.max_image_size // vc.patch_size
        merge_hidden = vc.hidden_size * (vc.spatial_merge_size**2)
        weights["vit.embeddings.patch_embedding.weight"] = randn(
            (vc.hidden_size, vc.num_channels, vc.patch_size, vc.patch_size), 0.05
        )
        if vc.add_patchemb_bias:
            weights["vit.embeddings.patch_embedding.bias"] = randn(
                (vc.hidden_size,), 0.02
            )
        weights["vit.embeddings.position_embedding.weight"] = randn(
            (pos_edge * pos_edge + 1, vc.hidden_size), 0.05
        )
        for v_idx in range(vc.num_hidden_layers):
            vp = f"vit.layers.{v_idx}"
            weights[f"{vp}.input_layernorm.weight"] = rand_norm(vc.hidden_size)
            weights[f"{vp}.input_layernorm.bias"] = randn((vc.hidden_size,), 0.02)
            weights[f"{vp}.post_attention_layernorm.weight"] = rand_norm(vc.hidden_size)
            weights[f"{vp}.post_attention_layernorm.bias"] = randn(
                (vc.hidden_size,), 0.02
            )
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                weights[f"{vp}.self_attn.{proj}.weight"] = randn(
                    (vc.hidden_size, vc.hidden_size), 0.08
                )
                weights[f"{vp}.self_attn.{proj}.bias"] = randn((vc.hidden_size,), 0.02)
            weights[f"{vp}.mlp.dense_h_to_4h.weight"] = randn(
                (vc.intermediate_size, vc.hidden_size), 0.08
            )
            weights[f"{vp}.mlp.dense_h_to_4h.bias"] = randn(
                (vc.intermediate_size,), 0.02
            )
            weights[f"{vp}.mlp.dense_4h_to_h.weight"] = randn(
                (vc.hidden_size, vc.intermediate_size), 0.08
            )
            weights[f"{vp}.mlp.dense_4h_to_h.bias"] = randn((vc.hidden_size,), 0.02)
        weights["vit.perceive.norm.weight"] = rand_norm(vc.hidden_size)
        weights["vit.perceive.proj.0.weight"] = randn(
            (
                merge_hidden,
                vc.hidden_size,
                vc.spatial_merge_size,
                vc.spatial_merge_size,
            ),
            0.05,
        )
        weights["vit.perceive.proj.0.bias"] = randn((merge_hidden,), 0.02)
        weights["vit.perceive.proj.2.weight"] = randn(
            (vc.out_hidden_size, merge_hidden, 1, 1), 0.05
        )
        weights["vit.perceive.proj.2.bias"] = randn((vc.out_hidden_size,), 0.02)
        weights["vit.perceive.image_newline"] = randn((vc.out_hidden_size,), 0.05)

    return weights


def _torch_reference_forward(
    cfg: ModelConfig, raw_weights: dict, input_ids_np: np.ndarray
):
    """Faithful PyTorch reference matching ManaEstras/transformers@aac86b46 modeling_hy_v4_flash.py."""
    import torch
    import torch.nn.functional as F

    tc = cfg.text_config
    w = {
        k: torch.from_numpy(
            np.asarray(
                v.astype(mx.float32) if mx.issubdtype(v.dtype, mx.floating) else v
            )
        )
        for k, v in raw_weights.items()
    }
    input_ids = torch.from_numpy(input_ids_np.astype(np.int64))
    B, L = input_ids.shape
    eps = tc.rms_norm_eps

    def rms_norm(x, weight, norm_eps=eps):
        in_dtype = x.dtype
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + norm_eps)
        return (weight * out.to(in_dtype)) if weight is not None else out.to(in_dtype)

    def rotate_half(x):
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)

    def apply_rope(x, cos, sin, unsqueeze_dim):
        c = cos.unsqueeze(unsqueeze_dim)[..., : cos.shape[-1] // 2].repeat_interleave(
            2, dim=-1
        )
        s = sin.unsqueeze(unsqueeze_dim)[..., : sin.shape[-1] // 2].repeat_interleave(
            2, dim=-1
        )
        return ((x.float() * c) + (rotate_half(x).float() * s)).to(x.dtype)

    def build_rope(layer_type):
        rp = tc.rope_parameters[layer_type]
        dim = (
            tc.swa_qk_rope_head_dim
            if layer_type == "sliding_attention"
            else tc.qk_rope_head_dim
        )
        inv_freq = 1.0 / (
            float(rp["rope_theta"])
            ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        )
        pos = torch.arange(L, dtype=torch.long).view(1, 1, L).expand(3, B, L)
        freqs = pos[..., None].float() * inv_freq
        cos, sin = freqs.cos(), freqs.sin()
        mrope_section = rp["mrope_section"]
        cos_thw, sin_thw = cos[0].clone(), sin[0].clone()
        for dim_i, offset in enumerate((1, 2), start=1):
            idx = slice(offset, mrope_section[dim_i] * 3, 3)
            cos_thw[..., idx] = cos[dim_i, ..., idx]
            sin_thw[..., idx] = sin[dim_i, ..., idx]
        return torch.cat((cos_thw, cos_thw), dim=-1), torch.cat(
            (sin_thw, sin_thw), dim=-1
        )

    rope_map = {
        "deepseek_sparse_attention": build_rope("deepseek_sparse_attention"),
        "sliding_attention": build_rope("sliding_attention"),
    }

    # Build PLE shifted n-grams and mask
    pad_id = tc.engram_pad_id
    shifted = [input_ids]
    for offset in range(1, tc.engram_max_ngram_size):
        prev = F.pad(input_ids, (offset, 0), value=pad_id)[:, :L]
        shifted.append(prev)
    ple_input_ids = torch.stack(shifted, dim=-1)
    ple_mask = (
        (input_ids != cfg.image_token_id)
        & (input_ids != cfg.video_token_id)
        & (input_ids != pad_id)
    )

    h = F.embedding(input_ids, w["model.embed_tokens.weight"])
    h = h.unsqueeze(2).expand(-1, -1, tc.hc_mult, -1).contiguous()
    torch_rms_eps = torch.finfo(torch.float32).eps

    for idx in range(tc.num_hidden_layers):
        p = f"model.layers.{idx}"
        if tc.has_engram_layer(idx):
            ep = f"{p}.engram_layer"
            lookup = w[f"{ep}.lookup_table"]
            table_size = lookup.shape[0]
            comp = lookup[ple_input_ids.clamp(0, table_size - 1)]
            comp = torch.where(ple_input_ids < table_size, comp, lookup[pad_id])
            comp_vocab = int(lookup.max().item()) + 1
            half_bound = max(1, np.iinfo(np.int64).max // comp_vocab // 2)
            gen = np.random.default_rng(tc.engram_seed + 10007 * (idx + 1))
            mults = torch.tensor(
                (
                    gen.integers(
                        0, half_bound, size=tc.engram_max_ngram_size, dtype=np.int64
                    )
                    * 2
                    + 1
                ).tolist(),
                dtype=torch.int64,
            )
            sizes = [
                s
                for order in tc.engram_layer_head_vocab_sizes[str(idx + 1)]
                for s in order
            ]
            offsets = torch.tensor([0] + sizes[:-1], dtype=torch.int64).cumsum(0)
            mixed = comp.long() * mults
            hids = []
            for order in range(2, tc.engram_max_ngram_size + 1):
                mix = mixed[..., 0]
                for off in range(1, order):
                    mix = torch.bitwise_xor(mix, mixed[..., off])
                st = (order - 2) * tc.engram_n_head_per_ngram
                mod = torch.tensor(
                    sizes[st : st + tc.engram_n_head_per_ngram], dtype=torch.int64
                )
                hids.append(mix.unsqueeze(-1) % mod)
            hash_ids = torch.cat(hids, dim=-1)
            emb = F.embedding(
                hash_ids + offsets, w[f"{ep}.multi_head_embedding.embedding.weight"]
            ).to(h.dtype)
            # Dynamic FP8 E4M3 round-trip
            info = torch.finfo(torch.float8_e4m3fn)
            sc = emb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / info.max
            emb = (emb / sc).clamp(-info.max, info.max).to(torch.float8_e4m3fn).to(
                emb.dtype
            ) * sc
            emb = torch.stack(
                [
                    F.rms_norm(
                        emb[:, :, hi],
                        (emb.shape[-1],),
                        w[f"{ep}.lookup_per_head_norms.{hi}.weight"],
                        torch_rms_eps,
                    )
                    for hi in range(len(sizes))
                ],
                dim=2,
            ).flatten(start_dim=-2)

            gates = []
            for c in range(tc.hc_mult):
                k_c = F.rms_norm(
                    F.linear(
                        emb,
                        w[f"{ep}.key_projs.{c}.weight"],
                        w[f"{ep}.key_projs.{c}.bias"],
                    ),
                    (tc.hidden_size,),
                    w[f"{ep}.norm_key.{c}.weight"],
                    torch_rms_eps,
                )
                q_c = F.rms_norm(
                    h[:, :, c],
                    (tc.hidden_size,),
                    w[f"{ep}.norm_query.{c}.weight"],
                    torch_rms_eps,
                )
                g_c = (k_c * q_c).sum(dim=-1) * (tc.hidden_size**-0.5)
                g_c = g_c.abs().clamp_min(1e-6).sqrt() * g_c.sign()
                gates.append(g_c.sigmoid())
            gates = torch.stack(gates, dim=2).unsqueeze(-1)
            val = F.linear(
                emb, w[f"{ep}.value_proj.weight"], w[f"{ep}.value_proj.bias"]
            )
            main_sig = w[f"{ep}.unified_pre_gamma"] * F.rms_norm(
                val, (tc.hidden_size,), None, torch_rms_eps
            )
            branch = torch.stack(
                [
                    w[f"{ep}.unified_per_hc_scales.{c}"] * main_sig
                    for c in range(tc.hc_mult)
                ],
                dim=2,
            )
            engram_out = (gates * main_sig.unsqueeze(2) + branch).masked_fill(
                ~ple_mask[:, :, None, None], 0.0
            )
            h = h + engram_out.to(h.dtype)

        # Attention HC
        res = h
        flat = h.flatten(2).float()
        mixes = F.linear(
            flat, w[f"{p}.hc_attn_layer.hc_pre.hc_fn"].float()
        ) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + eps)
        pre_l, post_l = mixes.split(tc.hc_mult, dim=-1)
        pre_b, post_b = (
            w[f"{p}.hc_attn_layer.hc_pre.hc_base"].float().split(tc.hc_mult, dim=-1)
        )
        pre_s, post_s = w[f"{p}.hc_attn_layer.hc_pre.hc_scale"].float().unbind(0)
        pre = torch.sigmoid(pre_l * pre_s + pre_b) + tc.hc_eps
        post = tc.hc_magnitude * torch.sigmoid(post_l * post_s + post_b) + tc.hc_eps
        x = (pre.unsqueeze(-1) * h.float()).sum(dim=2).to(h.dtype)
        x = rms_norm(x, w[f"{p}.input_layernorm.weight"])

        # Attention
        ap = f"{p}.self_attn"
        is_swa = tc.is_sliding_layer(idx)
        lt = "sliding_attention" if is_swa else "deepseek_sparse_attention"
        cos, sin = rope_map[lt]
        H = tc.layer_num_attention_heads(idx)
        dn = tc.layer_qk_nope_head_dim(idx)
        dr = tc.layer_qk_rope_head_dim(idx)
        dv = tc.layer_v_head_dim(idx)
        gate_states = F.linear(x, w[f"{ap}.linear_gate.weight"]).view(B, L, H, dv)
        qr = rms_norm(
            F.linear(x, w[f"{ap}.q_a_proj.weight"]), w[f"{ap}.q_a_layernorm.weight"]
        )
        q = (
            F.linear(qr, w[f"{ap}.q_b_proj.weight"])
            .view(B, L, H, dn + dr)
            .transpose(1, 2)
        )
        q_nope, q_rot = q.split([dn, dr], dim=-1)
        ckv = F.linear(x, w[f"{ap}.kv_a_proj_with_mqa.weight"])
        kv_pass, k_rot = ckv.split([tc.kv_lora_rank, dr], dim=-1)
        kv_pass = rms_norm(kv_pass, w[f"{ap}.kv_a_layernorm.weight"]).view(
            B, 1, L, tc.kv_lora_rank
        )
        k_rot = k_rot.view(B, 1, L, dr)
        q_rot = apply_rope(q_rot, cos, sin, unsqueeze_dim=1)
        k_rot = apply_rope(k_rot, cos, sin, unsqueeze_dim=1)
        kv_exp = (
            F.linear(kv_pass, w[f"{ap}.kv_b_proj.weight"])
            .view(B, L, H, dn + dv)
            .transpose(1, 2)
        )
        k_nope, v_states = kv_exp.split([dn, dv], dim=-1)
        q_states = torch.cat([q_nope, q_rot], dim=-1)
        k_states = torch.cat([k_nope, k_rot.expand(-1, H, -1, -1)], dim=-1)

        q_pos = torch.arange(L)[:, None]
        k_pos = torch.arange(L)[None, :]
        if is_swa:
            allowed = (k_pos <= q_pos) & (q_pos < k_pos + tc.sliding_window)
            attn_mask = torch.where(allowed, 0.0, float("-inf"))[None, None]
        else:
            ip = f"{ap}.compressed_indexer"
            idim = tc.indexer_head_dim
            ih = tc.indexer_num_heads
            g = tc.compress_ratio
            qi = F.linear(qr, w[f"{ip}.query_projection.weight"]).view(B, L, ih, idim)
            qi_p, qi_r = qi.split([idim - dr, dr], dim=-1)
            qi = torch.cat([qi_p, apply_rope(qi_r, cos, sin, unsqueeze_dim=2)], dim=-1)
            tk = rms_norm(
                F.linear(x, w[f"{ip}.token_key_projection.weight"]),
                w[f"{ip}.token_key_norm.weight"],
            )
            n_complete = L // g
            if n_complete > 0:
                gk = tk[:, : n_complete * g].view(B, n_complete, g, idim).float()
                vals = F.linear(gk, w[f"{ip}.key_value_projection.weight"].float())
                gs = (
                    F.linear(gk, w[f"{ip}.key_gate_projection.weight"].float())
                    + w[f"{ip}.intra_group_ape"].float()
                )
                pooled = rms_norm(
                    (vals * gs.softmax(dim=2)).sum(dim=2), w[f"{ip}.key_norm.weight"]
                ).to(tk.dtype)
                kp, kr = pooled.unsqueeze(2).split([idim - dr, dr], dim=-1)
                kg = torch.cat(
                    [
                        kp,
                        apply_rope(
                            kr,
                            cos[:, 0 : n_complete * g : g],
                            sin[:, 0 : n_complete * g : g],
                            unsqueeze_dim=2,
                        ),
                    ],
                    dim=-1,
                ).squeeze(2)
                sc = F.relu(torch.einsum("bqhd,bgd->bqhg", qi.float(), kg.float()))
                hw = (
                    F.linear(x, w[f"{ip}.head_weight_projection.weight"]).float()
                    * (ih**-0.5)
                    * (idim**-0.5)
                )
                gscores = torch.matmul(hw.unsqueeze(-2), sc).squeeze(-2)
                own_g = q_pos // g
                g_idx = torch.arange(n_complete)[None, :]
                gscores = gscores.masked_fill(g_idx >= own_g, float("-inf"))
                prior_budget = (tc.indexer_topk - g) // g
                allowed = torch.zeros(B, L, L, dtype=torch.bool)
                for b in range(B):
                    for qi_pos in range(L):
                        og = qi_pos // g
                        allowed[b, qi_pos, og * g : qi_pos + 1] = True
                        if og > 0 and prior_budget > 0:
                            k_take = min(prior_budget, og)
                            topg = torch.topk(gscores[b, qi_pos, :og], k=k_take).indices
                            for tg in topg.tolist():
                                allowed[b, qi_pos, tg * g : (tg + 1) * g] = True
            else:
                allowed = (k_pos <= q_pos)[None].expand(B, -1, -1)
            attn_mask = torch.where(allowed[:, None], 0.0, float("-inf"))

        scores = (
            torch.matmul(q_states, k_states.transpose(2, 3)) * ((dn + dr) ** -0.5)
            + attn_mask
        )
        sinks = w[f"{ap}.learnable_sink_param"].view(1, H, 1, 1).expand(B, H, L, 1)
        scores = torch.cat([scores, sinks], dim=-1)
        scores = scores - scores.max(dim=-1, keepdim=True).values
        probs = F.softmax(scores, dim=-1)[..., :-1]
        attn_out = torch.matmul(probs, v_states).transpose(1, 2).contiguous()
        attn_out = (attn_out * torch.sigmoid(gate_states)).reshape(B, L, -1)
        attn_out = rms_norm(
            F.linear(attn_out, w[f"{ap}.o_proj.weight"]),
            w[f"{ap}.post_proj_norm.weight"],
        )
        h = (post.unsqueeze(-1) * attn_out.float().unsqueeze(-2) + res.float()).to(
            h.dtype
        )

        # MLP HC
        res = h
        flat = h.flatten(2).float()
        mixes = F.linear(
            flat, w[f"{p}.hc_mlp_layer.hc_pre.hc_fn"].float()
        ) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + eps)
        pre_l, post_l = mixes.split(tc.hc_mult, dim=-1)
        pre_b, post_b = (
            w[f"{p}.hc_mlp_layer.hc_pre.hc_base"].float().split(tc.hc_mult, dim=-1)
        )
        pre_s, post_s = w[f"{p}.hc_mlp_layer.hc_pre.hc_scale"].float().unbind(0)
        pre = torch.sigmoid(pre_l * pre_s + pre_b) + tc.hc_eps
        post = tc.hc_magnitude * torch.sigmoid(post_l * post_s + post_b) + tc.hc_eps
        x = (pre.unsqueeze(-1) * h.float()).sum(dim=2).to(h.dtype)
        x = rms_norm(x, w[f"{p}.post_attention_layernorm.weight"])

        mp = f"{p}.mlp"
        if tc.is_sparse_mlp(idx):
            x_flat = x.view(-1, tc.hidden_size)
            rlogits = F.linear(x_flat.float(), w[f"{mp}.gate.weight"].float())
            rscores = rlogits.sigmoid()
            rchoice = rscores + w[f"{mp}.gate.e_score_correction_bias"].float()
            topk_idx = torch.topk(
                rchoice, k=tc.num_experts_per_tok, dim=-1, sorted=False
            ).indices
            topk_w = rscores.gather(1, topk_idx)
            if tc.norm_topk_prob:
                topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)
            topk_w = topk_w * tc.routed_scaling_factor

            rin = F.linear(x_flat, w[f"{mp}.routed_expert_down_proj.weight"])
            rout = torch.zeros_like(rin)
            for t in range(x_flat.shape[0]):
                for ki in range(tc.num_experts_per_tok):
                    ei = int(topk_idx[t, ki].item())
                    gu = F.linear(rin[t : t + 1], w[f"{mp}.experts.gate_up_proj"][ei])
                    gt, up = gu.chunk(2, dim=-1)
                    gt = gt.clamp(max=tc.swiglu_limit)
                    up = up.clamp(-tc.swiglu_limit, tc.swiglu_limit)
                    eo = F.linear(F.silu(gt) * up, w[f"{mp}.experts.down_proj"][ei])
                    rout[t] += (eo.squeeze(0) * topk_w[t, ki]).to(rout.dtype)
            rout = F.linear(rout, w[f"{mp}.routed_expert_up_proj.weight"])
            shared = F.linear(
                F.silu(F.linear(x_flat, w[f"{mp}.shared_experts.gate_proj.weight"]))
                * F.linear(x_flat, w[f"{mp}.shared_experts.up_proj.weight"]),
                w[f"{mp}.shared_experts.down_proj.weight"],
            )
            mlp_out = rms_norm(
                rout + shared, w[f"{mp}.combine_output_norm.weight"]
            ).view(B, L, tc.hidden_size)
        else:
            mlp_out = F.linear(
                F.silu(F.linear(x, w[f"{mp}.gate_proj.weight"]))
                * F.linear(x, w[f"{mp}.up_proj.weight"]),
                w[f"{mp}.down_proj.weight"],
            )
            mlp_out = rms_norm(mlp_out, w[f"{mp}.post_fc2_norm.weight"])

        h = (post.unsqueeze(-1) * mlp_out.float().unsqueeze(-2) + res.float()).to(
            h.dtype
        )

    # HC head + final norm + fp32 lm_head
    flat = h.flatten(2).float()
    mixes = F.linear(flat, w["model.hc_head.hc_head_fn"].float()) * torch.rsqrt(
        flat.square().mean(-1, keepdim=True) + eps
    )
    pre = (
        torch.sigmoid(
            mixes * w["model.hc_head.hc_head_scale"].float()
            + w["model.hc_head.hc_head_base"].float()
        )
        + tc.hc_eps
    )
    out = (pre.unsqueeze(-1) * h.float()).sum(dim=2).to(h.dtype)
    out = rms_norm(out, w["model.norm.weight"])
    logits = F.linear(out.float(), w["lm_head.weight"].float())
    return logits.detach().numpy()


def test_config_and_cache_contract():
    cfg_dict = _tiny_config_dict()
    cfg = ModelConfig.from_dict(cfg_dict)
    assert cfg.model_type == "hy_v4_flash"
    assert cfg.thinking_start_token == "<think:opensource>"
    assert cfg.thinking_end_token == "</think:opensource>"
    assert cfg.skip_vision is False
    assert isinstance(cfg.text_config, TextConfig)
    assert isinstance(cfg.vision_config, VisionConfig)
    assert cfg.text_config.layer_num_attention_heads(0) == 4
    assert cfg.text_config.layer_num_attention_heads(1) == 8
    assert (
        cfg.text_config.rope_parameters["deepseek_sparse_attention"]["rope_theta"]
        == 10000000.0
    )
    assert cfg.text_config.rope_parameters["sliding_attention"]["rope_theta"] == 10000.0
    assert cfg.text_config.swiglu_limit == 10.0
    assert cfg.text_config.routed_expert_hidden_size == 32

    model = Model(cfg)
    assert model.vision_tower is not None
    caches = model.make_cache()
    assert len(caches) == 4
    assert isinstance(caches[0], HyV4FlashSparseCache)
    assert isinstance(caches[0], CacheList)
    assert isinstance(caches[0][1], CompressedIndexerCache)
    assert isinstance(caches[0].engram_history, EngramHistoryCache)
    assert isinstance(caches[1], HyV4FlashRotatingKVCache)
    assert isinstance(caches[1], RotatingKVCache)
    assert caches[1].max_size == 8
    assert isinstance(caches[2], HyV4FlashRotatingKVCache)
    assert isinstance(caches[3], HyV4FlashSparseCache)
    for c in caches:
        assert c.is_trimmable() is False

    # Vision input rejection in text-only mode (skip_vision=True or vision_config=None).
    text_only_model = Model(ModelConfig.from_dict(_tiny_config_dict(skip_vision=True)))
    assert text_only_model.vision_tower is None
    with pytest.raises(NotImplementedError, match="text-only"):
        text_only_model(mx.array([[1, 2, 3]]), pixel_values=mx.zeros((1, 3, 16, 16)))
    with pytest.raises(NotImplementedError, match="text-only"):
        text_only_model.get_input_embeddings(
            mx.array([[1, 2, 3]]), pixel_values_videos=mx.zeros((1, 3, 16, 16))
        )


def test_pytorch_prefill_and_cached_decode_parity():
    pytest.importorskip("torch")

    cfg = ModelConfig.from_dict(_tiny_config_dict())
    raw_weights = _make_random_raw_weights(cfg, seed=7)

    model = Model(cfg)
    sanitized = model.sanitize(raw_weights)
    model.load_weights(list(sanitized.items()), strict=True)
    mx.eval(model.parameters())

    # 13 tokens crossing 4-token IndexPool boundaries (groups 0, 1, 2 + partial 3),
    # sliding window=8, plus pad (60), image (58), video (59) and out-of-table (63) tokens.
    tokens = np.array(
        [[5, 11, 22, 60, 7, 58, 19, 63, 3, 14, 59, 27, 41]], dtype=np.int32
    )
    ref_logits = _torch_reference_forward(cfg, raw_weights, tokens)

    # 1. Full 13-token prefill parity
    mlx_prefill = model(mx.array(tokens)).logits
    mx.eval(mlx_prefill)
    mlx_prefill_np = np.asarray(mlx_prefill.astype(mx.float32))
    prefill_diff = float(np.max(np.abs(mlx_prefill_np - ref_logits)))
    assert prefill_diff < 1e-4, f"Prefill max_abs_diff={prefill_diff}"

    # 2. Cached decode: prefill 9 tokens + 4 single-token decode steps (crosses group boundary at 11->12!)
    cache = model.make_cache()
    out_p = model(mx.array(tokens[:, :9]), cache=cache).logits
    decode_logits = [out_p]
    for step in range(9, 13):
        out_s = model(mx.array(tokens[:, step : step + 1]), cache=cache).logits
        decode_logits.append(out_s)
    mlx_decode = mx.concatenate(decode_logits, axis=1)
    mx.eval(mlx_decode)
    mlx_decode_np = np.asarray(mlx_decode.astype(mx.float32))

    decode_vs_prefill_diff = float(np.max(np.abs(mlx_decode_np - mlx_prefill_np)))
    decode_vs_ref_diff = float(np.max(np.abs(mlx_decode_np - ref_logits)))
    assert (
        decode_vs_prefill_diff < 1e-4
    ), f"Decode vs prefill diff={decode_vs_prefill_diff}"
    assert decode_vs_ref_diff < 1e-4, f"Decode vs PyTorch ref diff={decode_vs_ref_diff}"

    # 3. Chunked prefill (5 + 4 + 4 = 13) parity
    chunk_cache = model.make_cache()
    chunks = [
        model(mx.array(tokens[:, 0:5]), cache=chunk_cache).logits,
        model(mx.array(tokens[:, 5:9]), cache=chunk_cache).logits,
        model(mx.array(tokens[:, 9:13]), cache=chunk_cache).logits,
    ]
    mlx_chunked = mx.concatenate(chunks, axis=1)
    mx.eval(mlx_chunked)
    chunk_diff = float(
        np.max(np.abs(np.asarray(mlx_chunked.astype(mx.float32)) - mlx_prefill_np))
    )
    assert chunk_diff < 1e-4, f"Chunked prefill diff={chunk_diff}"


def test_verbatim_manaestras_transformers_parity():
    """Verify exact numerical parity against verbatim ManaEstras/transformers modeling_hy_v4_flash.py when available."""
    torch = pytest.importorskip("torch")
    ref_dir_env = os.environ.get("HY41_REF_DIR")
    if ref_dir_env and Path(ref_dir_env).is_dir():
        ref_dir = Path(ref_dir_env)
        pkg_name = "transformers.models.hy_v4_flash"
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(ref_dir)]
            sys.modules[pkg_name] = pkg
        for mod in ("configuration_hy_v4_flash", "modeling_hy_v4_flash"):
            full = f"{pkg_name}.{mod}"
            if full not in sys.modules:
                spec = importlib.util.spec_from_file_location(
                    full, ref_dir / f"{mod}.py"
                )
                module = importlib.util.module_from_spec(spec)
                sys.modules[full] = module
                spec.loader.exec_module(module)

    try:
        from transformers.models.hy_v4_flash.configuration_hy_v4_flash import (
            HYV4FlashTextConfig,
        )
        from transformers.models.hy_v4_flash.modeling_hy_v4_flash import (
            HYV4FlashTextModel,
        )
    except ImportError:
        pytest.skip(
            "transformers.models.hy_v4_flash not installed and HY41_REF_DIR not set"
        )

    cfg = ModelConfig.from_dict(_tiny_config_dict())
    raw_weights = _make_random_raw_weights(cfg, seed=19)
    tc = cfg.text_config

    hf_cfg = HYV4FlashTextConfig(
        vocab_size=tc.vocab_size,
        hidden_size=tc.hidden_size,
        intermediate_size=tc.intermediate_size,
        moe_intermediate_size=tc.moe_intermediate_size,
        routed_expert_hidden_size=tc.routed_expert_hidden_size,
        num_hidden_layers=tc.num_hidden_layers,
        num_attention_heads=tc.num_attention_heads,
        swa_num_attention_heads=tc.swa_num_attention_heads,
        layer_types=list(tc.layer_types),
        mlp_layer_types=list(tc.mlp_layer_types),
        n_routed_experts=tc.n_routed_experts,
        n_shared_experts=tc.n_shared_experts,
        num_experts_per_tok=tc.num_experts_per_tok,
        routed_scaling_factor=tc.routed_scaling_factor,
        norm_topk_prob=tc.norm_topk_prob,
        n_group=tc.n_group,
        topk_group=tc.topk_group,
        swiglu_limit=tc.swiglu_limit,
        q_lora_rank=tc.q_lora_rank,
        kv_lora_rank=tc.kv_lora_rank,
        qk_nope_head_dim=tc.qk_nope_head_dim,
        qk_rope_head_dim=tc.qk_rope_head_dim,
        v_head_dim=tc.v_head_dim,
        sliding_window=tc.sliding_window,
        max_position_embeddings=tc.max_position_embeddings,
        rms_norm_eps=tc.rms_norm_eps,
        rope_parameters=tc.rope_parameters,
        hc_mult=tc.hc_mult,
        hc_eps=tc.hc_eps,
        hc_magnitude=tc.hc_magnitude,
        index_head_dim=tc.index_head_dim,
        index_n_heads=tc.index_n_heads,
        index_topk=tc.index_topk,
        compressed_indexer_compress_ratio=tc.compress_ratio,
        engram_layer_ids=list(tc.engram_layer_ids),
        engram_max_ngram_size=tc.engram_max_ngram_size,
        engram_n_embed_per_ngram=tc.engram_n_embed_per_ngram,
        engram_n_head_per_ngram=tc.engram_n_head_per_ngram,
        engram_pad_id=tc.engram_pad_id,
        engram_seed=tc.engram_seed,
        engram_lookup_table_size=tc.engram_lookup_table_size,
        engram_layer_head_vocab_sizes=tc.engram_layer_head_vocab_sizes,
        pad_token_id=tc.pad_token_id,
        bos_token_id=tc.bos_token_id,
        eos_token_id=tc.eos_token_id,
    )
    hf_cfg._attn_implementation = "eager"
    hf_model = HYV4FlashTextModel(hf_cfg).eval()

    # Map raw HF checkpoint keys -> transformers HYV4FlashTextModel state_dict keys
    renames = [
        (".self_attn.learnable_sink_param", ".self_attn.sinks"),
        (".self_attn.linear_gate.weight", ".self_attn.gate_proj.weight"),
        (".self_attn.post_proj_norm.weight", ".post_self_attn_layernorm.weight"),
        (".mlp.post_fc2_norm.weight", ".post_mlp_layernorm.weight"),
        (".mlp.routed_expert_down_proj.weight", ".mlp.pre_expert_proj.weight"),
        (".mlp.routed_expert_up_proj.weight", ".mlp.post_expert_proj.weight"),
        (".mlp.combine_output_norm.weight", ".mlp.post_experts_norm.weight"),
        (
            ".self_attn.compressed_indexer.query_projection.weight",
            ".self_attn.indexer.wq_b.weight",
        ),
        (
            ".self_attn.compressed_indexer.head_weight_projection.weight",
            ".self_attn.indexer.selector.weights_proj.weight",
        ),
        (
            ".self_attn.compressed_indexer.token_key_projection.weight",
            ".self_attn.indexer.wk.weight",
        ),
        (
            ".self_attn.compressed_indexer.token_key_norm.weight",
            ".self_attn.indexer.k_norm.weight",
        ),
        (
            ".self_attn.compressed_indexer.intra_group_ape",
            ".self_attn.indexer.key_compressor.position_bias",
        ),
        (
            ".self_attn.compressed_indexer.key_gate_projection.weight",
            ".self_attn.indexer.key_compressor.gate_proj.weight",
        ),
        (
            ".self_attn.compressed_indexer.key_value_projection.weight",
            ".self_attn.indexer.key_compressor.value_proj.weight",
        ),
        (
            ".self_attn.compressed_indexer.key_norm.weight",
            ".self_attn.indexer.key_compressor.norm.weight",
        ),
        (".hc_attn_layer.hc_pre.hc_fn", ".attn_hc.fn"),
        (".hc_attn_layer.hc_pre.hc_base", ".attn_hc.base"),
        (".hc_attn_layer.hc_pre.hc_scale", ".attn_hc.scale"),
        (".hc_mlp_layer.hc_pre.hc_fn", ".ffn_hc.fn"),
        (".hc_mlp_layer.hc_pre.hc_base", ".ffn_hc.base"),
        (".hc_mlp_layer.hc_pre.hc_scale", ".ffn_hc.scale"),
        ("hc_head.hc_head_fn", "hc_head.hc_fn"),
        ("hc_head.hc_head_base", "hc_head.hc_base"),
        ("hc_head.hc_head_scale", "hc_head.hc_scale"),
    ]
    sd = {}
    for k, v in raw_weights.items():
        if k == "lm_head.weight" or k.startswith("vit."):
            continue
        nk = k.removeprefix("model.")
        for src, dst in renames:
            nk = nk.replace(src, dst)
        sd[nk] = torch.from_numpy(
            np.asarray(
                v.astype(mx.float32) if mx.issubdtype(v.dtype, mx.floating) else v
            )
        )
    missing, unexpected = hf_model.load_state_dict(sd, strict=False)
    assert not unexpected, f"Unexpected keys: {unexpected}"
    assert not missing, f"Missing keys: {missing}"
    # Refresh non-persistent hash_multipliers from loaded lookup_table (as HF post-load does)
    for layer in hf_model.layers:
        if layer.engram_layer is not None:
            comp_v = int(layer.engram_layer.lookup_table.max()) + 1
            layer.engram_layer.hash_multipliers.copy_(
                layer.engram_layer.draw_hash_multipliers(comp_v)
            )

    mlx_model = Model(cfg)
    mlx_model.load_weights(list(mlx_model.sanitize(raw_weights).items()), strict=True)
    mx.eval(mlx_model.parameters())

    tokens = np.array(
        [[5, 11, 22, 60, 7, 13, 19, 63, 3, 14, 21, 27, 41]], dtype=np.int32
    )
    lm_head_w = torch.from_numpy(
        np.asarray(raw_weights["lm_head.weight"].astype(mx.float32))
    )
    with torch.no_grad():
        hf_hidden = hf_model(
            input_ids=torch.from_numpy(tokens.astype(np.int64))
        ).last_hidden_state
        hf_logits = torch.nn.functional.linear(hf_hidden.float(), lm_head_w).numpy()

    mlx_logits = np.asarray(mlx_model(mx.array(tokens)).logits.astype(mx.float32))
    diff = float(np.max(np.abs(mlx_logits - hf_logits)))
    assert diff < 1e-4, f"Verbatim ManaEstras HF parity diff={diff}"


def test_offloaded_engram_bf16_and_q4_bit_parity(tmp_path):
    rng = np.random.default_rng(42)
    rows, dims = 88, 64
    prefix = "language_model.model.layers.1.engram_layer.multi_head_embedding.embedding"
    raw_key = "model.layers.1.engram_layer.multi_head_embedding.embedding"
    indices = mx.array([[0, 17, 42, 87, 17, 3], [5, 87, 0, 19, 19, 64]], dtype=mx.int64)

    # 1. BF16: resident vs memmap vs F_NOCACHE pread -> exact bit parity (max_abs_diff == 0.0)
    bf16_dir = tmp_path / "bf16_engram"
    bf16_dir.mkdir()
    bf16_table = mx.array(rng.standard_normal((rows, dims)).astype(np.float32)).astype(
        mx.bfloat16
    )
    mx.save_safetensors(
        str(bf16_dir / "model.safetensors"), {f"{raw_key}.weight": bf16_table}
    )

    resident = nn.Embedding(rows, dims)
    resident.weight = bf16_table
    memmap_emb = HYV4FlashOffloadedEngramEmbedding(
        bf16_dir, prefix, resident, use_pread_nocache=False
    )
    pread_emb = HYV4FlashOffloadedEngramEmbedding(
        bf16_dir, prefix, resident, use_pread_nocache=True
    )
    try:
        out_res = resident(indices)
        out_mmap = memmap_emb(indices)
        out_pread = pread_emb(indices)
        mx.eval(out_res, out_mmap, out_pread)
        assert (
            float(
                mx.max(
                    mx.abs(out_res.astype(mx.float32) - out_mmap.astype(mx.float32))
                ).item()
            )
            == 0.0
        )
        assert (
            float(
                mx.max(
                    mx.abs(out_res.astype(mx.float32) - out_pread.astype(mx.float32))
                ).item()
            )
            == 0.0
        )
        # Also verify contiguous slice read on pread backend
        slice_mmap = memmap_emb._read_rows(slice(5, 25))["weight"]
        slice_pread = pread_emb._read_rows(slice(5, 25))["weight"]
        mx.eval(slice_mmap, slice_pread)
        assert (
            float(
                mx.max(
                    mx.abs(
                        slice_mmap.astype(mx.float32) - slice_pread.astype(mx.float32)
                    )
                ).item()
            )
            == 0.0
        )
    finally:
        pread_emb.close()

    # 2. Q4@32 affine: resident QuantizedEngramEmbedding vs memmap vs F_NOCACHE pread -> exact bit parity
    q4_dir = tmp_path / "q4_engram"
    q4_dir.mkdir()
    q_weight, q_scales, q_biases = mx.quantize(
        bf16_table, group_size=32, bits=4, mode="affine"
    )
    mx.eval(q_weight, q_scales, q_biases)
    mx.save_safetensors(
        str(q4_dir / "model-00001-of-00001.safetensors"),
        {
            f"{raw_key}.weight": q_weight,
            f"{raw_key}.scales": q_scales,
            f"{raw_key}.biases": q_biases,
        },
    )
    (q4_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {
                    f"{raw_key}.weight": "model-00001-of-00001.safetensors",
                    f"{raw_key}.scales": "model-00001-of-00001.safetensors",
                    f"{raw_key}.biases": "model-00001-of-00001.safetensors",
                },
            }
        )
    )

    q_resident = QuantizedEngramEmbedding(
        rows, dims, group_size=32, bits=4, scale_dtype=q_scales.dtype, mode="affine"
    )
    q_resident.weight = q_weight
    q_resident.scales = q_scales
    q_resident.biases = q_biases

    q_mmap = HYV4FlashOffloadedEngramEmbedding(
        q4_dir, prefix, q_resident, use_pread_nocache=False
    )
    q_pread = HYV4FlashOffloadedEngramEmbedding(
        q4_dir, prefix, q_resident, use_pread_nocache=True
    )
    try:
        q_out_res = q_resident(indices)
        q_out_mmap = q_mmap(indices)
        q_out_pread = q_pread(indices)
        mx.eval(q_out_res, q_out_mmap, q_out_pread)
        assert (
            float(
                mx.max(
                    mx.abs(q_out_res.astype(mx.float32) - q_out_mmap.astype(mx.float32))
                ).item()
            )
            == 0.0
        )
        assert (
            float(
                mx.max(
                    mx.abs(
                        q_out_res.astype(mx.float32) - q_out_pread.astype(mx.float32)
                    )
                ).item()
            )
            == 0.0
        )
    finally:
        q_pread.close()


def test_sanitize_idempotency_and_smt_mixed_precision_load(tmp_path):
    cfg_dict = _tiny_config_dict(skip_vision=True, use_pread_nocache=True)
    cfg = ModelConfig.from_dict(cfg_dict)
    raw = _make_random_raw_weights(cfg, seed=99)

    # Add dfly draft weights and vit weights that must be cleanly dropped.
    raw["model.dfly_layers.0.input_layernorm.weight"] = mx.ones((64,))
    raw["model.dfly_layers.final_norm.weight"] = mx.ones((64,))
    raw["vit.embeddings.patch_embedding.weight"] = mx.zeros((32, 3, 16, 16))
    raw["vit.layers.0.self_attn.q_proj.weight"] = mx.zeros((32, 32))

    # 1. Verify sanitize drops dfly/vit and is idempotent on float weights.
    probe = Model(cfg)
    once = probe.sanitize(raw)
    assert not any("dfly_layers" in k for k in once)
    assert not any(k.startswith("vit.") for k in once)
    assert "language_model.model.layers.1.mlp.switch_mlp.gate_up_proj.weight" in once
    assert "language_model.model.layers.0.self_attn.embed_q.weight" in once
    assert "language_model.model.layers.0.self_attn.unembed_out.weight" in once
    twice = probe.sanitize(once)
    assert set(once.keys()) == set(twice.keys())
    for k in once:
        assert once[k].shape == twice[k].shape

    # 2. Build a mixed-precision smt-style quantized checkpoint on disk with exact
    #    bare rank-3 expert keys (NO `.weight` suffix on `experts.gate_up_proj` /
    #    `experts.down_proj`, matching Swift `smt quantize --verify` output):
    #    - experts.gate_up_proj -> mxfp4 (group_size=32, bits=4)
    #    - experts.down_proj -> affine Q8 (group_size=32, bits=8)
    #    - kv_b_proj -> affine Q4 (group_size=32, bits=4)
    #    - engram embedding -> affine Q4 (group_size=32, bits=4) offloaded via F_NOCACHE pread
    #    - o_proj / q_b_proj -> affine Q4 (group_size=32, bits=4)
    ckpt_weights = {}
    quant_cfg = {"group_size": 32, "bits": 4, "mode": "affine"}
    for k, v in raw.items():
        if k.endswith(".experts.gate_up_proj"):
            qw, qs = mx.quantize(
                v.astype(mx.bfloat16), group_size=32, bits=4, mode="mxfp4"
            )
            ckpt_weights[k] = qw
            ckpt_weights[f"{k}.scales"] = qs
            quant_cfg[k] = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
        elif k.endswith(".experts.down_proj"):
            qw, qs, qb = mx.quantize(
                v.astype(mx.bfloat16), group_size=32, bits=8, mode="affine"
            )
            ckpt_weights[k] = qw
            ckpt_weights[f"{k}.scales"] = qs
            ckpt_weights[f"{k}.biases"] = qb
            quant_cfg[k] = {"group_size": 32, "bits": 8, "mode": "affine"}
        elif k.endswith(".self_attn.kv_b_proj.weight"):
            stem = k[: -len(".weight")]
            qw, qs, qb = mx.quantize(
                v.astype(mx.bfloat16), group_size=32, bits=4, mode="affine"
            )
            ckpt_weights[f"{stem}.weight"] = qw
            ckpt_weights[f"{stem}.scales"] = qs
            ckpt_weights[f"{stem}.biases"] = qb
            quant_cfg[stem] = {"group_size": 32, "bits": 4, "mode": "affine"}
        elif k.endswith(".engram_layer.multi_head_embedding.embedding.weight"):
            stem = k[: -len(".weight")]
            qw, qs, qb = mx.quantize(
                v.astype(mx.bfloat16), group_size=32, bits=4, mode="affine"
            )
            ckpt_weights[f"{stem}.weight"] = qw
            ckpt_weights[f"{stem}.scales"] = qs
            ckpt_weights[f"{stem}.biases"] = qb
            quant_cfg[stem] = {"group_size": 32, "bits": 4, "mode": "affine"}
        elif k.endswith(".self_attn.o_proj.weight") or k.endswith(
            ".self_attn.q_b_proj.weight"
        ):
            stem = k[: -len(".weight")]
            qw, qs, qb = mx.quantize(
                v.astype(mx.bfloat16), group_size=32, bits=4, mode="affine"
            )
            ckpt_weights[f"{stem}.weight"] = qw
            ckpt_weights[f"{stem}.scales"] = qs
            ckpt_weights[f"{stem}.biases"] = qb
            quant_cfg[stem] = {"group_size": 32, "bits": 4, "mode": "affine"}
        else:
            ckpt_weights[k] = (
                v.astype(mx.bfloat16) if mx.issubdtype(v.dtype, mx.floating) else v
            )

    ckpt_dir = tmp_path / "smt_mixed_ckpt"
    ckpt_dir.mkdir()
    full_cfg = dict(cfg_dict)
    full_cfg["quantization"] = quant_cfg
    (ckpt_dir / "config.json").write_text(json.dumps(full_cfg))
    mx.save_safetensors(str(ckpt_dir / "model.safetensors"), ckpt_weights)

    loaded = load_model(ckpt_dir, strict=True)
    # Verify offloaded Engram with F_NOCACHE pread was installed automatically
    engram_emb = loaded.layers[1].engram_layer.multi_head_embedding.embedding
    assert isinstance(engram_emb, HYV4FlashOffloadedEngramEmbedding)
    assert engram_emb._use_pread_nocache is True
    # Verify mixed precision expert modes loaded via quantization_path_aliases
    assert loaded.layers[1].mlp.switch_mlp.gate_up_proj.mode == "mxfp4"
    assert loaded.layers[1].mlp.switch_mlp.down_proj.mode == "affine"
    assert loaded.layers[1].mlp.switch_mlp.down_proj.bits == 8
    # Verify embed_q and unembed_out stayed quantized (no BF16 residency fallback)
    assert isinstance(loaded.layers[0].self_attn.embed_q, QuantizedMultiLinear)
    assert isinstance(loaded.layers[0].self_attn.unembed_out, QuantizedMultiLinear)

    # Prefill + decode must produce finite logits with zero NaNs/Infs
    ids = mx.array([[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43]], dtype=mx.int32)
    cache = loaded.make_cache()
    prefill_logits = loaded(ids[:, :9], cache=cache).logits
    step_logits = loaded(ids[:, 9:10], cache=cache).logits
    mx.eval(prefill_logits, step_logits)
    assert prefill_logits.shape == (1, 9, 64)
    assert step_logits.shape == (1, 1, 64)
    assert bool(mx.all(mx.isfinite(prefill_logits)).item())
    assert bool(mx.all(mx.isfinite(step_logits)).item())
    engram_emb.close()


def test_hy4_tool_parser_and_registry():
    # 1. Registry matching on both literal tags and HY4.1-Flash chat_template.jinja format
    assert _infer_tool_parser("<tool_calls:opensource><tool_call:opensource>") == "hy4"
    jinja_snippet = (
        "{%- set HYTK = ':opensource' -%}"
        "{%- set toolcalls_begin_token = '<tool_calls{}>'.format(HYTK) -%}"
        "{%- set argkey_begin_token = '<arg_key{}>'.format(HYTK) -%}"
    )
    assert _infer_tool_parser(jinja_snippet) == "hy4"
    assert _infer_tool_parser(None, override="hy4") == "hy4"

    parser = load_tool_module("hy4")
    tools = [
        {
            "type": "function",
            "function": {
                "name": "search_docs",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "zip_code": {"type": "string"},
                        "limit": {"type": "integer"},
                        "filters": {"type": "object"},
                        "tags": {"type": "array"},
                        "include_archived": {"type": "boolean"},
                    },
                },
            },
        }
    ]

    # 2. Multi-arg with JSON values + string schema preservation + multi-call envelope
    output = (
        "Let me look those up.\n"
        "<tool_calls:opensource>"
        "<tool_call:opensource>search_docs"
        "<arg_key:opensource>query</arg_key:opensource>"
        "<arg_value:opensource>  exact whitespace\nline2  </arg_value:opensource>"
        "<arg_key:opensource>zip_code</arg_key:opensource>"
        "<arg_value:opensource>00123</arg_value:opensource>"
        "<arg_key:opensource>limit</arg_key:opensource>"
        "<arg_value:opensource>15</arg_value:opensource>"
        "<arg_key:opensource>filters</arg_key:opensource>"
        '<arg_value:opensource>{"lang": "en", "min_score": 0.75}</arg_value:opensource>'
        "<arg_key:opensource>tags</arg_key:opensource>"
        '<arg_value:opensource>["a", "b"]</arg_value:opensource>'
        "<arg_key:opensource>include_archived</arg_key:opensource>"
        "<arg_value:opensource>false</arg_value:opensource>"
        "</tool_call:opensource>"
        "<tool_call:opensource>get_status</tool_call:opensource>"
        "</tool_calls:opensource>"
    )
    result = process_tool_calls(output, parser, tools)
    assert result.errors == []
    assert result.remaining_text == "Let me look those up."
    assert len(result.calls) == 2

    first = result.calls[0]["function"]
    assert first["name"] == "search_docs"
    args = json.loads(first["arguments"])
    assert args == {
        "query": "  exact whitespace\nline2  ",
        "zip_code": "00123",
        "limit": 15,
        "filters": {"lang": "en", "min_score": 0.75},
        "tags": ["a", "b"],
        "include_archived": False,
    }

    second = result.calls[1]["function"]
    assert second["name"] == "get_status"
    assert json.loads(second["arguments"]) == {}


def test_apc_clone_and_disk_roundtrip_preserves_engram_and_partial_group(tmp_path):
    """Exact APC clone and disk round-trip must preserve EngramHistoryCache and partial 4-token group state."""
    for swa_pattern in ([0, 1, 1, 0], [1, 0, 1, 0]):
        cfg_dict = _tiny_config_dict()
        cfg_dict["text_config"]["swa_pattern"] = swa_pattern
        cfg_dict["text_config"]["layer_types"] = [
            "sliding_attention" if flag else "deepseek_sparse_attention"
            for flag in swa_pattern
        ]
        cfg = ModelConfig.from_dict(cfg_dict)
        raw = _make_random_raw_weights(cfg, seed=19)
        model = Model(cfg)
        model.load_weights(list(model.sanitize(raw).items()), strict=True)
        mx.eval(model.parameters())

        prefix_tokens = [
            1,
            8,
            15,
            22,
            29,
            36,
            43,
        ]  # 7 tokens -> 1 complete group + 3-token tail
        next_token = [50]

        # Uninterrupted reference: prefill 7 -> decode 1
        ref_cache = model.make_cache()
        model(mx.array([prefix_tokens], dtype=mx.int32), cache=ref_cache)

        # Clone via real APC clone entry point
        cloned_cache = apc._clone_prompt_cache_for_apc(ref_cache)
        assert cloned_cache is not None

        # Disk round-trip via real APC DiskBlockStore exact cache serializer
        store = apc.DiskBlockStore(
            tmp_path / f"apc_{''.join(map(str, swa_pattern))}", namespace="hy41"
        )
        try:
            assert store.save_exact_cache(
                12345, prefix_tokens, 0, ref_cache, synchronous=True
            )
            loaded = store.load_exact_cache(12345)
            assert loaded is not None
            loaded_tokens, loaded_extra, disk_cache = loaded
            assert list(loaded_tokens) == prefix_tokens
            assert loaded_extra == 0
        finally:
            store.close()

        # Now decode token 50 on all three caches and compare logits
        ref_next = model(mx.array([next_token], dtype=mx.int32), cache=ref_cache).logits
        clone_next = model(
            mx.array([next_token], dtype=mx.int32), cache=cloned_cache
        ).logits
        disk_next = model(
            mx.array([next_token], dtype=mx.int32), cache=disk_cache
        ).logits
        mx.eval(ref_next, clone_next, disk_next)

        clone_diff = float(
            mx.max(
                mx.abs(clone_next.astype(mx.float32) - ref_next.astype(mx.float32))
            ).item()
        )
        disk_diff = float(
            mx.max(
                mx.abs(disk_next.astype(mx.float32) - ref_next.astype(mx.float32))
            ).item()
        )
        assert clone_diff == 0.0, f"APC clone drift={clone_diff} for swa={swa_pattern}"
        assert disk_diff == 0.0, f"APC disk drift={disk_diff} for swa={swa_pattern}"


@pytest.mark.parametrize(
    "mode,bits,group_size,qk_nope,kv_rank",
    [
        ("affine", 4, 32, 32, 32),
        ("affine", 4, 64, 192, 512),
        ("affine", 4, 128, 192, 512),
        ("mxfp4", 4, 32, 192, 512),
    ],
)
def test_quantized_mla_kv_b_proj_exact_fidelity_no_requant(
    tmp_path, mode, bits, group_size, qk_nope, kv_rank
):
    """Quantized kv_b_proj must split along axis 0 without dequantize/transpose/requantize or BF16 fallback."""
    cfg_dict = _tiny_config_dict(skip_vision=True)
    tc = cfg_dict["text_config"]
    tc["num_hidden_layers"] = 1
    tc["swa_pattern"] = [0]
    tc["layer_types"] = ["deepseek_sparse_attention"]
    tc["mlp_layer_types"] = ["dense"]
    tc["engram_layer_ids"] = None
    tc["engram_layer_head_vocab_sizes"] = None
    tc["num_attention_heads"] = 4
    tc["num_key_value_heads"] = 4
    tc["qk_nope_head_dim"] = qk_nope
    tc["kv_lora_rank"] = kv_rank
    tc["v_head_dim"] = 64

    cfg = ModelConfig.from_dict(cfg_dict)
    raw = _make_random_raw_weights(cfg, seed=31)
    kv_key = "model.layers.0.self_attn.kv_b_proj.weight"
    kv_src = raw[kv_key].astype(mx.bfloat16) if mode.startswith("mxfp") else raw[kv_key]
    parts = mx.quantize(kv_src, group_size=group_size, bits=bits, mode=mode)
    qw, qs = parts[0], parts[1]
    qb = parts[2] if len(parts) > 2 else None
    mx.eval(qw, qs)
    if qb is not None:
        mx.eval(qb)

    # Single reference dequantization of original kv_b_proj
    deq_dtype = mx.bfloat16 if mode.startswith("mxfp") else mx.float32
    kv_ref_deq = mx.dequantize(
        qw, qs, qb, group_size=group_size, bits=bits, mode=mode, dtype=deq_dtype
    ).reshape(4, qk_nope + 64, kv_rank)
    wk_ref = kv_ref_deq[:, :qk_nope, :]
    wv_ref = kv_ref_deq[:, qk_nope:, :]

    # Save checkpoint with quantized kv_b_proj and load via load_model
    ckpt_weights = dict(raw)
    ckpt_weights[kv_key] = qw
    ckpt_weights["model.layers.0.self_attn.kv_b_proj.scales"] = qs
    if qb is not None:
        ckpt_weights["model.layers.0.self_attn.kv_b_proj.biases"] = qb

    ckpt_dir = tmp_path / f"mla_{mode}_{bits}_g{group_size}"
    ckpt_dir.mkdir()
    full_cfg = dict(cfg_dict)
    full_cfg["quantization"] = {
        "group_size": group_size,
        "bits": bits,
        "mode": mode,
        "model.layers.0.self_attn.kv_b_proj": {
            "group_size": group_size,
            "bits": bits,
            "mode": mode,
        },
    }
    (ckpt_dir / "config.json").write_text(json.dumps(full_cfg))
    mx.save_safetensors(str(ckpt_dir / "model.safetensors"), ckpt_weights)

    loaded = load_model(ckpt_dir, strict=True)
    attn: HyV4FlashAttention = loaded.layers[0].self_attn
    assert isinstance(attn.embed_q, QuantizedMultiLinear)
    assert isinstance(attn.unembed_out, QuantizedMultiLinear)
    assert attn.embed_q.group_size == group_size
    assert attn.embed_q.bits == bits
    assert attn.embed_q.mode == mode

    # 1. Zero weight dequantization drift (exact bit-for-bit preservation, zero re-quantization!)
    wk_loaded = mx.dequantize(
        attn.embed_q.weight,
        attn.embed_q.scales,
        attn.embed_q.biases,
        group_size=group_size,
        bits=bits,
        mode=mode,
        dtype=deq_dtype,
    )
    wv_loaded = mx.dequantize(
        attn.unembed_out.weight,
        attn.unembed_out.scales,
        attn.unembed_out.biases,
        group_size=group_size,
        bits=bits,
        mode=mode,
        dtype=deq_dtype,
    )
    mx.eval(wk_loaded, wv_loaded, wk_ref, wv_ref)
    assert float(mx.max(mx.abs(wk_loaded - wk_ref)).item()) == 0.0
    assert float(mx.max(mx.abs(wv_loaded - wv_ref)).item()) == 0.0

    # 2. Exact operator parity for BOTH prefill (transpose=True) and absorbed decode (transpose=False)
    rng = np.random.default_rng(77)
    kv_lat = mx.array(
        rng.standard_normal((1, 1, 5, kv_rank)).astype(np.float32) * 0.1
    ).astype(deq_dtype)
    q_nope = mx.array(
        rng.standard_normal((1, 4, 1, qk_nope)).astype(np.float32) * 0.1
    ).astype(deq_dtype)

    k_got = attn.embed_q(kv_lat, transpose=True)
    k_exp = kv_lat @ wk_ref.swapaxes(-1, -2)
    v_got = attn.unembed_out(kv_lat, transpose=True)
    v_exp = kv_lat @ wv_ref.swapaxes(-1, -2)
    qa_got = attn.embed_q(q_nope, transpose=False)
    qa_exp = q_nope @ wk_ref
    out_lat = mx.array(
        rng.standard_normal((1, 4, 1, kv_rank)).astype(np.float32) * 0.1
    ).astype(deq_dtype)
    uo_got = attn.unembed_out(out_lat, transpose=True)
    uo_exp = out_lat @ wv_ref.swapaxes(-1, -2)
    mx.eval(k_got, k_exp, v_got, v_exp, qa_got, qa_exp, uo_got, uo_exp)

    tol = 1e-5
    for name, got, exp in (
        ("prefill_k", k_got, k_exp),
        ("prefill_v", v_got, v_exp),
        ("decode_embed_q", qa_got, qa_exp),
        ("decode_unembed_out", uo_got, uo_exp),
    ):
        diff = float(
            mx.max(mx.abs(got.astype(mx.float32) - exp.astype(mx.float32))).item()
        )
        assert diff < tol, f"{mode} g={group_size} {name} diff={diff}"


def test_offloaded_engram_lifecycle_fcntl_error_close_reuse_bounds_and_threads(
    tmp_path, monkeypatch
):
    rng = np.random.default_rng(101)
    rows, dims = 32, 16
    prefix = "language_model.model.layers.1.engram_layer.multi_head_embedding.embedding"
    raw_key = "model.layers.1.engram_layer.multi_head_embedding.embedding"

    engram_dir = tmp_path / "engram_lifecycle"
    engram_dir.mkdir()
    table = mx.array(rng.standard_normal((rows, dims)).astype(np.float32)).astype(
        mx.bfloat16
    )
    mx.save_safetensors(
        str(engram_dir / "model.safetensors"), {f"{raw_key}.weight": table}
    )

    resident = nn.Embedding(rows, dims)
    resident.weight = table

    # (i-a) Injected OSError from fcntl.fcntl must raise AND close the opened fd (no leak).
    opened_fds = []
    real_open = os.open

    def tracking_open(path, flags, *args, **kwargs):
        fd = real_open(path, flags, *args, **kwargs)
        opened_fds.append(fd)
        return fd

    def failing_fcntl(fd, cmd, arg=0):
        raise OSError(errno.ENOTSUP, "F_NOCACHE unsupported")

    monkeypatch.setattr(os, "open", tracking_open)
    monkeypatch.setattr(fcntl, "fcntl", failing_fcntl)
    with pytest.raises(OSError, match="F_NOCACHE unsupported"):
        HYV4FlashOffloadedEngramEmbedding(
            engram_dir, prefix, resident, use_pread_nocache=True
        )
    assert len(opened_fds) == 1
    with pytest.raises(OSError) as exc_info:
        os.fstat(opened_fds[0])
    assert exc_info.value.errno == errno.EBADF

    # (i-b) Unavailable fcntl.F_NOCACHE attribute must raise OSError AND close fd.
    opened_fds.clear()
    monkeypatch.setattr(fcntl, "F_NOCACHE", None, raising=False)
    with pytest.raises(OSError, match="F_NOCACHE is unavailable"):
        HYV4FlashOffloadedEngramEmbedding(
            engram_dir, prefix, resident, use_pread_nocache=True
        )
    assert len(opened_fds) == 1
    with pytest.raises(OSError) as exc_info:
        os.fstat(opened_fds[0])
    assert exc_info.value.errno == errno.EBADF
    monkeypatch.undo()

    # (ii) close() followed by opening another sentinel file reusing the fd must raise RuntimeError.
    emb = HYV4FlashOffloadedEngramEmbedding(
        engram_dir, prefix, resident, use_pread_nocache=True
    )
    old_fd = next(iter(emb._fds.values()))
    emb.close()
    assert emb._pread_entries == {}
    assert emb._fds == {}

    sentinel = tmp_path / "sentinel.bin"
    sentinel.write_bytes(b"SECRET_SENTINEL_" * 512)
    reused_fd = os.open(str(sentinel), os.O_RDONLY)
    try:
        assert reused_fd == old_fd  # OS reused the closed descriptor number
        with pytest.raises(RuntimeError, match="closed"):
            emb(mx.array([[0, 1]], dtype=mx.int64))
    finally:
        os.close(reused_fd)

    # (iii) Out-of-bounds row indices (-1 and num_rows) must raise IndexError on both backends.
    for use_pread in (True, False):
        bounded = HYV4FlashOffloadedEngramEmbedding(
            engram_dir, prefix, resident, use_pread_nocache=use_pread
        )
        try:
            with pytest.raises(IndexError):
                bounded(mx.array([[-1]], dtype=mx.int64))
            with pytest.raises(IndexError):
                bounded(mx.array([[rows]], dtype=mx.int64))
        finally:
            bounded.close()

    # (iv) Concurrent multi-threaded reads racing with close() must never leak EBADF or corrupt data.
    concurrent = HYV4FlashOffloadedEngramEmbedding(
        engram_dir, prefix, resident, use_pread_nocache=True
    )
    ref_idx = mx.array([[0, 5, 17, 31]], dtype=mx.int64)
    expected = resident(ref_idx)
    mx.eval(expected)

    errors = []
    started = threading.Barrier(5)

    def reader():
        try:
            started.wait()
            for _ in range(40):
                try:
                    got = concurrent(ref_idx)
                    mx.eval(got)
                    if not bool(mx.array_equal(got, expected).item()):
                        errors.append(
                            AssertionError("Corrupt bytes during concurrent read")
                        )
                        return
                except RuntimeError:
                    return
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=reader) for _ in range(4)]
    for t in threads:
        t.start()
    started.wait()
    concurrent.close()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive()
    assert errors == [], f"Concurrent read/close errors: {errors}"


def test_padded_inputs_and_rejected_masks():
    """Left/right padded inputs must match unpadded logits; unsupported masks/packed positions must raise ValueError."""
    cfg = ModelConfig.from_dict(_tiny_config_dict())
    raw = _make_random_raw_weights(cfg, seed=19)
    model = Model(cfg)
    model.load_weights(list(model.sanitize(raw).items()), strict=True)
    mx.eval(model.parameters())

    pad = cfg.text_config.engram_pad_id

    # 1. Exact seed-19 repro: [1,8,15,22,29] vs [pad,pad,1,8,15,22,29]
    unpadded_ids = mx.array([[1, 8, 15, 22, 29]], dtype=mx.int32)
    padded_ids = mx.array([[pad, pad, 1, 8, 15, 22, 29]], dtype=mx.int32)
    attn_mask = mx.array([[0, 0, 1, 1, 1, 1, 1]], dtype=mx.int32)
    pos_ids = mx.array([[0, 0, 0, 1, 2, 3, 4]], dtype=mx.int32)

    ref_logits = model(unpadded_ids).logits
    pad_logits_explicit = model(
        padded_ids, attention_mask=attn_mask, position_ids=pos_ids
    ).logits
    pad_logits_mask_kw = model(padded_ids, mask=attn_mask, position_ids=pos_ids).logits
    pad_logits_auto_pos = model(padded_ids, attention_mask=attn_mask).logits
    mx.eval(ref_logits, pad_logits_explicit, pad_logits_mask_kw, pad_logits_auto_pos)

    for label, got in (
        ("explicit_pos", pad_logits_explicit[:, 2:, :]),
        ("mask_kw", pad_logits_mask_kw[:, 2:, :]),
        ("auto_pos", pad_logits_auto_pos[:, 2:, :]),
    ):
        diff = float(
            mx.max(
                mx.abs(got.astype(mx.float32) - ref_logits.astype(mx.float32))
            ).item()
        )
        assert diff < 1e-4, f"Left-padded {label} max_abs_diff={diff}"

    # Also verify non-pad token IDs at masked positions do not leak into Engram or attention
    dirty_padded_ids = mx.array([[41, 42, 1, 8, 15, 22, 29]], dtype=mx.int32)
    dirty_logits = model(
        dirty_padded_ids, attention_mask=attn_mask, position_ids=pos_ids
    ).logits
    mx.eval(dirty_logits)
    dirty_diff = float(
        mx.max(
            mx.abs(
                dirty_logits[:, 2:, :].astype(mx.float32)
                - ref_logits.astype(mx.float32)
            )
        ).item()
    )
    assert dirty_diff < 1e-4, f"Dirty left-pad max_abs_diff={dirty_diff}"

    # 2. Longer sequence crossing index_topk=8 and sliding_window=8 (11 valid + 2 left pads = 13)
    long_tokens = [1, 8, 15, 22, 29, 36, 43, 5, 12, 19, 26]
    long_unpadded = mx.array([long_tokens], dtype=mx.int32)
    long_padded = mx.array([[pad, pad, *long_tokens]], dtype=mx.int32)
    long_mask = mx.array([[0, 0] + [1] * len(long_tokens)], dtype=mx.int32)
    long_ref = model(long_unpadded).logits
    long_got = model(long_padded, attention_mask=long_mask).logits
    mx.eval(long_ref, long_got)
    long_diff = float(
        mx.max(
            mx.abs(long_got[:, 2:, :].astype(mx.float32) - long_ref.astype(mx.float32))
        ).item()
    )
    assert long_diff < 1e-4, f"Long left-padded (indexer+SWA) diff={long_diff}"

    # Cached left-padded prefill (9 valid + 2 left pads) + 2 decode steps crossing index_topk=8
    pad_cache = model.make_cache()
    pre_out = model(
        long_padded[:, :11], attention_mask=long_mask[:, :11], cache=pad_cache
    ).logits
    dec1 = model(
        long_padded[:, 11:12], attention_mask=long_mask[:, :12], cache=pad_cache
    ).logits
    dec2 = model(
        long_padded[:, 12:13], attention_mask=long_mask[:, :13], cache=pad_cache
    ).logits
    cached_pad = mx.concatenate([pre_out[:, 2:, :], dec1, dec2], axis=1)
    mx.eval(cached_pad)
    cached_pad_diff = float(
        mx.max(
            mx.abs(cached_pad.astype(mx.float32) - long_ref.astype(mx.float32))
        ).item()
    )
    assert cached_pad_diff < 1e-4, f"Cached left-padded decode diff={cached_pad_diff}"

    # 3. Right padding [1, 8, 15, 22, 29, pad, pad]
    rpad_ids = mx.array([[1, 8, 15, 22, 29, pad, pad]], dtype=mx.int32)
    rpad_mask = mx.array([[1, 1, 1, 1, 1, 0, 0]], dtype=mx.int32)
    rpad_logits = model(rpad_ids, attention_mask=rpad_mask).logits
    mx.eval(rpad_logits)
    rpad_diff = float(
        mx.max(
            mx.abs(
                rpad_logits[:, :5, :].astype(mx.float32) - ref_logits.astype(mx.float32)
            )
        ).item()
    )
    assert rpad_diff < 1e-4, f"Right-padded diff={rpad_diff}"

    # 4. Unsupported / ambiguous masks and packed position_ids must fail closed without mutating cache.
    fresh_cache = model.make_cache()
    with pytest.raises(ValueError, match="2D"):
        model(unpadded_ids, attention_mask=mx.ones((1, 1, 5, 5)), cache=fresh_cache)
    with pytest.raises(ValueError, match="binary"):
        model(
            unpadded_ids,
            attention_mask=mx.array([[1, 1, 2, 2, 2]], dtype=mx.int32),
            cache=fresh_cache,
        )
    with pytest.raises(ValueError, match="interior-padded"):
        model(
            unpadded_ids,
            attention_mask=mx.array([[1, 1, 0, 1, 1]], dtype=mx.int32),
            cache=fresh_cache,
        )
    with pytest.raises(ValueError, match="Packed multi-document"):
        model(
            unpadded_ids,
            attention_mask=mx.ones((1, 5), dtype=mx.int32),
            position_ids=mx.array([[0, 1, 2, 0, 1]], dtype=mx.int32),
            cache=fresh_cache,
        )
    with pytest.raises(ValueError, match="length"):
        model(
            unpadded_ids,
            attention_mask=mx.ones((1, 4), dtype=mx.int32),
            cache=fresh_cache,
        )
    for c in fresh_cache:
        assert c.size() == 0


def test_embedding_only_call_rejects_without_mutating_cache():
    """Passing inputs_embeds without input_ids when Engram is active must raise ValueError before touching cache."""
    cfg = ModelConfig.from_dict(_tiny_config_dict())
    raw = _make_random_raw_weights(cfg, seed=19)
    model = Model(cfg)
    model.load_weights(list(model.sanitize(raw).items()), strict=True)
    mx.eval(model.parameters())

    ids = mx.array([[1, 8, 15, 22]], dtype=mx.int32)
    embeds = model.get_input_embeddings(ids).inputs_embeds
    mx.eval(embeds)

    cache = model.make_cache()
    with pytest.raises(ValueError, match="Engram layers require"):
        model(inputs_embeds=embeds, cache=cache)
    # Every cache component must remain completely untouched (offset == 0).
    assert cache[0][0].offset == 0
    assert cache[0][1].offset == 0
    assert cache[0].engram_history.offset == 0
    assert cache[1].offset == 0
    assert cache[2].offset == 0
    assert cache[3][0].offset == 0

    # Passing both input_ids and inputs_embeds works and matches input_ids-only
    out_ids = model(ids).logits
    out_both = model(ids, inputs_embeds=embeds).logits
    mx.eval(out_ids, out_both)
    assert float(mx.max(mx.abs(out_ids - out_both)).item()) == 0.0

    # When Engram is disabled, inputs_embeds alone is allowed
    cfg_no_engram = _tiny_config_dict()
    cfg_no_engram["text_config"]["engram_layer_ids"] = None
    cfg_no_engram["text_config"]["engram_layer_head_vocab_sizes"] = None
    model_no_engram = Model(ModelConfig.from_dict(cfg_no_engram))
    out_emb = model_no_engram(inputs_embeds=embeds).logits
    mx.eval(out_emb)
    assert out_emb.shape == (1, 4, 64)


def test_hy4_tool_parser_rejects_malformed_and_guards_literal_eval():
    """Malformed HY4 tool calls must emit parse errors instead of silent {}; non-JSON literals must not crash json.dumps."""
    parser = load_tool_module("hy4")

    malformed_cases = [
        # Truncated arg_key without arg_value
        "<tool_calls:opensource><tool_call:opensource>get_weather"
        "<arg_key:opensource>date</arg_key:opensource></tool_call:opensource></tool_calls:opensource>",
        # Duplicate keys
        "<tool_calls:opensource><tool_call:opensource>get_weather"
        "<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource>"
        "<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Lyon</arg_value:opensource>"
        "</tool_call:opensource></tool_calls:opensource>",
        # Trailing unmatched arg_key after valid arg
        "<tool_calls:opensource><tool_call:opensource>get_weather"
        "<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource>"
        "<arg_key:opensource>days</arg_key:opensource></tool_call:opensource></tool_calls:opensource>",
        # Missing </arg_value:opensource> causing tag spillover
        "<tool_calls:opensource><tool_call:opensource>get_weather"
        "<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris"
        "<arg_key:opensource>days</arg_key:opensource><arg_value:opensource>3</arg_value:opensource>"
        "</tool_call:opensource></tool_calls:opensource>",
        # Stray arg_value with no arg_key
        "<tool_calls:opensource><tool_call:opensource>get_weather"
        "<arg_value:opensource>Paris</arg_value:opensource></tool_call:opensource></tool_calls:opensource>",
        # Unclosed tool_call tag
        "<tool_calls:opensource><tool_call:opensource>get_weather</tool_calls:opensource>",
        # Valid call followed by unclosed second tool_call tag
        "<tool_calls:opensource><tool_call:opensource>ok</tool_call:opensource>"
        "<tool_call:opensource>broken</tool_calls:opensource>",
    ]
    for payload in malformed_cases:
        res = process_tool_calls(payload, parser, None)
        assert (
            res.calls == []
        ), f"Expected no valid calls for malformed payload: {payload!r}"
        assert (
            len(res.errors) >= 1
        ), f"Expected parse error for malformed payload: {payload!r}"

    # Non-JSON Python literals ({1, 2}, (1, 2), 1+2j, {1: 'a'}) must fall back cleanly to strings
    non_json_payload = (
        "<tool_calls:opensource><tool_call:opensource>inspect_literals"
        "<arg_key:opensource>set_val</arg_key:opensource><arg_value:opensource>{1, 2}</arg_value:opensource>"
        "<arg_key:opensource>tuple_val</arg_key:opensource><arg_value:opensource>(1, 2)</arg_value:opensource>"
        "<arg_key:opensource>complex_val</arg_key:opensource><arg_value:opensource>1+2j</arg_value:opensource>"
        "<arg_key:opensource>intkey_dict</arg_key:opensource><arg_value:opensource>{1: 'a'}</arg_value:opensource>"
        "<arg_key:opensource>py_dict</arg_key:opensource><arg_value:opensource>{'k': [1, True, None]}</arg_value:opensource>"
        "</tool_call:opensource></tool_calls:opensource>"
    )
    res = process_tool_calls(non_json_payload, parser, None)
    assert res.errors == []
    assert len(res.calls) == 1
    parsed_args = json.loads(res.calls[0]["function"]["arguments"])
    assert parsed_args == {
        "set_val": "{1, 2}",
        "tuple_val": "(1, 2)",
        "complex_val": "1+2j",
        "intkey_dict": "{1: 'a'}",
        "py_dict": {"k": [1, True, None]},
    }


def _snapshot_cache_offsets(cache):
    """Collect exact offsets and padding metadata for every cache child across all layers."""
    snap = []
    for entry in cache:
        if isinstance(entry, CacheList):
            snap.append(
                tuple(
                    (
                        type(child).__name__,
                        int(child.offset),
                        int(getattr(child, "left_pad", 0)),
                        int(getattr(child, "right_pad", 0)),
                    )
                    for child in entry.caches
                )
            )
        else:
            snap.append(
                (
                    type(entry).__name__,
                    int(entry.offset),
                    int(getattr(entry, "left_pad", 0)),
                    int(getattr(entry, "right_pad", 0)),
                )
            )
    return snap


def test_padded_cache_continuation_and_all_padding_first_chunk(tmp_path):
    """Padded cache continuation (full/chunk/omitted mask + APC clone/disk) and all-padding first chunk must match unpadded."""
    cfg = ModelConfig.from_dict(_tiny_config_dict())
    raw = _make_random_raw_weights(cfg, seed=19)
    model = Model(cfg)
    model.load_weights(list(model.sanitize(raw).items()), strict=True)
    mx.eval(model.parameters())

    pad = cfg.text_config.engram_pad_id

    # --- Repro 1: prefill [60,60,1,8,15,22,29] with mask [0,0,1,1,1,1,1], decode [36] ---
    unpadded_full = mx.array([[1, 8, 15, 22, 29, 36]], dtype=mx.int32)
    ref_logits = model(unpadded_full).logits
    mx.eval(ref_logits)
    ref_last = ref_logits[:, -1:, :].astype(mx.float32)

    prefill_ids = mx.array([[pad, pad, 1, 8, 15, 22, 29]], dtype=mx.int32)
    prefill_mask = mx.array([[0, 0, 1, 1, 1, 1, 1]], dtype=mx.int32)
    next_id = mx.array([[36]], dtype=mx.int32)

    modes = [
        ("full_mask", mx.array([[0, 0, 1, 1, 1, 1, 1, 1]], dtype=mx.int32)),
        ("chunk_mask", mx.array([[1]], dtype=mx.int32)),
        ("omitted_mask", None),
    ]
    decoded_by_mode = {}
    for label, dec_mask in modes:
        c = model.make_cache()
        pre = model(prefill_ids, attention_mask=prefill_mask, cache=c).logits
        dec = model(next_id, attention_mask=dec_mask, cache=c).logits
        mx.eval(pre, dec)
        pre_diff = float(
            mx.max(
                mx.abs(
                    pre[:, 2:, :].astype(mx.float32)
                    - ref_logits[:, :5, :].astype(mx.float32)
                )
            ).item()
        )
        dec_diff = float(mx.max(mx.abs(dec.astype(mx.float32) - ref_last)).item())
        assert pre_diff < 1e-4, f"{label} prefill diff={pre_diff}"
        assert dec_diff < 1e-4, f"{label} decode diff={dec_diff}"
        decoded_by_mode[label] = dec

    # Full mask, 1-token mask, and omitted mask must agree identically.
    for label in ("chunk_mask", "omitted_mask"):
        parity = float(
            mx.max(
                mx.abs(
                    decoded_by_mode[label].astype(mx.float32)
                    - decoded_by_mode["full_mask"].astype(mx.float32)
                )
            ).item()
        )
        assert parity == 0.0, f"{label} vs full_mask diff={parity}"

    # Verify APC clone and exact disk round-trip preserve left_pad for both L0-sparse and L0-SWA layouts.
    for swa_pattern in ([0, 1, 1, 0], [1, 0, 1, 0]):
        lay_cfg_dict = _tiny_config_dict()
        lay_cfg_dict["text_config"]["swa_pattern"] = swa_pattern
        lay_cfg_dict["text_config"]["layer_types"] = [
            "sliding_attention" if flag else "deepseek_sparse_attention"
            for flag in swa_pattern
        ]
        lay_cfg = ModelConfig.from_dict(lay_cfg_dict)
        lay_raw = _make_random_raw_weights(lay_cfg, seed=19)
        lay_model = Model(lay_cfg)
        lay_model.load_weights(list(lay_model.sanitize(lay_raw).items()), strict=True)
        mx.eval(lay_model.parameters())

        lay_ref = lay_model(unpadded_full).logits[:, -1:, :].astype(mx.float32)
        base_cache = lay_model.make_cache()
        lay_model(prefill_ids, attention_mask=prefill_mask, cache=base_cache)

        cloned = apc._clone_prompt_cache_for_apc(base_cache)
        assert cloned is not None

        store = apc.DiskBlockStore(
            tmp_path / f"padded_apc_{''.join(map(str, swa_pattern))}",
            namespace="hy41_pad",
        )
        try:
            assert store.save_exact_cache(
                777,
                [pad, pad, 1, 8, 15, 22, 29],
                0,
                base_cache,
                synchronous=True,
            )
            loaded = store.load_exact_cache(777)
            assert loaded is not None
            _, _, disk_cache = loaded
        finally:
            store.close()

        clone_dec = lay_model(next_id, cache=cloned).logits.astype(mx.float32)
        disk_dec = lay_model(next_id, cache=disk_cache).logits.astype(mx.float32)
        mx.eval(lay_ref, clone_dec, disk_dec)
        clone_diff = float(mx.max(mx.abs(clone_dec - lay_ref)).item())
        disk_diff = float(mx.max(mx.abs(disk_dec - lay_ref)).item())
        assert clone_diff < 1e-4, f"APC clone padded decode diff={clone_diff}"
        assert disk_diff < 1e-4, f"APC disk padded decode diff={disk_diff}"

    # --- Repro 2: all-padding first chunk [60, 60] (mask [0, 0]) -> 13 valid tokens (+ decode) ---
    valid_13 = [1, 8, 15, 22, 29, 36, 43, 5, 12, 19, 26, 33, 40]
    next_after_13 = [47]
    unpadded_14 = mx.array([valid_13 + next_after_13], dtype=mx.int32)
    ref_14 = model(unpadded_14).logits
    mx.eval(ref_14)

    pad_chunk = mx.array([[pad, pad]], dtype=mx.int32)
    pad_chunk_mask = mx.array([[0, 0]], dtype=mx.int32)
    valid_13_arr = mx.array([valid_13], dtype=mx.int32)
    next_14_arr = mx.array([next_after_13], dtype=mx.int32)

    followup_modes = [
        ("full_followup_mask", mx.array([[0, 0] + [1] * 13], dtype=mx.int32)),
        ("chunk_ones_mask", mx.ones((1, 13), dtype=mx.int32)),
        ("omitted_followup_mask", None),
    ]
    for label, follow_mask in followup_modes:
        c = model.make_cache()
        out_pad = model(pad_chunk, attention_mask=pad_chunk_mask, cache=c).logits
        assert c[0][1].offset == 0
        assert c[0][1].left_pad == 2
        assert c[0].engram_history.left_pad == 2

        out_13 = model(valid_13_arr, attention_mask=follow_mask, cache=c).logits
        out_dec = model(next_14_arr, cache=c).logits
        mx.eval(out_pad, out_13, out_dec)
        assert bool(mx.all(mx.isfinite(out_pad)).item())

        got_14 = mx.concatenate([out_13, out_dec], axis=1).astype(mx.float32)
        diff = float(mx.max(mx.abs(got_14 - ref_14.astype(mx.float32))).item())
        assert diff < 1e-4, f"All-pad first chunk ({label}) max_abs_diff={diff}"


def test_preflight_rejects_heterogeneous_batch_and_cross_call_reset_without_mutating_cache():
    """Heterogeneous padded batch and cross-call position resets/jumps must fail before touching any cache child."""
    cfg = ModelConfig.from_dict(_tiny_config_dict())
    raw = _make_random_raw_weights(cfg, seed=19)
    model = Model(cfg)
    model.load_weights(list(model.sanitize(raw).items()), strict=True)
    mx.eval(model.parameters())

    pad = cfg.text_config.engram_pad_id

    # --- Repro 1: heterogeneous batch on fresh cache ---
    fresh_cache = model.make_cache()
    before_fresh = _snapshot_cache_offsets(fresh_cache)
    with pytest.raises(ValueError, match="Heterogeneous"):
        model(
            mx.array([[pad, 2, 3], [1, 2, 3]], dtype=mx.int32),
            attention_mask=mx.array([[0, 1, 1], [1, 1, 1]], dtype=mx.int32),
            cache=fresh_cache,
        )
    assert _snapshot_cache_offsets(fresh_cache) == before_fresh
    assert fresh_cache[0][0].offset == 0
    assert fresh_cache[0][1].offset == 0
    assert fresh_cache[0].engram_history.offset == 0
    assert fresh_cache[1].offset == 0
    assert fresh_cache[2].offset == 0
    assert fresh_cache[3][0].offset == 0
    assert fresh_cache[3][1].offset == 0

    # --- Repro 2: cross-call document reset and jumps after 5 valid cached tokens ---
    pop_cache = model.make_cache()
    model(mx.array([[1, 8, 15, 22, 29]], dtype=mx.int32), cache=pop_cache)
    before_pop = _snapshot_cache_offsets(pop_cache)
    assert pop_cache[0][0].offset == 5
    assert pop_cache[0][1].offset == 5
    assert pop_cache[0].engram_history.offset == 5
    assert pop_cache[1].offset == 5
    assert pop_cache[2].offset == 5
    assert pop_cache[3][0].offset == 5
    assert pop_cache[3][1].offset == 5

    # Reset to position 0
    with pytest.raises(ValueError, match="position_ids"):
        model(
            mx.array([[36]], dtype=mx.int32),
            position_ids=mx.array([[0]], dtype=mx.int32),
            cache=pop_cache,
        )
    assert _snapshot_cache_offsets(pop_cache) == before_pop

    # Jump ahead to position 7
    with pytest.raises(ValueError, match="position_ids"):
        model(
            mx.array([[36]], dtype=mx.int32),
            position_ids=mx.array([[7]], dtype=mx.int32),
            cache=pop_cache,
        )
    assert _snapshot_cache_offsets(pop_cache) == before_pop

    # Within-call jump starting at expected offset 5 ([5, 7])
    with pytest.raises(ValueError, match="position_ids"):
        model(
            mx.array([[36, 43]], dtype=mx.int32),
            position_ids=mx.array([[5, 7]], dtype=mx.int32),
            cache=pop_cache,
        )
    assert _snapshot_cache_offsets(pop_cache) == before_pop

    # Full-mask prefix contradicting cached padding state also rejects without mutating cache
    padded_cache = model.make_cache()
    model(
        mx.array([[pad, pad, 1, 8, 15, 22, 29]], dtype=mx.int32),
        attention_mask=mx.array([[0, 0, 1, 1, 1, 1, 1]], dtype=mx.int32),
        cache=padded_cache,
    )
    before_padded = _snapshot_cache_offsets(padded_cache)
    with pytest.raises(ValueError, match="prefix"):
        model(
            mx.array([[36]], dtype=mx.int32),
            attention_mask=mx.ones((1, 8), dtype=mx.int32),
            cache=padded_cache,
        )
    assert _snapshot_cache_offsets(padded_cache) == before_padded

    # On padded cache (physical 7, logical 5), position_ids=[[7]] (physical) rejects while [[5]] (logical) succeeds.
    with pytest.raises(ValueError, match="position_ids"):
        model(
            mx.array([[36]], dtype=mx.int32),
            position_ids=mx.array([[7]], dtype=mx.int32),
            cache=padded_cache,
        )
    assert _snapshot_cache_offsets(padded_cache) == before_padded

    ok_out = model(
        mx.array([[36]], dtype=mx.int32),
        position_ids=mx.array([[5]], dtype=mx.int32),
        cache=padded_cache,
    ).logits
    mx.eval(ok_out)
    assert ok_out.shape == (1, 1, 64)
    assert padded_cache[0][0].offset == 8
    assert padded_cache[0][1].offset == 6


def test_explicit_ple_prefill_followed_by_id_decode_matches_exact():
    """Prefilling via inputs_embeds + explicit ple_input_ids/ple_mask must update EngramHistoryCache for ID decode."""
    cfg = ModelConfig.from_dict(_tiny_config_dict())
    raw = _make_random_raw_weights(cfg, seed=19)
    model = Model(cfg)
    model.load_weights(list(model.sanitize(raw).items()), strict=True)
    mx.eval(model.parameters())

    pad = cfg.text_config.engram_pad_id
    prefix = [1, 8, 15, 22, 29, 36, 43]
    next_tok = [50]

    prefix_ids = mx.array([prefix], dtype=mx.int32)
    next_ids = mx.array([next_tok], dtype=mx.int32)

    # Pure ID-based reference: prefill 7 -> decode 1
    ref_cache = model.make_cache()
    ref_pre = model(prefix_ids, cache=ref_cache).logits
    ref_dec = model(next_ids, cache=ref_cache).logits
    mx.eval(ref_pre, ref_dec)

    # Explicit PLE prefill (inputs_embeds + ple_input_ids + ple_mask) -> ID-based decode
    embeds = model.get_input_embeddings(prefix_ids).inputs_embeds
    ple_helper = EngramHistoryCache(
        ngram_size=cfg.text_config.engram_max_ngram_size, pad_id=pad
    )
    ple_input_ids = ple_helper.build_ngram_tokens(prefix_ids)
    ple_mask = (
        (prefix_ids != cfg.image_token_id)
        & (prefix_ids != cfg.video_token_id)
        & (prefix_ids != pad)
    )
    mx.eval(embeds, ple_input_ids, ple_mask)

    ple_cache = model.make_cache()
    ple_pre = model(
        inputs_embeds=embeds,
        ple_input_ids=ple_input_ids,
        ple_mask=ple_mask,
        cache=ple_cache,
    ).logits
    assert ple_cache[0].engram_history.offset == 7
    ple_dec = model(next_ids, cache=ple_cache).logits
    assert ple_cache[0].engram_history.offset == 8
    mx.eval(ple_pre, ple_dec)

    pre_diff = float(
        mx.max(mx.abs(ple_pre.astype(mx.float32) - ref_pre.astype(mx.float32))).item()
    )
    dec_diff = float(
        mx.max(mx.abs(ple_dec.astype(mx.float32) - ref_dec.astype(mx.float32))).item()
    )
    assert pre_diff == 0.0, f"Explicit PLE prefill diff={pre_diff}"
    assert dec_diff == 0.0, f"Explicit PLE -> ID decode diff={dec_diff}"

    # Invalid explicit ple_input_ids shape must reject before mutating any cache.
    bad_cache = model.make_cache()
    before_bad = _snapshot_cache_offsets(bad_cache)
    with pytest.raises(ValueError, match="ple_input_ids"):
        model(
            inputs_embeds=embeds,
            ple_input_ids=ple_input_ids[..., :2],
            ple_mask=ple_mask,
            cache=bad_cache,
        )
    assert _snapshot_cache_offsets(bad_cache) == before_bad


def test_hy4_tool_parser_rejects_nonfinite_numbers_and_preserves_string_schema():
    """Non-finite JSON/Python numbers must fail parsing while schema-declared string args remain strings."""
    parser = load_tool_module("hy4")

    nonfinite_values = [
        "NaN",
        "Infinity",
        "-Infinity",
        "1e9999",
        "-1e9999",
        "[1, 1e9999]",
        '{"nested": [1, -Infinity]}',
        "{'nested_py': [1, 1e9999]}",
    ]
    for raw_val in nonfinite_values:
        payload = (
            "<tool_calls:opensource><tool_call:opensource>compute"
            f"<arg_key:opensource>n</arg_key:opensource><arg_value:opensource>{raw_val}</arg_value:opensource>"
            "</tool_call:opensource></tool_calls:opensource>"
        )
        res = process_tool_calls(payload, parser, None)
        assert (
            res.calls == []
        ), f"Expected non-finite value {raw_val!r} to be rejected, got {res.calls}"
        assert (
            len(res.errors) >= 1
        ), f"Expected parse error for non-finite value {raw_val!r}"

    # Schema-declared string parameters must preserve literal "NaN", "Infinity", and "1e9999".
    tools = [
        {
            "type": "function",
            "function": {
                "name": "log_label",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "a": {"type": "string"},
                        "b": {"type": "string"},
                        "c": {"type": "string"},
                        "d": {"type": "string"},
                    },
                },
            },
        }
    ]
    string_payload = (
        "<tool_calls:opensource><tool_call:opensource>log_label"
        "<arg_key:opensource>a</arg_key:opensource><arg_value:opensource>NaN</arg_value:opensource>"
        "<arg_key:opensource>b</arg_key:opensource><arg_value:opensource>Infinity</arg_value:opensource>"
        "<arg_key:opensource>c</arg_key:opensource><arg_value:opensource>-Infinity</arg_value:opensource>"
        "<arg_key:opensource>d</arg_key:opensource><arg_value:opensource>1e9999</arg_value:opensource>"
        "</tool_call:opensource></tool_calls:opensource>"
    )
    res_str = process_tool_calls(string_payload, parser, tools)
    assert res_str.errors == []
    assert len(res_str.calls) == 1
    assert json.loads(res_str.calls[0]["function"]["arguments"]) == {
        "a": "NaN",
        "b": "Infinity",
        "c": "-Infinity",
        "d": "1e9999",
    }

    # Quoted JSON strings ("NaN", "Infinity") without schema are valid JSON strings, not floats.
    quoted_payload = (
        "<tool_calls:opensource><tool_call:opensource>log_label"
        '<arg_key:opensource>a</arg_key:opensource><arg_value:opensource>"NaN"</arg_value:opensource>'
        '<arg_key:opensource>b</arg_key:opensource><arg_value:opensource>"Infinity"</arg_value:opensource>'
        "</tool_call:opensource></tool_calls:opensource>"
    )
    res_quoted = process_tool_calls(quoted_payload, parser, None)
    assert res_quoted.errors == []
    assert json.loads(res_quoted.calls[0]["function"]["arguments"]) == {
        "a": "NaN",
        "b": "Infinity",
    }


def test_wired_limit_excludes_offloaded_engram_bytes(tmp_path):
    """wired_limit() must not count SSD-offloaded Engram tables restored for convert."""
    from mlx.utils import tree_flatten

    from mlx_vlm.generate.common import _resident_model_bytes

    ckpt_dir = tmp_path / "hy4_offload_bytes"
    ckpt_dir.mkdir()
    cfg = ModelConfig.from_dict(_tiny_config_dict())
    raw_weights = _make_random_raw_weights(cfg, seed=21)
    mx.save_safetensors(str(ckpt_dir / "model.safetensors"), raw_weights)

    cfg.model_path = str(ckpt_dir)
    model = Model(cfg)
    sanitized = model.sanitize(dict(raw_weights))
    model.load_weights(list(sanitized.items()), strict=True)
    # Emulate load_model_weights() restoring lazy Engram refs for convert()
    model.model_path = ckpt_dir

    engram_emb = model.layers[1].engram_layer.multi_head_embedding.embedding
    assert isinstance(engram_emb, HYV4FlashOffloadedEngramEmbedding)
    engram_bytes = sum(
        v.nbytes for _, v in tree_flatten(engram_emb) if isinstance(v, mx.array)
    )
    assert engram_bytes > 0

    total_bytes = sum(
        v.nbytes for _, v in tree_flatten(model) if isinstance(v, mx.array)
    )
    resident_bytes = _resident_model_bytes(model)
    assert resident_bytes == total_bytes - engram_bytes
    engram_emb.close()
