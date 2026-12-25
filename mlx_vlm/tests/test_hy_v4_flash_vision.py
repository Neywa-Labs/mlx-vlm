import itertools
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten
from PIL import Image
from tokenizers import AddedToken, Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import AutoProcessor, PreTrainedTokenizerFast

from mlx_vlm import apc
from mlx_vlm.apc import APCManager
from mlx_vlm.generate import generate, generate_step
from mlx_vlm.generate.common import _resident_model_bytes
from mlx_vlm.generate.video import processor_handles_video
from mlx_vlm.models.hy_v4_flash import (
    HYV4FlashImageProcessor,
    HYV4FlashProcessor,
    HYV4FlashVideoProcessor,
    Model,
    ModelConfig,
    VisionConfig,
    VisionModel,
)
from mlx_vlm.models.hy_v4_flash.cache import (
    CompressedIndexerCache,
    HyV4FlashRotatingKVCache,
)
from mlx_vlm.models.hy_v4_flash.engram import HYV4FlashOffloadedEngramEmbedding
from mlx_vlm.models.hy_v4_flash.processing_hy_v4_flash import (
    smart_resize,
    smart_resize_video,
)
from mlx_vlm.models.hy_v4_flash.vision import sanitize_vision_weights
from mlx_vlm.models.mla import QuantizedMultiLinear
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.tests.test_hy_v4_flash import _make_random_raw_weights, _tiny_config_dict
from mlx_vlm.utils import estimate_num_image_tokens, load_model, prepare_inputs


def _tiny_multimodal_config_dict(
    *,
    skip_vision: bool = False,
    use_pread_nocache: bool = False,
    patch_size: int = 8,
    max_image_size: int = 64,
    num_vision_layers: int = 2,
):
    cfg = _tiny_config_dict(
        skip_vision=skip_vision, use_pread_nocache=use_pread_nocache
    )
    cfg["vision_config"] = {
        "model_type": "hy_v4_flash",
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": num_vision_layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "num_channels": 3,
        "out_hidden_size": 64,
        "text_hidden_size": 64,
        "patch_size": patch_size,
        "spatial_merge_size": 2,
        "temporal_patch_size": 1,
        "max_image_size": max_image_size,
        "interpolate_mode": "bilinear",
        "hidden_act": "gelu",
        "rms_norm_eps": 1e-5,
        "add_patchemb_bias": True,
        "skip_vision": skip_vision,
    }
    return cfg


def _torch_vision_reference(
    vc: VisionConfig,
    raw_weights: dict,
    pixel_values_np: np.ndarray,
    grid_thw_list: list[list[int]],
) -> np.ndarray:
    """Faithful PyTorch reference matching upstream HYV4VLVisionModel."""
    import torch
    import torch.nn.functional as F

    w = {
        k: torch.from_numpy(
            np.asarray(
                v.astype(mx.float32) if mx.issubdtype(v.dtype, mx.floating) else v
            )
        )
        for k, v in raw_weights.items()
        if k.startswith("vit.")
    }

    pv = torch.from_numpy(pixel_values_np.astype(np.float32))
    num_patches = pv.shape[0]
    patches = pv.reshape(num_patches, vc.num_channels, vc.patch_size, vc.patch_size)
    patch_embeds = F.conv2d(
        patches,
        w["vit.embeddings.patch_embedding.weight"],
        w.get("vit.embeddings.patch_embedding.bias"),
        stride=vc.patch_size,
    ).reshape(num_patches, vc.hidden_size)

    pos_edge = vc.max_image_size // vc.patch_size
    pos_table = w["vit.embeddings.position_embedding.weight"][1 : pos_edge**2 + 1]
    base_pos = (
        pos_table.reshape(1, pos_edge, pos_edge, vc.hidden_size)
        .permute(0, 3, 1, 2)
        .float()
    )

    pos_list = []
    for t, h, w_dim in grid_thw_list:
        interp = F.interpolate(
            base_pos,
            scale_factor=((int(h) + 0.1) / pos_edge, (int(w_dim) + 0.1) / pos_edge),
            mode=vc.interpolate_mode,
            align_corners=False,
        )
        interp = interp.permute(0, 2, 3, 1).reshape(-1, vc.hidden_size)
        pos_list.append(interp.repeat(int(t), 1))
    pos_embeds = torch.cat(pos_list, dim=0)
    hidden = (patch_embeds + pos_embeds).unsqueeze(0)

    # Per-frame cu_seqlens (merge_temporal=False)
    seqlens = []
    for t, h, w_dim in grid_thw_list:
        seqlens.extend([int(h) * int(w_dim)] * int(t))

    num_heads = vc.num_attention_heads
    head_dim = vc.hidden_size // num_heads
    scale = head_dim**-0.5

    for idx in range(vc.num_hidden_layers):
        vp = f"vit.layers.{idx}"
        res = hidden
        x = F.layer_norm(
            hidden,
            (vc.hidden_size,),
            w[f"{vp}.input_layernorm.weight"],
            w[f"{vp}.input_layernorm.bias"],
            vc.rms_norm_eps,
        )
        q = F.linear(
            x, w[f"{vp}.self_attn.q_proj.weight"], w[f"{vp}.self_attn.q_proj.bias"]
        )
        k = F.linear(
            x, w[f"{vp}.self_attn.k_proj.weight"], w[f"{vp}.self_attn.k_proj.bias"]
        )
        v = F.linear(
            x, w[f"{vp}.self_attn.v_proj.weight"], w[f"{vp}.self_attn.v_proj.bias"]
        )
        B, L, _ = q.shape
        q = q.view(B, L, num_heads, head_dim).transpose(1, 2)
        k = k.view(B, L, num_heads, head_dim).transpose(1, 2)
        v = v.view(B, L, num_heads, head_dim).transpose(1, 2)

        q_splits = torch.split(q, seqlens, dim=2)
        k_splits = torch.split(k, seqlens, dim=2)
        v_splits = torch.split(v, seqlens, dim=2)
        attn_parts = []
        for qs, ks, vs in zip(q_splits, k_splits, v_splits):
            scores = torch.matmul(qs, ks.transpose(-2, -1)) * scale
            probs = F.softmax(scores, dim=-1)
            attn_parts.append(torch.matmul(probs, vs).transpose(1, 2))
        attn_out = torch.cat(attn_parts, dim=1).reshape(B, L, -1)
        attn_out = F.linear(
            attn_out,
            w[f"{vp}.self_attn.o_proj.weight"],
            w[f"{vp}.self_attn.o_proj.bias"],
        )
        hidden = res + attn_out

        res = hidden
        x = F.layer_norm(
            hidden,
            (vc.hidden_size,),
            w[f"{vp}.post_attention_layernorm.weight"],
            w[f"{vp}.post_attention_layernorm.bias"],
            vc.rms_norm_eps,
        )
        x = F.linear(
            x, w[f"{vp}.mlp.dense_h_to_4h.weight"], w[f"{vp}.mlp.dense_h_to_4h.bias"]
        )
        x = F.gelu(x)
        x = F.linear(
            x, w[f"{vp}.mlp.dense_4h_to_h.weight"], w[f"{vp}.mlp.dense_4h_to_h.bias"]
        )
        hidden = res + x

    # PatchMerger (perceive)
    split_sizes = [int(t) * int(h) * int(w_dim) for t, h, w_dim in grid_thw_list]
    items = torch.split(hidden, split_sizes, dim=1)
    merged = []
    for (t, h, w_dim), item in zip(grid_thw_list, items):
        xf = item.float()
        x = w["vit.perceive.norm.weight"] * (
            xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + vc.rms_norm_eps)
        )
        x = x.reshape(-1, int(h), int(w_dim), vc.hidden_size).permute(0, 3, 1, 2)
        x = F.conv2d(
            x,
            w["vit.perceive.proj.0.weight"],
            w["vit.perceive.proj.0.bias"],
            stride=vc.spatial_merge_size,
        )
        x = F.gelu(x)
        x = F.conv2d(
            x,
            w["vit.perceive.proj.2.weight"],
            w["vit.perceive.proj.2.bias"],
            stride=1,
        )
        bt, c_out, mh, _ = x.shape
        nl = (
            w["vit.perceive.image_newline"]
            .reshape(1, c_out, 1, 1)
            .expand(bt, c_out, mh, 1)
        )
        x = torch.cat([x, nl], dim=-1)
        x = x.reshape(bt, c_out, -1).permute(0, 2, 1).reshape(1, -1, c_out)
        merged.append(x)

    return torch.cat(merged, dim=1).detach().numpy()


def _torch_multimodal_reference(
    cfg: ModelConfig,
    raw_weights: dict,
    input_ids_np: np.ndarray,
    *,
    pixel_values_np: np.ndarray | None = None,
    image_grid_thw: list[list[int]] | None = None,
    pixel_values_videos_np: np.ndarray | None = None,
    video_grid_thw: list[list[int]] | None = None,
) -> np.ndarray:
    """Faithful PyTorch multimodal reference matching ManaEstras/transformers HYV4FlashForConditionalGeneration."""
    import torch
    import torch.nn.functional as F

    tc = cfg.text_config
    vc = cfg.vision_config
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

    inputs_embeds = F.embedding(input_ids, w["model.embed_tokens.weight"])

    if pixel_values_np is not None:
        img_feats = torch.from_numpy(
            _torch_vision_reference(vc, raw_weights, pixel_values_np, image_grid_thw)
        ).squeeze(0)
        img_mask = (input_ids == cfg.image_token_id).unsqueeze(-1)
        inputs_embeds = inputs_embeds.masked_scatter(img_mask, img_feats)

    if pixel_values_videos_np is not None:
        vid_feats = torch.from_numpy(
            _torch_vision_reference(
                vc, raw_weights, pixel_values_videos_np, video_grid_thw
            )
        ).squeeze(0)
        vid_mask = (input_ids == cfg.video_token_id).unsqueeze(-1)
        inputs_embeds = inputs_embeds.masked_scatter(vid_mask, vid_feats)

    # Build 3D M-RoPE position_ids matching HYV4FlashModel.get_rope_index
    mm_types = np.zeros_like(input_ids_np, dtype=np.int32)
    mm_types[input_ids_np == cfg.image_token_id] = 1
    mm_types[input_ids_np == cfg.video_token_id] = 2

    if image_grid_thw is not None or video_grid_thw is not None:
        pos_3d = torch.zeros(3, B, L, dtype=torch.long)
        grid_iters = {
            1: iter(image_grid_thw or []),
            2: iter(video_grid_thw or []),
        }
        merge = vc.spatial_merge_size
        for b in range(B):
            cur = 0
            parts = []
            for key, grp in itertools.groupby(
                enumerate(mm_types[b].tolist()), lambda x: x[1]
            ):
                items = list(grp)
                run_len = len(items)
                if key == 0:
                    parts.append(
                        torch.arange(run_len, dtype=torch.long)
                        .view(1, -1)
                        .expand(3, -1)
                        + cur
                    )
                    cur += run_len
                else:
                    t, h, w_dim = next(grid_iters[key])
                    lt, lh, lw = t, h // merge, w_dim // merge
                    pt = torch.arange(lt) * max(lh, lw + 1)
                    ph = torch.arange(lh)
                    pw = torch.arange(lw + 1)
                    tg, hg, wg = torch.meshgrid(pt, ph, pw, indexing="ij")
                    vp = torch.stack([tg, hg + tg, wg + tg], dim=0).reshape(3, -1) + cur
                    parts.append(vp)
                    cur = int(vp.max().item()) + 1
            pos_3d[:, b, :] = torch.cat(parts, dim=1)
    else:
        pos_3d = torch.arange(L, dtype=torch.long).view(1, 1, L).expand(3, B, L)

    def rms_norm(x, weight, norm_eps=eps):
        in_dtype = x.dtype
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + norm_eps)
        return (weight * out.to(in_dtype)) if weight is not None else out.to(in_dtype)

    def rotate_half(x):
        return torch.stack((-x[..., 1::2], x[..., 0::2]), dim=-1).flatten(-2)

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
        freqs = pos_3d[..., None].float() * inv_freq
        cos, sin = freqs.cos(), freqs.sin()
        mrope_section = rp["mrope_section"]
        cos_thw, sin_thw = cos[0].clone(), sin[0].clone()
        for dim_i, offset in enumerate((1, 2), start=1):
            sl = slice(offset, mrope_section[dim_i] * 3, 3)
            cos_thw[..., sl] = cos[dim_i, ..., sl]
            sin_thw[..., sl] = sin[dim_i, ..., sl]
        return torch.cat((cos_thw, cos_thw), dim=-1), torch.cat(
            (sin_thw, sin_thw), dim=-1
        )

    rope_map = {
        "deepseek_sparse_attention": build_rope("deepseek_sparse_attention"),
        "sliding_attention": build_rope("sliding_attention"),
    }

    pad_id = tc.engram_pad_id
    doc_offsets = pos_3d[0]
    shifted = [input_ids]
    for offset in range(1, tc.engram_max_ngram_size):
        prev = F.pad(input_ids, (offset, 0), value=pad_id)[:, :L]
        shifted.append(torch.where(doc_offsets < offset, pad_id, prev))
    ple_input_ids = torch.stack(shifted, dim=-1)
    ple_mask = (
        (input_ids != cfg.image_token_id)
        & (input_ids != cfg.video_token_id)
        & (input_ids != pad_id)
    )

    h = inputs_embeds.unsqueeze(2).expand(-1, -1, tc.hc_mult, -1).contiguous()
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


def _build_synthetic_tokenizer(save_dir: Path) -> PreTrainedTokenizerFast:
    """Create a tiny fast tokenizer matching HY4.1-Flash's special token contract."""
    vocab = {
        "<unk>": 0,
        "<｜hy_start:opensource｜>": 1,
        "<｜hy_end:opensource｜>": 2,
        "<｜hy_middle:opensource｜>": 3,
        "user": 4,
        "assistant": 5,
        "system": 6,
        "describe": 7,
        "this": 8,
        "image": 9,
        "video": 10,
        "and": 11,
        "compare": 12,
        "hello": 13,
        "world": 14,
        "cat": 15,
        "dog": 16,
        "<｜hy_image▁start:opensource｜>": 54,
        "<｜hy_image▁end:opensource｜>": 55,
        "<｜hy_video▁start:opensource｜>": 56,
        "<｜hy_video▁end:opensource｜>": 57,
        "<｜hy_image▁pad:opensource｜>": 58,
        "<｜hy_video▁pad:opensource｜>": 59,
        "<｜hy_pad:opensource｜>": 60,
        "<｜hy_image▁newline:opensource｜>": 61,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    specials = [
        "<｜hy_start:opensource｜>",
        "<｜hy_end:opensource｜>",
        "<｜hy_middle:opensource｜>",
        "<｜hy_image▁start:opensource｜>",
        "<｜hy_image▁end:opensource｜>",
        "<｜hy_image▁pad:opensource｜>",
        "<｜hy_image▁newline:opensource｜>",
        "<｜hy_video▁start:opensource｜>",
        "<｜hy_video▁end:opensource｜>",
        "<｜hy_video▁pad:opensource｜>",
        "<｜hy_pad:opensource｜>",
    ]
    tok.add_special_tokens([AddedToken(s, special=True) for s in specials])

    chat_template = (
        "{%- for message in messages -%}"
        "<｜hy_start:opensource｜>{{ message['role'] }}<｜hy_middle:opensource｜>"
        "{%- if message['content'] is string -%}{{ message['content'] }}"
        "{%- else -%}"
        "{%- for item in message['content'] -%}"
        "{%- if item.type == 'text' -%}{{ item.text }}"
        "{%- elif item.type in ['image', 'image_url'] -%}"
        "<｜hy_image▁start:opensource｜><｜hy_image▁pad:opensource｜><｜hy_image▁end:opensource｜>"
        "{%- elif item.type in ['video', 'video_url'] -%}"
        "<｜hy_video▁start:opensource｜><｜hy_video▁pad:opensource｜><｜hy_video▁end:opensource｜>"
        "{%- endif -%}"
        "{%- endfor -%}"
        "{%- endif -%}"
        "<｜hy_end:opensource｜>"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>{%- endif -%}"
    )

    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<｜hy_start:opensource｜>",
        eos_token="<｜hy_end:opensource｜>",
        pad_token="<｜hy_pad:opensource｜>",
        unk_token="<unk>",
        chat_template=chat_template,
    )
    fast_tok.save_pretrained(save_dir)
    (save_dir / "chat_template.jinja").write_text(chat_template, encoding="utf-8")
    return fast_tok


def test_vision_model_pytorch_parity():
    pytest.importorskip("torch")
    cfg = ModelConfig.from_dict(_tiny_multimodal_config_dict())
    raw_weights = _make_random_raw_weights(cfg, seed=101)

    vision = VisionModel(cfg.vision_config)
    sanitized_vis = sanitize_vision_weights(raw_weights, cfg.vision_config)
    stripped = {
        k[len("vision_tower.") :]: v
        for k, v in sanitized_vis.items()
        if k.startswith("vision_tower.")
    }
    vision.load_weights(list(stripped.items()), strict=True)
    mx.eval(vision.parameters())

    rng = np.random.default_rng(7)
    patch_dim = (
        cfg.vision_config.num_channels
        * cfg.vision_config.patch_size
        * cfg.vision_config.patch_size
    )

    # Exercise: single image, multi-image with variable aspect ratios including exact
    # position_edge (8) match on H or W, and multi-frame video (t=3).
    cases = [
        ("single_image", [[1, 4, 6]]),
        ("multi_image_exact_edge", [[1, 8, 8], [1, 8, 4], [1, 4, 8], [1, 6, 4]]),
        ("video_3_frames", [[3, 4, 6]]),
        ("multi_video_mixed", [[2, 4, 4], [3, 6, 4]]),
    ]
    for name, grids in cases:
        total_patches = sum(t * h * w for t, h, w in grids)
        pv_np = rng.standard_normal((total_patches, patch_dim)).astype(np.float32) * 0.5

        ref = _torch_vision_reference(cfg.vision_config, raw_weights, pv_np, grids)
        got = vision(mx.array(pv_np), mx.array(grids, dtype=mx.int32))
        mx.eval(got)
        got_np = np.asarray(got.astype(mx.float32))

        expected_tokens = sum(t * (h // 2) * (w // 2 + 1) for t, h, w in grids)
        assert got_np.shape == (1, expected_tokens, cfg.vision_config.out_hidden_size)
        diff = float(np.max(np.abs(got_np - ref)))
        assert diff < 1e-4, f"VisionModel parity failed for {name}: max_abs_diff={diff}"


def test_full_multimodal_pytorch_parity_image_video_chunked_and_cached_decode():
    pytest.importorskip("torch")
    cfg = ModelConfig.from_dict(_tiny_multimodal_config_dict())
    raw_weights = _make_random_raw_weights(cfg, seed=101)

    model = Model(cfg)
    sanitized = model.sanitize(raw_weights)
    model.load_weights(list(sanitized.items()), strict=True)
    mx.eval(model.parameters())

    rng = np.random.default_rng(13)
    patch_dim = (
        cfg.vision_config.num_channels
        * cfg.vision_config.patch_size
        * cfg.vision_config.patch_size
    )
    img_tok = cfg.image_token_id
    vid_tok = cfg.video_token_id

    # 1. Single image (4x6 -> 2*(3+1)=8 tokens) + text crossing 4-token IndexPool & SWA=8
    img_grid = [[1, 4, 6]]
    img_pv = rng.standard_normal((24, patch_dim)).astype(np.float32) * 0.4
    ids_img = np.array(
        [[1, 4, 54] + [img_tok] * 8 + [55, 7, 8, 9, 11, 12, 13]], dtype=np.int32
    )
    ref_img = _torch_multimodal_reference(
        cfg, raw_weights, ids_img, pixel_values_np=img_pv, image_grid_thw=img_grid
    )
    got_img = model(
        mx.array(ids_img),
        pixel_values=mx.array(img_pv),
        image_grid_thw=mx.array(img_grid, dtype=mx.int32),
    ).logits
    mx.eval(got_img)
    diff_img = float(np.max(np.abs(np.asarray(got_img.astype(mx.float32)) - ref_img)))
    assert diff_img < 1e-4, f"Single-image multimodal parity diff={diff_img}"

    # 2. Multi-image variable resolutions + multi-frame video interleaved in one prompt
    multi_img_grids = [[1, 4, 4], [1, 6, 4]]  # 6 tokens + 9 tokens = 15 image tokens
    vid_grids = [[2, 4, 4]]  # 2 * 6 = 12 video tokens
    multi_img_pv = rng.standard_normal((16 + 24, patch_dim)).astype(np.float32) * 0.4
    vid_pv = rng.standard_normal((32, patch_dim)).astype(np.float32) * 0.4
    ids_combo = np.array(
        [
            [1, 4, 54]
            + [img_tok] * 6
            + [55, 11, 56]
            + [vid_tok] * 12
            + [57, 12, 54]
            + [img_tok] * 9
            + [55, 7, 8, 9, 13]
        ],
        dtype=np.int32,
    )
    ref_combo = _torch_multimodal_reference(
        cfg,
        raw_weights,
        ids_combo,
        pixel_values_np=multi_img_pv,
        image_grid_thw=multi_img_grids,
        pixel_values_videos_np=vid_pv,
        video_grid_thw=vid_grids,
    )
    got_combo = model(
        mx.array(ids_combo),
        pixel_values=mx.array(multi_img_pv),
        image_grid_thw=mx.array(multi_img_grids, dtype=mx.int32),
        pixel_values_videos=mx.array(vid_pv),
        video_grid_thw=mx.array(vid_grids, dtype=mx.int32),
    ).logits
    mx.eval(got_combo)
    diff_combo = float(
        np.max(np.abs(np.asarray(got_combo.astype(mx.float32)) - ref_combo))
    )
    assert diff_combo < 1e-4, f"Interleaved image+video parity diff={diff_combo}"

    # 3. Multimodal cached decode (prefill through prompt + 4 single-token decode steps)
    #    must match full single-pass multimodal forward bit-accurately (3D M-RoPE rope_delta + Engram!).
    prompt_len = ids_img.shape[1] - 4
    cache = model.make_cache()
    pre_out = model(
        mx.array(ids_img[:, :prompt_len]),
        pixel_values=mx.array(img_pv),
        image_grid_thw=mx.array(img_grid, dtype=mx.int32),
        cache=cache,
    ).logits
    step_outs = [pre_out]
    for step in range(prompt_len, ids_img.shape[1]):
        step_outs.append(
            model(mx.array(ids_img[:, step : step + 1]), cache=cache).logits
        )
    decoded = mx.concatenate(step_outs, axis=1)
    mx.eval(decoded)
    diff_decode = float(
        np.max(np.abs(np.asarray(decoded.astype(mx.float32)) - ref_img))
    )
    assert diff_decode < 1e-4, f"Multimodal cached decode diff={diff_decode}"

    # 4. Chunked prefill splitting right through the middle of the image span (5 + 5 + 4 + 4)
    emb_feats = model.get_input_embeddings(
        mx.array(ids_img),
        pixel_values=mx.array(img_pv),
        image_grid_thw=mx.array(img_grid, dtype=mx.int32),
    )
    chunk_cache = model.make_cache()
    chunks = []
    pos = 0
    for step_sz in (5, 5, 4, ids_img.shape[1] - 14):
        c_out = model.language_model(
            inputs=mx.array(ids_img[:, pos : pos + step_sz]),
            inputs_embeds=emb_feats.inputs_embeds[:, pos : pos + step_sz, :],
            position_ids=emb_feats.position_ids,
            rope_deltas=emb_feats.rope_deltas,
            cache=chunk_cache,
        ).logits
        chunks.append(c_out)
        pos += step_sz
    chunked = mx.concatenate(chunks, axis=1)
    mx.eval(chunked)
    diff_chunked = float(
        np.max(np.abs(np.asarray(chunked.astype(mx.float32)) - ref_img))
    )
    assert diff_chunked < 1e-4, f"Multimodal chunked prefill diff={diff_chunked}"

    # 5. Left-padded multimodal prefill + cached decode must match unpadded multimodal logits
    pad = cfg.text_config.engram_pad_id
    padded_ids = np.concatenate([np.full((1, 2), pad, dtype=np.int32), ids_img], axis=1)
    padded_mask = np.concatenate(
        [np.zeros((1, 2), dtype=np.int32), np.ones_like(ids_img)], axis=1
    )
    pad_cache = model.make_cache()
    pad_pre = model(
        mx.array(padded_ids[:, : prompt_len + 2]),
        pixel_values=mx.array(img_pv),
        image_grid_thw=mx.array(img_grid, dtype=mx.int32),
        attention_mask=mx.array(padded_mask[:, : prompt_len + 2]),
        cache=pad_cache,
    ).logits
    pad_steps = [pad_pre[:, 2:, :]]
    for step in range(prompt_len, ids_img.shape[1]):
        pad_steps.append(
            model(mx.array(ids_img[:, step : step + 1]), cache=pad_cache).logits
        )
    pad_full = mx.concatenate(pad_steps, axis=1)
    mx.eval(pad_full)
    diff_padded = float(
        np.max(np.abs(np.asarray(pad_full.astype(mx.float32)) - ref_img))
    )
    assert diff_padded < 1e-4, f"Left-padded multimodal decode diff={diff_padded}"

    # 6. Text-only regression check (pixel_values=None)
    text_ids = np.array([[1, 4, 7, 8, 9, 11, 12, 13, 14, 15, 16]], dtype=np.int32)
    ref_text = _torch_multimodal_reference(cfg, raw_weights, text_ids)
    got_text = model(mx.array(text_ids)).logits
    mx.eval(got_text)
    diff_text = float(
        np.max(np.abs(np.asarray(got_text.astype(mx.float32)) - ref_text))
    )
    assert diff_text < 1e-4, f"Text-only regression diff={diff_text}"


def test_verbatim_transformers_hy_v4_vl_vision_and_processor_parity():
    """Verify exact numerical parity against verbatim transformers HYV4VLVisionModel & HYV4VLImageProcessorPil."""
    torch = pytest.importorskip("torch")
    try:
        from transformers.models.hy_v4_vl.configuration_hy_v4_vl import (
            HYV4VLVisionConfig,
        )
        from transformers.models.hy_v4_vl.image_processing_pil_hy_v4_vl import (
            HYV4VLImageProcessorPil,
        )
        from transformers.models.hy_v4_vl.modeling_hy_v4_vl import HYV4VLVisionModel
    except ImportError:
        pytest.skip("transformers.models.hy_v4_vl not installed")

    # 1. Image processor parity
    hf_ip = HYV4VLImageProcessorPil(
        min_pixels=4096,
        max_pixels=4194304,
        patch_size=16,
        merge_size=2,
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
    )
    mlx_ip = HYV4FlashImageProcessor(
        min_pixels=4096,
        max_pixels=4194304,
        patch_size=16,
        merge_size=2,
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
    )
    rng = np.random.default_rng(42)
    imgs = [
        Image.fromarray(rng.integers(0, 256, (100, 150, 3), dtype=np.uint8)),
        Image.fromarray(rng.integers(0, 256, (300, 200, 3), dtype=np.uint8)),
    ]
    hf_proc_out = hf_ip(images=imgs, return_tensors="np")
    mlx_proc_out = mlx_ip(images=imgs, return_tensors="np")
    assert np.array_equal(hf_proc_out["image_grid_thw"], mlx_proc_out["image_grid_thw"])
    proc_diff = float(
        np.max(np.abs(hf_proc_out["pixel_values"] - mlx_proc_out["pixel_values"]))
    )
    assert proc_diff < 1e-6, f"Image processor parity diff={proc_diff}"

    # 2. VisionModel parity against verbatim HYV4VLVisionModel
    cfg = ModelConfig.from_dict(_tiny_multimodal_config_dict())
    vc = cfg.vision_config
    raw = _make_random_raw_weights(cfg, seed=101)
    hf_vcfg = HYV4VLVisionConfig(
        hidden_size=vc.hidden_size,
        intermediate_size=vc.intermediate_size,
        num_hidden_layers=vc.num_hidden_layers,
        num_attention_heads=vc.num_attention_heads,
        num_key_value_heads=vc.num_key_value_heads,
        num_channels=vc.num_channels,
        out_hidden_size=vc.out_hidden_size,
        patch_size=vc.patch_size,
        spatial_merge_size=vc.spatial_merge_size,
        max_image_size=vc.max_image_size,
        interpolate_mode=vc.interpolate_mode,
        hidden_act=vc.hidden_act,
        rms_norm_eps=vc.rms_norm_eps,
    )
    hf_vcfg._attn_implementation = "eager"
    hf_vit = HYV4VLVisionModel(hf_vcfg).eval()

    renames = (
        (".input_layernorm.", ".layer_norm1."),
        (".post_attention_layernorm.", ".layer_norm2."),
        (".mlp.dense_h_to_4h.", ".mlp.fc1."),
        (".mlp.dense_4h_to_h.", ".mlp.fc2."),
        ("perceive.norm.", "patch_merger.before_rms."),
        ("perceive.proj.0.", "patch_merger.proj_conv."),
        ("perceive.proj.2.", "patch_merger.proj_out."),
        ("perceive.image_newline", "patch_merger.image_newline"),
    )
    sd = {}
    for k, v in raw.items():
        if not k.startswith("vit."):
            continue
        nk = k[len("vit.") :]
        for src, dst in renames:
            nk = nk.replace(src, dst)
        sd[nk] = torch.from_numpy(np.asarray(v.astype(mx.float32)))
    hf_vit.load_state_dict(sd, strict=True)

    mlx_vit = VisionModel(vc)
    sv = {
        k[len("vision_tower.") :]: v
        for k, v in sanitize_vision_weights(raw, vc).items()
    }
    mlx_vit.load_weights(list(sv.items()), strict=True)
    mx.eval(mlx_vit.parameters())

    patch_dim = vc.num_channels * vc.patch_size * vc.patch_size
    for grids in ([[1, 8, 8], [1, 8, 4], [1, 4, 8]], [[3, 4, 6]]):
        pv = rng.standard_normal(
            (sum(t * h * w for t, h, w in grids), patch_dim)
        ).astype(np.float32)
        with torch.no_grad():
            hf_out = hf_vit(
                torch.from_numpy(pv), torch.tensor(grids, dtype=torch.long)
            ).pooler_output.numpy()
        mlx_out = np.asarray(
            mlx_vit(mx.array(pv), mx.array(grids, dtype=mx.int32)).astype(mx.float32)
        )
        diff = float(np.max(np.abs(mlx_out - hf_out)))
        assert diff < 1e-4, f"Verbatim HYV4VLVisionModel diff={diff} for grids={grids}"


def test_mixed_precision_bf16_vit_quantized_lm_offloaded_engram_and_resident_bytes(
    tmp_path,
):
    """BF16 vit.* + quantized LM + SSD-offloaded Engram must load strictly and report resident bytes cleanly."""
    cfg_dict = _tiny_multimodal_config_dict(skip_vision=False, use_pread_nocache=True)
    cfg = ModelConfig.from_dict(cfg_dict)
    raw = _make_random_raw_weights(cfg, seed=77)
    raw["model.dfly_layers.0.input_layernorm.weight"] = mx.ones((64,))

    # Verify vision sanitize idempotency and HF canonical alias support.
    probe = Model(cfg)
    once = probe.sanitize(raw)
    twice = probe.sanitize(once)
    assert set(once.keys()) == set(twice.keys())
    assert once["vision_tower.embeddings.patch_embedding.weight"].shape == (32, 8, 8, 3)
    assert once["vision_tower.perceive.proj.0.weight"].shape == (128, 2, 2, 32)
    assert once["vision_tower.perceive.proj.2.weight"].shape == (64, 1, 1, 128)
    for k in once:
        assert once[k].shape == twice[k].shape

    hf_canonical = {
        "model.vision_tower.layers.0.layer_norm1.weight": mx.ones((32,)),
        "model.vision_tower.layers.0.mlp.fc1.weight": mx.ones((64, 32)),
        "model.vision_tower.patch_merger.before_rms.weight": mx.ones((32,)),
        "model.vision_tower.patch_merger.proj_conv.weight": mx.ones((128, 32, 2, 2)),
        "model.vision_tower.patch_merger.proj_out.weight": mx.ones((64, 128, 1, 1)),
        "model.vision_tower.patch_merger.image_newline": mx.ones((64,)),
    }
    san_hf = sanitize_vision_weights(hf_canonical, cfg.vision_config)
    assert "vision_tower.layers.0.input_layernorm.weight" in san_hf
    assert "vision_tower.layers.0.mlp.dense_h_to_4h.weight" in san_hf
    assert "vision_tower.perceive.norm.weight" in san_hf
    assert san_hf["vision_tower.perceive.proj.0.weight"].shape == (128, 2, 2, 32)
    assert san_hf["vision_tower.perceive.proj.2.weight"].shape == (64, 1, 1, 128)
    assert "vision_tower.perceive.image_newline" in san_hf

    # Build mixed-precision checkpoint matching precisit/Hy4.1-flash-MLX-Mixed-* layout:
    # - ALL vit.* keys remain unquantized BF16 (PyTorch NCHW Conv2d)
    # - LM experts/MLA/attention projections quantized (mxfp4 + affine Q4/Q8)
    # - Engram embedding affine Q4 offloaded to SSD via F_NOCACHE pread
    ckpt_weights = {}
    quant_cfg = {"group_size": 32, "bits": 4, "mode": "affine"}
    for k, v in raw.items():
        if k.startswith("vit."):
            ckpt_weights[k] = v.astype(mx.bfloat16)
        elif k.endswith(".experts.gate_up_proj"):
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
        elif k.endswith(".self_attn.kv_b_proj.weight") or k.endswith(
            ".engram_layer.multi_head_embedding.embedding.weight"
        ):
            stem = k[: -len(".weight")]
            qw, qs, qb = mx.quantize(
                v.astype(mx.bfloat16), group_size=32, bits=4, mode="affine"
            )
            ckpt_weights[f"{stem}.weight"] = qw
            ckpt_weights[f"{stem}.scales"] = qs
            ckpt_weights[f"{stem}.biases"] = qb
            quant_cfg[stem] = {"group_size": 32, "bits": 4, "mode": "affine"}
        elif k.endswith(".self_attn.o_proj.weight"):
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

    ckpt_dir = tmp_path / "hy41_mixed_multimodal"
    ckpt_dir.mkdir()
    full_cfg = dict(cfg_dict)
    full_cfg["quantization"] = quant_cfg
    (ckpt_dir / "config.json").write_text(json.dumps(full_cfg))
    mx.save_safetensors(str(ckpt_dir / "model.safetensors"), ckpt_weights)

    loaded = load_model(ckpt_dir, strict=True)
    try:
        # Vision tower stayed unquantized BF16
        assert loaded.vision_tower is not None
        assert isinstance(loaded.vision_tower.layers[0].self_attn.q_proj, nn.Linear)
        assert (
            loaded.vision_tower.embeddings.patch_embedding.weight.dtype == mx.bfloat16
        )
        assert loaded.vision_tower.perceive.proj[0].weight.dtype == mx.bfloat16

        # LM remained quantized + offloaded Engram
        assert isinstance(loaded.layers[0].self_attn.embed_q, QuantizedMultiLinear)
        engram_emb = loaded.layers[1].engram_layer.multi_head_embedding.embedding
        assert isinstance(engram_emb, HYV4FlashOffloadedEngramEmbedding)
        assert engram_emb._use_pread_nocache is True

        # _resident_model_bytes() excludes offloaded Engram while including vision_tower
        engram_bytes = sum(
            v.nbytes for _, v in tree_flatten(engram_emb) if isinstance(v, mx.array)
        )
        vit_bytes = sum(
            v.nbytes
            for _, v in tree_flatten(loaded.vision_tower)
            if isinstance(v, mx.array)
        )
        total_bytes = sum(
            v.nbytes for _, v in tree_flatten(loaded) if isinstance(v, mx.array)
        )
        resident_bytes = _resident_model_bytes(loaded)
        assert engram_bytes > 0 and vit_bytes > 0
        assert resident_bytes == total_bytes - engram_bytes
        assert resident_bytes > vit_bytes

        # Forward pass with image + cached decode produces finite logits
        pv = mx.zeros((16, 3 * 8 * 8), dtype=mx.float32)
        grid = mx.array([[1, 4, 4]], dtype=mx.int32)
        ids = mx.array([[1, 54] + [58] * 6 + [55, 7, 8]], dtype=mx.int32)
        cache = loaded.make_cache()
        out_pre = loaded(ids, pixel_values=pv, image_grid_thw=grid, cache=cache).logits
        out_dec = loaded(mx.array([[9]], dtype=mx.int32), cache=cache).logits
        mx.eval(out_pre, out_dec)
        assert out_pre.shape == (1, 11, 64)
        assert out_dec.shape == (1, 1, 64)
        assert bool(mx.all(mx.isfinite(out_pre)).item())
        assert bool(mx.all(mx.isfinite(out_dec)).item())
    finally:
        engram_emb = loaded.layers[1].engram_layer.multi_head_embedding.embedding
        if isinstance(engram_emb, HYV4FlashOffloadedEngramEmbedding):
            engram_emb.close()


def test_processor_prompt_utils_and_prepare_inputs(tmp_path):
    """Test HYV4FlashProcessor, AutoProcessor patch, prompt_utils formatting, and prepare_inputs."""
    # 1. smart_resize and smart_resize_video contracts
    assert smart_resize(500, 700, factor=32, min_pixels=4096, max_pixels=4194304) == (
        512,
        704,
    )
    assert smart_resize_video(
        720, 1280, num_frames=4, factor=32, max_pixels=61440000, max_image_size=1024**2
    ) == (704, 1280)

    # 2. Build a local model directory WITHOUT processor_config.json (matching quantized MLX repos)
    model_dir = tmp_path / "hy41_proc_dir"
    model_dir.mkdir()
    cfg_dict = _tiny_multimodal_config_dict(patch_size=8, max_image_size=64)
    (model_dir / "config.json").write_text(json.dumps(cfg_dict))
    _build_synthetic_tokenizer(model_dir)

    # AutoProcessor.from_pretrained must resolve to HYV4FlashProcessor via installed patch
    proc = AutoProcessor.from_pretrained(str(model_dir))
    assert isinstance(proc, HYV4FlashProcessor)
    assert isinstance(proc.image_processor, HYV4FlashImageProcessor)
    assert isinstance(proc.video_processor, HYV4FlashVideoProcessor)
    assert proc.image_processor.patch_size == 8
    assert proc.image_processor.merge_size == 2
    assert proc.image_processor.image_mean == (0.5, 0.5, 0.5)
    assert proc.image_processor.image_std == (0.5, 0.5, 0.5)
    assert processor_handles_video(proc) is True

    # estimate_num_image_tokens works with HYV4FlashImageProcessor
    assert estimate_num_image_tokens(proc, 32, 48, min_pixels=1024) == 2 * (3 + 1)

    # 3. prompt_utils formatting for image and video
    img_prompt = apply_chat_template(
        proc, cfg_dict, "describe this image", num_images=1
    )
    assert (
        "<｜hy_image▁start:opensource｜><｜hy_image▁pad:opensource｜><｜hy_image▁end:opensource｜>"
        in img_prompt
    )

    vid_prompt = apply_chat_template(
        proc, cfg_dict, "describe this video", video="dummy.mp4"
    )
    assert (
        "<｜hy_video▁start:opensource｜><｜hy_video▁pad:opensource｜><｜hy_video▁end:opensource｜>"
        in vid_prompt
    )

    # 4. prepare_inputs with PIL image
    img = Image.fromarray(np.full((32, 48, 3), 127, dtype=np.uint8))
    inputs = prepare_inputs(
        proc,
        images=[img],
        prompts=img_prompt,
        min_pixels=256,
        max_pixels=64 * 64,
    )
    assert inputs["image_grid_thw"].tolist() == [[1, 4, 6]]
    assert inputs["pixel_values"].shape == (24, 3 * 8 * 8)
    ids_list = inputs["input_ids"][0].tolist()
    assert ids_list.count(58) == 2 * (3 + 1)  # 8 image tokens
    assert inputs["mm_token_type_ids"].shape == inputs["input_ids"].shape
    assert int((inputs["mm_token_type_ids"] == 1).sum().item()) == 8

    # 5. prepare_inputs with pre-decoded video array (T, C, H, W)
    video_arr = np.full((3, 3, 32, 32), 64, dtype=np.uint8)
    v_inputs = prepare_inputs(
        proc,
        videos=[video_arr],
        prompts=vid_prompt,
    )
    assert v_inputs["video_grid_thw"].tolist() == [[3, 4, 4]]
    assert v_inputs["pixel_values_videos"].shape == (3 * 16, 3 * 8 * 8)
    v_ids = v_inputs["input_ids"][0].tolist()
    assert v_ids.count(59) == 3 * 2 * (2 + 1)  # 18 video tokens
    assert int((v_inputs["mm_token_type_ids"] == 2).sum().item()) == 18


def test_generate_multimodal_smoke_chunked_engram_and_apc_roundtrip(tmp_path):
    """End-to-end generate() + chunked prefill parity + APC clone/disk round-trip with multimodal rope_delta."""
    model_dir = tmp_path / "hy41_gen_e2e"
    model_dir.mkdir()
    cfg_dict = _tiny_multimodal_config_dict(patch_size=8, max_image_size=64)
    (model_dir / "config.json").write_text(json.dumps(cfg_dict))
    _build_synthetic_tokenizer(model_dir)

    cfg = ModelConfig.from_dict(cfg_dict)
    raw = _make_random_raw_weights(cfg, seed=303)
    model = Model(cfg)
    model.load_weights(list(model.sanitize(raw).items()), strict=True)
    mx.eval(model.parameters())

    proc = HYV4FlashProcessor.from_pretrained(str(model_dir))
    proc.image_processor.min_pixels = 256
    proc.image_processor.max_pixels = 64 * 64
    # Attach minimal detokenizer for generate()
    from mlx_vlm.tokenizer_utils import NaiveStreamingDetokenizer
    from mlx_vlm.utils import StoppingCriteria

    proc.detokenizer = NaiveStreamingDetokenizer(proc.tokenizer)
    proc.tokenizer.stopping_criteria = StoppingCriteria([2], proc.tokenizer)

    prompt = apply_chat_template(proc, cfg_dict, "describe this image", num_images=1)
    img = Image.fromarray(
        np.arange(32 * 48 * 3, dtype=np.uint8).reshape(32, 48, 3) % 251
    )

    # 1. End-to-end generate() with full prefill vs chunked prefill (splitting mid-image!)
    res_full = generate(
        model,
        proc,
        prompt,
        image=[img],
        max_tokens=5,
        temperature=0.0,
        prefill_step_size=1024,
        verbose=False,
    )
    res_chunked = generate(
        model,
        proc,
        prompt,
        image=[img],
        max_tokens=5,
        temperature=0.0,
        prefill_step_size=5,
        verbose=False,
    )
    assert res_full.generation_tokens > 0
    assert res_full.text == res_chunked.text

    # 2. Multimodal APC clone & disk round-trip must preserve rope_delta + EngramHistoryCache
    #    even after an unrelated text prompt runs on the same model instance.
    inputs = prepare_inputs(proc, images=[img], prompts=prompt)
    prompt_ids = inputs["input_ids"]
    prompt_tokens = prompt_ids[0].tolist()
    next_tok = mx.array([[13]], dtype=mx.int32)

    ref_cache = model.make_cache()
    model(
        prompt_ids,
        pixel_values=inputs["pixel_values"],
        image_grid_thw=inputs["image_grid_thw"],
        mm_token_type_ids=inputs["mm_token_type_ids"],
        cache=ref_cache,
    )
    assert ref_cache[0].engram_history.rope_delta < 0
    assert ref_cache[0].engram_history.has_mrope is True

    cloned_cache = apc._clone_prompt_cache_for_apc(ref_cache)
    assert cloned_cache is not None

    store = apc.DiskBlockStore(tmp_path / "apc_mm", namespace="hy41_mm")
    try:
        assert store.save_exact_cache(
            54321, prompt_tokens, 0, ref_cache, synchronous=True
        )
        loaded_entry = store.load_exact_cache(54321)
        assert loaded_entry is not None
        _, _, disk_cache = loaded_entry
    finally:
        store.close()

    # Clobber model.language_model._rope_deltas with an unrelated text-only call.
    model(mx.array([[1, 4, 13, 14]], dtype=mx.int32))

    ref_next = model(next_tok, cache=ref_cache).logits
    clone_next = model(next_tok, cache=cloned_cache).logits
    disk_next = model(next_tok, cache=disk_cache).logits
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
    assert clone_diff == 0.0, f"Multimodal APC clone drift={clone_diff}"
    assert disk_diff == 0.0, f"Multimodal APC disk round-trip drift={disk_diff}"


def test_apc_manager_repeated_multimodal_generate_hit_parity_and_pixel_change_miss(
    tmp_path,
):
    """Repeated image/video generate() with APCManager(prefill_step_size=5) must hit, match cold output, and miss on pixel change."""
    model_dir = tmp_path / "hy41_apc_gen"
    model_dir.mkdir()
    cfg_dict = _tiny_multimodal_config_dict(patch_size=8, max_image_size=64)
    (model_dir / "config.json").write_text(json.dumps(cfg_dict))
    _build_synthetic_tokenizer(model_dir)

    cfg = ModelConfig.from_dict(cfg_dict)
    raw = _make_random_raw_weights(cfg, seed=404)
    model = Model(cfg)
    model.load_weights(list(model.sanitize(raw).items()), strict=True)
    mx.eval(model.parameters())

    proc = HYV4FlashProcessor.from_pretrained(str(model_dir))
    proc.image_processor.min_pixels = 256
    proc.image_processor.max_pixels = 64 * 64
    from mlx_vlm.tokenizer_utils import NaiveStreamingDetokenizer
    from mlx_vlm.utils import StoppingCriteria

    proc.detokenizer = NaiveStreamingDetokenizer(proc.tokenizer)
    proc.tokenizer.stopping_criteria = StoppingCriteria([2], proc.tokenizer)

    # 1. Image APC hit + cold/warm parity + pixel-change miss
    img_prompt = apply_chat_template(
        proc, cfg_dict, "describe this image", num_images=1
    )
    img_a = Image.fromarray(
        np.arange(32 * 48 * 3, dtype=np.uint8).reshape(32, 48, 3) % 251
    )
    img_b = Image.fromarray(
        (np.arange(32 * 48 * 3, dtype=np.uint8).reshape(32, 48, 3) * 3 + 17) % 251
    )

    img_apc = APCManager(num_blocks=16, block_size=4)
    cold_img = generate(
        model,
        proc,
        img_prompt,
        image=[img_a],
        max_tokens=5,
        temperature=0.0,
        prefill_step_size=5,
        apc_manager=img_apc,
        verbose=False,
    )
    warm_img = generate(
        model,
        proc,
        img_prompt,
        image=[img_a],
        max_tokens=5,
        temperature=0.0,
        prefill_step_size=5,
        apc_manager=img_apc,
        verbose=False,
    )
    miss_img = generate(
        model,
        proc,
        img_prompt,
        image=[img_b],
        max_tokens=5,
        temperature=0.0,
        prefill_step_size=5,
        apc_manager=img_apc,
        verbose=False,
    )
    assert cold_img.cached_tokens == 0
    assert warm_img.cached_tokens > 0
    assert warm_img.text == cold_img.text
    assert miss_img.cached_tokens == 0

    # 2. Video APC hit + cold/warm parity + pixel-change miss
    vid_prompt = apply_chat_template(
        proc, cfg_dict, "describe this video", video="dummy.mp4"
    )
    vid_a = np.full((2, 3, 32, 32), 40, dtype=np.uint8)
    vid_b = np.full((2, 3, 32, 32), 190, dtype=np.uint8)

    vid_apc = APCManager(num_blocks=16, block_size=4)
    cold_vid = generate(
        model,
        proc,
        vid_prompt,
        video=[vid_a],
        max_tokens=5,
        temperature=0.0,
        prefill_step_size=5,
        apc_manager=vid_apc,
        verbose=False,
    )
    warm_vid = generate(
        model,
        proc,
        vid_prompt,
        video=[vid_a],
        max_tokens=5,
        temperature=0.0,
        prefill_step_size=5,
        apc_manager=vid_apc,
        verbose=False,
    )
    miss_vid = generate(
        model,
        proc,
        vid_prompt,
        video=[vid_b],
        max_tokens=5,
        temperature=0.0,
        prefill_step_size=5,
        apc_manager=vid_apc,
        verbose=False,
    )
    assert cold_vid.cached_tokens == 0
    assert warm_vid.cached_tokens > 0
    assert warm_vid.text == cold_vid.text
    assert miss_vid.cached_tokens == 0


@pytest.mark.parametrize(
    "grids,expected_deltas",
    [
        ([[1, 4, 4], [1, 2, 10]], (-3, 0)),
        ([[1, 2, 10], [1, 4, 4]], (0, -3)),
    ],
)
def test_batched_mrope_heterogeneous_deltas_decode_extract_clone_and_disk_roundtrip(
    tmp_path, grids, expected_deltas
):
    """Batched decode, extract, APC clone, and disk round-trip must preserve per-row rope_deltas & last_t_positions."""
    cfg = ModelConfig.from_dict(
        _tiny_multimodal_config_dict(patch_size=8, max_image_size=128)
    )
    raw = _make_random_raw_weights(cfg, seed=505)
    model = Model(cfg)
    model.load_weights(list(model.sanitize(raw).items()), strict=True)
    mx.eval(model.parameters())

    rng = np.random.default_rng(29)
    patch_dim = 3 * 8 * 8
    total_patches = sum(t * h * w for t, h, w in grids)
    pv = mx.array(
        rng.standard_normal((total_patches, patch_dim)).astype(np.float32) * 0.3
    )
    grid_arr = mx.array(grids, dtype=mx.int32)

    # Both rows have 6 image placeholder tokens (2*(2+1)=6 for 4x4, 1*(5+1)=6 for 2x10).
    base_row = [1, 54] + [58] * 6 + [55, 7, 8]
    full_ids = mx.array([base_row + [9, 11], base_row + [9, 11]], dtype=mx.int32)
    prefill_ids = full_ids[:, :11]
    step1_ids = full_ids[:, 11:12]
    step2_ids = full_ids[:, 12:13]

    # Full single-pass multimodal reference
    ref_logits = model(full_ids, pixel_values=pv, image_grid_thw=grid_arr).logits
    mx.eval(ref_logits)

    # Batched prefill -> cached decode without explicit rope_deltas
    cache = model.make_cache()
    pre_logits = model(
        prefill_ids, pixel_values=pv, image_grid_thw=grid_arr, cache=cache
    ).logits
    assert cache[0].engram_history.rope_deltas == expected_deltas
    assert len(cache[0].engram_history.last_t_positions) == 2

    # Clone and disk round-trip before decode to verify per-row metadata survives both
    cloned = apc._clone_prompt_cache_for_apc(cache)
    assert cloned is not None
    cloned_engram = model.language_model.model._find_engram_history(cloned)
    assert cloned_engram is not None
    assert cloned_engram.rope_deltas == expected_deltas
    assert cloned_engram.last_t_positions == cache[0].engram_history.last_t_positions

    store = apc.DiskBlockStore(
        tmp_path / f"batch_apc_{expected_deltas[0]}_{expected_deltas[1]}",
        namespace="hy41_batch",
    )
    try:
        assert store.save_exact_cache(
            999, prefill_ids[0].tolist(), 0, cache, synchronous=True
        )
        loaded = store.load_exact_cache(999)
        assert loaded is not None
        _, _, disk_cache = loaded
    finally:
        store.close()
    disk_engram = model.language_model.model._find_engram_history(disk_cache)
    assert disk_engram is not None
    assert disk_engram.rope_deltas == expected_deltas
    assert disk_engram.last_t_positions == cache[0].engram_history.last_t_positions

    # Disk restore must preserve HyV4FlashRotatingKVCache subclass and per-row M-RoPE metadata
    assert isinstance(disk_cache[1], HyV4FlashRotatingKVCache)
    assert isinstance(disk_cache[2], HyV4FlashRotatingKVCache)
    assert disk_cache[1].rope_deltas == expected_deltas
    assert disk_cache[1].has_mrope is True
    assert disk_cache[1].last_t_positions == cache[1].last_t_positions

    # Extract each individual row before advancing original, cloned, and disk-restored caches
    extracted_caches = [[c.extract(row_idx) for c in cache] for row_idx in range(2)]
    disk_extracted_caches = [
        [c.extract(row_idx) for c in disk_cache] for row_idx in range(2)
    ]
    neg_orig_extracted = [c.extract(-1) for c in cache]
    neg_clone_extracted = [c.extract(-1) for c in cloned]
    for row_idx in range(2):
        assert extracted_caches[row_idx][0].engram_history.rope_deltas == (
            expected_deltas[row_idx],
        )
        assert extracted_caches[row_idx][0].engram_history.last_t_positions == (
            cache[0].engram_history.last_t_positions[row_idx],
        )
        assert extracted_caches[row_idx][1].rope_deltas == (expected_deltas[row_idx],)
        assert isinstance(disk_extracted_caches[row_idx][1], HyV4FlashRotatingKVCache)
        assert disk_extracted_caches[row_idx][1].rope_deltas == (
            expected_deltas[row_idx],
        )

    # Advance original, cloned, and disk caches by 2 decode steps
    dec1 = model(step1_ids, cache=cache).logits
    dec2 = model(step2_ids, cache=cache).logits
    got_batched = mx.concatenate([pre_logits, dec1, dec2], axis=1)

    c_dec1 = model(step1_ids, cache=cloned).logits
    c_dec2 = model(step2_ids, cache=cloned).logits
    d_dec1 = model(step1_ids, cache=disk_cache).logits
    d_dec2 = model(step2_ids, cache=disk_cache).logits
    mx.eval(got_batched, c_dec1, c_dec2, d_dec1, d_dec2)

    for row_idx in range(2):
        row_diff = float(
            mx.max(
                mx.abs(
                    got_batched[row_idx].astype(mx.float32)
                    - ref_logits[row_idx].astype(mx.float32)
                )
            ).item()
        )
        assert (
            row_diff < 1e-5
        ), f"Batched decode row {row_idx} drift={row_diff} for grids={grids}"

    assert (
        float(mx.max(mx.abs(c_dec1 - dec1)).item()) == 0.0
        and float(mx.max(mx.abs(c_dec2 - dec2)).item()) == 0.0
    )
    assert (
        float(mx.max(mx.abs(d_dec1 - dec1)).item()) == 0.0
        and float(mx.max(mx.abs(d_dec2 - dec2)).item()) == 0.0
    )

    # Extracted single-row caches from original, disk-restored, and extract(-1) must match full forward
    for row_idx in range(2):
        for label, ec in (
            ("orig_extract", extracted_caches[row_idx]),
            ("disk_extract", disk_extracted_caches[row_idx]),
        ):
            e_dec1 = model(step1_ids[row_idx : row_idx + 1], cache=ec).logits
            e_dec2 = model(step2_ids[row_idx : row_idx + 1], cache=ec).logits
            mx.eval(e_dec1, e_dec2)
            e_diff = float(
                mx.max(
                    mx.abs(
                        mx.concatenate([e_dec1, e_dec2], axis=1).astype(mx.float32)
                        - ref_logits[row_idx : row_idx + 1, 11:, :].astype(mx.float32)
                    )
                ).item()
            )
            assert e_diff < 1e-5, f"{label} row {row_idx} decode drift={e_diff}"

    # Negative index extract(-1) on both original cache and APC clone must match row 1 identically
    ref_row1_dec = ref_logits[1:2, 11:, :].astype(mx.float32)
    for label, neg_c in (
        ("orig_extract_-1", neg_orig_extracted),
        ("clone_extract_-1", neg_clone_extracted),
    ):
        n_dec1 = model(step1_ids[1:2], cache=neg_c).logits
        n_dec2 = model(step2_ids[1:2], cache=neg_c).logits
        mx.eval(n_dec1, n_dec2)
        n_diff = float(
            mx.max(
                mx.abs(
                    mx.concatenate([n_dec1, n_dec2], axis=1).astype(mx.float32)
                    - ref_row1_dec
                )
            ).item()
        )
        assert n_diff < 1e-5, f"{label} decode drift={n_diff}"


def test_disk_restore_preserves_rotating_cache_mrope_without_engram(tmp_path):
    """DiskBlockStore must preserve HyV4FlashRotatingKVCache subclass & M-RoPE metadata when engram_layer_ids=[]."""
    cfg_dict = _tiny_multimodal_config_dict(patch_size=8, max_image_size=64)
    cfg_dict["text_config"]["engram_layer_ids"] = []
    cfg_dict["text_config"]["engram_layer_head_vocab_sizes"] = {}
    cfg = ModelConfig.from_dict(cfg_dict)
    raw = _make_random_raw_weights(cfg, seed=707)

    model = Model(cfg)
    model.load_weights(list(model.sanitize(raw).items()), strict=True)
    mx.eval(model.parameters())

    rng = np.random.default_rng(53)
    pv = mx.array(rng.standard_normal((16, 3 * 8 * 8)).astype(np.float32) * 0.3)
    grid = mx.array([[1, 4, 4]], dtype=mx.int32)
    full_ids = mx.array([[1, 54] + [58] * 6 + [55, 7, 8, 9]], dtype=mx.int32)
    prefill_ids = full_ids[:, :11]
    next_id = full_ids[:, 11:12]

    ref_logits = model(full_ids, pixel_values=pv, image_grid_thw=grid).logits
    mx.eval(ref_logits)

    cache = model.make_cache()
    assert model.language_model.model._find_engram_history(cache) is None
    model(prefill_ids, pixel_values=pv, image_grid_thw=grid, cache=cache)
    assert isinstance(cache[1], HyV4FlashRotatingKVCache)
    assert (
        cache[1].rope_deltas,
        cache[1].has_mrope,
        cache[1].last_t_positions,
    ) == ((-3,), True, (7,))

    store = apc.DiskBlockStore(tmp_path / "apc_no_engram", namespace="hy41_no_engram")
    try:
        assert store.save_exact_cache(
            888, prefill_ids[0].tolist(), 0, cache, synchronous=True
        )
        loaded = store.load_exact_cache(888)
        assert loaded is not None
        _, _, disk_cache = loaded
    finally:
        store.close()

    assert isinstance(disk_cache[1], HyV4FlashRotatingKVCache)
    assert isinstance(disk_cache[2], HyV4FlashRotatingKVCache)
    assert (
        disk_cache[1].rope_deltas,
        disk_cache[1].has_mrope,
        disk_cache[1].last_t_positions,
    ) == ((-3,), True, (7,))

    disk_next = model(next_id, cache=disk_cache).logits
    mx.eval(disk_next)
    diff = float(
        mx.max(
            mx.abs(
                disk_next.astype(mx.float32)
                - ref_logits[:, 11:12, :].astype(mx.float32)
            )
        ).item()
    )
    assert diff < 1e-5, f"Disk restore without Engram drift={diff}"


def test_compressed_indexer_cache_extract_negative_index_and_bounds():
    """CompressedIndexerCache.extract must support negative indices and reject out-of-bounds rows (with or without compressed_keys)."""
    rng = np.random.default_rng(61)

    # 1. Tail-only (compressed_keys is None, e.g. fewer than compress_ratio tokens cached)
    tail_only = CompressedIndexerCache(compress_ratio=4)
    tail_only.tail_keys = mx.array(rng.standard_normal((2, 3, 16)).astype(np.float32))
    tail_only.tail_cos = mx.array(rng.standard_normal((2, 3, 8)).astype(np.float32))
    tail_only.tail_sin = mx.array(rng.standard_normal((2, 3, 8)).astype(np.float32))
    tail_only.offset = 3

    neg_tail = tail_only.extract(-1)
    pos_tail = tail_only.extract(1)
    assert neg_tail.compressed_keys is None
    assert neg_tail.tail_keys.shape == (1, 3, 16)
    assert bool(mx.array_equal(neg_tail.tail_keys, pos_tail.tail_keys).item())
    assert bool(mx.array_equal(neg_tail.tail_cos, pos_tail.tail_cos).item())
    assert bool(mx.array_equal(neg_tail.tail_sin, pos_tail.tail_sin).item())
    with pytest.raises(IndexError):
        tail_only.extract(2)
    with pytest.raises(IndexError):
        tail_only.extract(-3)

    # 2. Both compressed_keys and tail arrays populated
    full = CompressedIndexerCache(compress_ratio=4)
    full.compressed_keys = mx.array(rng.standard_normal((2, 2, 16)).astype(np.float32))
    full.tail_keys = mx.array(rng.standard_normal((2, 1, 16)).astype(np.float32))
    full.tail_cos = mx.array(rng.standard_normal((2, 1, 8)).astype(np.float32))
    full.tail_sin = mx.array(rng.standard_normal((2, 1, 8)).astype(np.float32))
    full.offset = 9

    neg_full = full.extract(-1)
    pos_full = full.extract(1)
    assert neg_full.compressed_keys.shape == (1, 2, 16)
    assert neg_full.tail_keys.shape == (1, 1, 16)
    assert bool(
        mx.array_equal(neg_full.compressed_keys, pos_full.compressed_keys).item()
    )
    assert bool(mx.array_equal(neg_full.tail_keys, pos_full.tail_keys).item())
    with pytest.raises(IndexError):
        full.extract(2)
    with pytest.raises(IndexError):
        full.extract(-3)

    # 3. Empty cache
    empty = CompressedIndexerCache(compress_ratio=4)
    assert empty.extract(-1).compressed_keys is None
    with pytest.raises(IndexError):
        empty.extract(1)
    with pytest.raises(IndexError):
        empty.extract(-2)


@pytest.mark.parametrize("prefill_step_size", [None, 5])
def test_left_padded_multimodal_generation_parity_and_engram_left_pad(
    prefill_step_size,
):
    """Left-padded multimodal generate_step() must match unpadded tokens/logprobs and record engram_history.left_pad == 2."""
    cfg = ModelConfig.from_dict(
        _tiny_multimodal_config_dict(patch_size=8, max_image_size=64)
    )
    raw = _make_random_raw_weights(cfg, seed=606)
    model = Model(cfg)
    model.load_weights(list(model.sanitize(raw).items()), strict=True)
    mx.eval(model.parameters())
    assert model.language_model.uses_token_padding_mask is True

    rng = np.random.default_rng(41)
    pv = mx.array(rng.standard_normal((24, 3 * 8 * 8)).astype(np.float32) * 0.35)
    grid = mx.array([[1, 4, 6]], dtype=mx.int32)
    pad = cfg.text_config.engram_pad_id

    unpadded_ids = mx.array([[1, 4, 54] + [58] * 8 + [55, 7, 8, 9, 11]], dtype=mx.int32)
    padded_ids = mx.concatenate(
        [mx.full((1, 2), pad, dtype=mx.int32), unpadded_ids], axis=1
    )
    padded_mask = mx.concatenate(
        [mx.zeros((1, 2), dtype=mx.int32), mx.ones_like(unpadded_ids)], axis=1
    )

    unpadded_cache = model.make_cache()
    unpadded_out = list(
        generate_step(
            unpadded_ids,
            model,
            pixel_values=pv,
            mask=None,
            image_grid_thw=grid,
            max_tokens=4,
            temperature=0.0,
            prefill_step_size=prefill_step_size,
            prompt_cache=unpadded_cache,
        )
    )

    padded_cache = model.make_cache()
    padded_out = list(
        generate_step(
            padded_ids,
            model,
            pixel_values=pv,
            mask=padded_mask,
            image_grid_thw=grid,
            max_tokens=4,
            temperature=0.0,
            prefill_step_size=prefill_step_size,
            prompt_cache=padded_cache,
        )
    )

    assert padded_cache[0].engram_history.left_pad == 2
    assert [tok for tok, _ in padded_out] == [tok for tok, _ in unpadded_out]
    max_lp_diff = max(
        float(mx.max(mx.abs(p_lp.astype(mx.float32) - u_lp.astype(mx.float32))).item())
        for (_, u_lp), (_, p_lp) in zip(unpadded_out, padded_out)
    )
    assert (
        max_lp_diff < 1e-5
    ), f"Left-padded multimodal generate_step logprob diff={max_lp_diff} (step={prefill_step_size})"


def test_narrow_image_smart_resize_matches_upstream_grids():
    """Narrow images at half a factor must match upstream HYV4VLImageProcessorPil grids."""
    ip = HYV4FlashImageProcessor(
        min_pixels=4096,
        max_pixels=4194304,
        patch_size=16,
        merge_size=2,
        image_mean=(0.5, 0.5, 0.5),
        image_std=(0.5, 0.5, 0.5),
    )

    assert smart_resize(16, 160, factor=32, min_pixels=4096, max_pixels=4194304) == (
        32,
        224,
    )
    assert smart_resize(128, 16, factor=32, min_pixels=4096, max_pixels=4194304) == (
        192,
        32,
    )

    img_wide = Image.fromarray(np.full((16, 160, 3), 100, dtype=np.uint8))
    img_tall = Image.fromarray(np.full((128, 16, 3), 100, dtype=np.uint8))
    out_wide = ip(images=[img_wide], return_tensors="np")
    out_tall = ip(images=[img_tall], return_tensors="np")
    assert out_wide["image_grid_thw"].tolist() == [[1, 2, 14]]
    assert out_tall["image_grid_thw"].tolist() == [[1, 12, 2]]

    try:
        from transformers.models.hy_v4_vl.image_processing_pil_hy_v4_vl import (
            HYV4VLImageProcessorPil,
        )
    except ImportError:
        return

    hf_ip = HYV4VLImageProcessorPil(
        min_pixels=4096,
        max_pixels=4194304,
        patch_size=16,
        merge_size=2,
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
    )
    for img, got in ((img_wide, out_wide), (img_tall, out_tall)):
        hf_out = hf_ip(images=[img], return_tensors="np")
        assert np.array_equal(got["image_grid_thw"], hf_out["image_grid_thw"])
        assert (
            float(np.max(np.abs(got["pixel_values"] - hf_out["pixel_values"]))) < 1e-6
        )
