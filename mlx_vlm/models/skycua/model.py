"""Pure-MLX SkyCUA-27B dual-speed policy wrapper over mlx_vlm.models.qwen3_5."""

from __future__ import annotations

import json
import math
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn

from .config import (
    NON_PRECISION,
    SkyCUAPolicyConfig,
)
from .heads import (
    SkyCUAHeads,
    UnifiedHeads,
    map_pt_head_key_to_mlx,
    pre_merger_rows,
)
from .lora import (
    ToggleableLoRALinear,
    attach_lora_adapters,
    lora_disabled,
)
from .protocol import (
    ENDOFTEXT_ID,
    IMAGE_PAD_ID,
    IM_END_ID,
    VISION_START_ID,
    UnifiedAction,
    action_support,
    decode_writer_result,
    writer_prefix_ids,
)
from .routing import extract_gate_features, gate_scores, repeated_action


# ---------------------------------------------------------------------------
# Pure-MLX Vision + Pre-Merger & Multi-Image M-RoPE Helpers
# ---------------------------------------------------------------------------


def encode_vision_with_pre_merger(
    vision_tower: nn.Module,
    pixel_values: mx.array,
    grid_thw: mx.array,
) -> Tuple[mx.array, mx.array]:
    """Run Qwen3.5 VisionModel and return (post_merger, pre_merger_flat).

    Compatible with both patched VisionModel(return_pre_merger=True) and
    upstream mlx_vlm 0.4.0 VisionModel without duplicating weights.
    """
    import inspect

    dtype = vision_tower.patch_embed.proj.weight.dtype
    if "return_pre_merger" in inspect.signature(vision_tower.__call__).parameters:
        merged, _, pre_merger = vision_tower(
            pixel_values.astype(dtype),
            grid_thw,
            return_pre_merger=True,
        )
        return merged, pre_merger
    hidden_states = vision_tower.patch_embed(pixel_values.astype(dtype))
    pos_embeds = vision_tower.fast_pos_embed_interpolate(grid_thw)
    hidden_states = hidden_states + pos_embeds
    rotary_pos_emb = vision_tower.rot_pos_emb(grid_thw)

    seq_len = hidden_states.shape[0]
    hidden_states = hidden_states.reshape(seq_len, -1)
    rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)

    cu_seqlens = []
    for i in range(int(grid_thw.shape[0])):
        n_tok = grid_thw[i, 1] * grid_thw[i, 2]
        cu_seqlens.append(mx.repeat(n_tok, grid_thw[i, 0]))
    cu_seqlens = mx.pad(
        mx.cumsum(mx.concatenate(cu_seqlens).astype(mx.int32), axis=0),
        (1, 0),
        mode="constant",
        constant_values=0,
    )

    for blk in vision_tower.blocks:
        hidden_states = blk(
            hidden_states, cu_seqlens=cu_seqlens, rotary_pos_emb=rotary_pos_emb
        )
    pre_merger = hidden_states
    post_merger = vision_tower.merger(hidden_states)
    return post_merger, pre_merger


def compute_mrope_position_ids(
    input_ids: mx.array,
    image_grid_thw: Optional[mx.array],
    *,
    spatial_merge_size: int = 2,
    image_token_id: int = IMAGE_PAD_ID,
    vision_start_token_id: int = VISION_START_ID,
) -> mx.array:
    """Compute exact Qwen3.5/3.8 [3, 1, L] M-RoPE position_ids for 1..10 images.

    Fixes the multi-image ``mx.sum(vision_start_indices)`` bug in mlx_vlm 0.4.0.
    """
    seq_tokens = input_ids[0].tolist()
    seq_len = len(seq_tokens)
    if image_grid_thw is None or int(image_grid_thw.shape[0]) == 0:
        idx = mx.arange(seq_len, dtype=mx.int32).reshape(1, 1, seq_len)
        return mx.broadcast_to(idx, (3, 1, seq_len))

    grids = image_grid_thw.tolist()
    # Count images directly by scanning vision_start markers.
    n_images = sum(
        1
        for i in range(seq_len - 1)
        if seq_tokens[i] == vision_start_token_id and seq_tokens[i + 1] == image_token_id
    )
    if n_images != len(grids):
        raise ValueError(
            f"Image marker count ({n_images}) != image_grid_thw rows ({len(grids)})"
        )

    pos_chunks: List[mx.array] = []
    st = 0
    for t, h, w in grids:
        t, h, w = int(t), int(h), int(w)
        ed = seq_tokens.index(image_token_id, st)
        text_len = ed - st
        st_idx = int(mx.max(pos_chunks[-1]).item()) + 1 if pos_chunks else 0
        if text_len > 0:
            t_pos = mx.arange(text_len, dtype=mx.int32).reshape(1, text_len) + st_idx
            pos_chunks.append(mx.broadcast_to(t_pos, (3, text_len)))
        llm_t, llm_h, llm_w = t, h // spatial_merge_size, w // spatial_merge_size
        base = text_len + st_idx
        t_idx = mx.broadcast_to(mx.arange(llm_t, dtype=mx.int32).reshape(llm_t, 1), (llm_t, llm_h * llm_w)).reshape(-1)
        h_idx = mx.broadcast_to(mx.arange(llm_h, dtype=mx.int32).reshape(1, llm_h, 1), (llm_t, llm_h, llm_w)).reshape(-1)
        w_idx = mx.broadcast_to(mx.arange(llm_w, dtype=mx.int32).reshape(1, 1, llm_w), (llm_t, llm_h, llm_w)).reshape(-1)
        pos_chunks.append(mx.stack([t_idx, h_idx, w_idx], axis=0) + base)
        st = ed + llm_t * llm_h * llm_w

    if st < seq_len:
        st_idx = int(mx.max(pos_chunks[-1]).item()) + 1 if pos_chunks else 0
        rem = seq_len - st
        t_pos = mx.arange(rem, dtype=mx.int32).reshape(1, rem) + st_idx
        pos_chunks.append(mx.broadcast_to(t_pos, (3, rem)))

    return mx.concatenate(pos_chunks, axis=1).reshape(3, 1, seq_len)


def rotate_half_mx(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def apply_partial_mrope(
    x: mx.array, cos: mx.array, sin: mx.array
) -> mx.array:
    """Apply partial rotary embedding to prefix dims matching SkyCUA _rotate."""
    rot_dim = int(cos.shape[-1])
    x_rot = x[..., :rot_dim]
    x_pass = x[..., rot_dim:]
    rotated = (x_rot * cos) + (rotate_half_mx(x_rot) * sin)
    return mx.concatenate([rotated, x_pass], axis=-1)


def promote_gdn_fp32(language_model: nn.Module) -> Tuple[int, int]:
    """Promote linear_attn.A_log AND linear_attn.norm.weight to FP32.

    Returns (num_A_log_promoted, num_norm_promoted).
    """
    n_a = 0
    n_norm = 0
    for layer in language_model.layers:
        gdn = getattr(layer, "linear_attn", None)
        if gdn is None:
            continue
        if gdn.A_log.dtype != mx.float32:
            gdn.A_log = gdn.A_log.astype(mx.float32)
            n_a += 1
        if gdn.norm.weight.dtype != mx.float32:
            gdn.norm.weight = gdn.norm.weight.astype(mx.float32)
            n_norm += 1
    return n_a, n_norm


# ---------------------------------------------------------------------------
# Fast-Path Full-Attention Layer Call with Q/K Tap & Bidirectional Prefix
# ---------------------------------------------------------------------------


def _full_attn_forward_with_tap(
    attn: nn.Module,
    x: mx.array,
    *,
    mask: Optional[mx.array],
    cache: Any,
    position_ids: mx.array,
    position_embeddings: Optional[Tuple[mx.array, mx.array]] = None,
    tap_action_pos: Optional[int] = None,
    tap_image_positions: Optional[mx.array] = None,
) -> Tuple[mx.array, Optional[Tuple[mx.array, mx.array, mx.array, mx.array]]]:
    """Run Qwen3_5Attention while optionally capturing pre-RoPE normed Q/K."""
    B, L, _ = x.shape
    q_proj_out = attn.q_proj(x)
    queries, gate = mx.split(
        q_proj_out.reshape(B, L, attn.num_attention_heads, -1), 2, axis=-1
    )
    gate = gate.reshape(B, L, -1)

    keys = attn.k_proj(x)
    values = attn.v_proj(x)

    q_normed = attn.q_norm(queries)  # [B, L, Hq, D]
    k_normed = attn.k_norm(keys.reshape(B, L, attn.num_key_value_heads, -1))  # [B, L, Hkv, D]

    cos, sin = (
        position_embeddings
        if position_embeddings is not None
        else attn.rotary_emb(values, position_ids)
    )

    tap = None
    if tap_action_pos is not None and tap_image_positions is not None:
        q_act = q_normed[0, tap_action_pos]  # [Hq, D]
        k_img = mx.take(k_normed[0], tap_image_positions, axis=0)  # [P, Hkv, D]
        tap = (
            q_act,
            k_img,
            cos[0, tap_action_pos],  # [rot_dim]
            mx.take(cos[0], tap_image_positions, axis=0),  # [P, rot_dim]
            sin[0, tap_action_pos],
            mx.take(sin[0], tap_image_positions, axis=0),
        )

    queries_t = q_normed.transpose(0, 2, 1, 3)
    keys_t = k_normed.transpose(0, 2, 1, 3)
    values_t = values.reshape(B, L, attn.num_key_value_heads, -1).transpose(0, 2, 1, 3)

    # Match mlx_vlm apply_multimodal_rotary_pos_emb (unsqueeze dim=1)
    q_rot = apply_partial_mrope(queries_t, cos[:, None, :, :], sin[:, None, :, :])
    k_rot = apply_partial_mrope(keys_t, cos[:, None, :, :], sin[:, None, :, :])

    if cache is not None:
        k_rot, values_t = cache.update_and_fetch(k_rot, values_t)

    output = mx.fast.scaled_dot_product_attention(
        q_rot, k_rot, values_t, scale=attn.scale, mask=mask
    )
    output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
    return attn.o_proj(output * mx.sigmoid(gate)), tap


def compute_action_attention_logits(
    taps: Sequence[Tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]],
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> mx.array:
    """Compute FP32 [layers * num_q_heads, num_patches] scores matching ActionAttention.logits."""
    groups = num_q_heads // num_kv_heads
    scaling = head_dim**-0.5
    per_layer = []
    for q_act, k_img, cos_q, cos_k, sin_q, sin_k in taps:
        # Match PyTorch native rotary rounding before FP32 matmul.
        q_r = apply_partial_mrope(q_act, cos_q.astype(q_act.dtype)[None, :], sin_q.astype(q_act.dtype)[None, :]).astype(mx.float32)
        k_r = apply_partial_mrope(k_img, cos_k.astype(k_img.dtype)[:, None, :], sin_k.astype(k_img.dtype)[:, None, :]).astype(mx.float32)
        # q_r: [Hq, D] -> [Hkv, groups, D]; k_r: [P, Hkv, D] -> [Hkv, D, P]
        q_g = q_r.reshape(num_kv_heads, groups, head_dim)
        k_t = k_r.transpose(1, 2, 0)
        scores = (q_g @ k_t).reshape(num_q_heads, -1) * scaling
        per_layer.append(scores)
    return mx.concatenate(per_layer, axis=0)


# ---------------------------------------------------------------------------
# Fast-Path GDN Forward with Optional FP32 Recurrent State Preservation
# ---------------------------------------------------------------------------


def _gdn_forward_fp32_state(
    gdn: nn.Module,
    inputs: mx.array,
    *,
    mask: Optional[mx.array],
    cache: Any,
    fp32_state: bool = True,
) -> mx.array:
    """Run Qwen3_5GatedDeltaNet honoring mamba_ssm_dtype=float32 recurrent state.

    Matches upstream mlx-vlm qwen3_5/language.py L2-norm eps scaling (1e-6 / head_k_dim)
    and prefers the packed Dk=128 FP32-state Metal kernel when available.
    """
    try:
        from mlx_vlm.models.qwen3_5.gated_delta import gated_delta_update as _gdu
        from mlx_vlm.models.activations import swiglu

        has_fp32_state_kernel = True
    except ImportError:
        from mlx_lm.models.gated_delta import gated_delta_update as _gdu
        from mlx_lm.models.activations import swiglu

        has_fp32_state_kernel = False

    B, S, _ = inputs.shape
    mixed_qkv = gdn.in_proj_qkv(inputs)
    z = gdn.in_proj_z(inputs).reshape(B, S, -1, gdn.head_v_dim)
    b = gdn.in_proj_b(inputs)
    a = gdn.in_proj_a(inputs)

    if cache is not None and cache[0] is not None:
        conv_state = cache[0]
        if conv_state.shape[0] != B:
            conv_state = mx.zeros(
                (B, gdn.conv_kernel_size - 1, gdn.conv_dim), dtype=inputs.dtype
            )
    else:
        conv_state = mx.zeros(
            (B, gdn.conv_kernel_size - 1, gdn.conv_dim), dtype=inputs.dtype
        )

    if mask is not None and mask.shape[0] == B:
        mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)
    else:
        mask = None

    conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
    if cache is not None:
        cache[0] = conv_input[:, -(gdn.conv_kernel_size - 1) :]
    conv_out = nn.silu(gdn.conv1d(conv_input))

    q, k, v = [
        t.reshape(B, S, h, d)
        for t, h, d in zip(
            mx.split(conv_out, [gdn.key_dim, 2 * gdn.key_dim], -1),
            [gdn.num_k_heads, gdn.num_k_heads, gdn.num_v_heads],
            [gdn.head_k_dim, gdn.head_k_dim, gdn.head_v_dim],
        )
    ]

    state = cache[1] if cache is not None else None
    if state is not None and state.shape[0] != B:
        state = None

    inv_scale = k.shape[-1] ** -0.5
    l2_eps = 1e-6 / k.shape[-1]
    if fp32_state and has_fp32_state_kernel:
        # Latest mlx-vlm gated_delta keeps FP32 state/gate while accepting BF16 q/k/v
        # directly via its packed Dk=128 SIMD-group Metal kernel.
        q = (inv_scale**2) * mx.fast.rms_norm(q, None, l2_eps)
        k = inv_scale * mx.fast.rms_norm(k, None, l2_eps)
        sf = state.astype(mx.float32) if state is not None else None
        out, new_state = _gdu(
            q,
            k,
            v,
            a,
            b,
            gdn.A_log.astype(mx.float32),
            gdn.dt_bias.astype(mx.float32),
            sf,
            mask,
            use_kernel=True,
        )
    elif fp32_state:
        qf = (inv_scale**2) * mx.fast.rms_norm(q.astype(mx.float32), None, l2_eps)
        kf = inv_scale * mx.fast.rms_norm(k.astype(mx.float32), None, l2_eps)
        vf = v.astype(mx.float32)
        af = a.astype(mx.float32)
        bf = b.astype(mx.float32)
        sf = state.astype(mx.float32) if state is not None else None
        out, new_state = _gdu(
            qf,
            kf,
            vf,
            af,
            bf,
            gdn.A_log.astype(mx.float32),
            gdn.dt_bias.astype(mx.float32),
            sf,
            mask,
            use_kernel=True,
        )
        out = out.astype(inputs.dtype)
    else:
        q = (inv_scale**2) * mx.fast.rms_norm(q, None, l2_eps)
        k = inv_scale * mx.fast.rms_norm(k, None, l2_eps)
        out, new_state = _gdu(
            q,
            k,
            v,
            a,
            b,
            gdn.A_log,
            gdn.dt_bias,
            state,
            mask,
            use_kernel=True,
        )

    if cache is not None:
        cache[1] = new_state

    # FP32 RMSNormGated matching SkyCUA linear_attn.norm (fp32 weight).
    out_norm = mx.fast.rms_norm(
        out.astype(mx.float32), gdn.norm.weight.astype(mx.float32), gdn.norm.eps
    ).astype(inputs.dtype)
    out_gated = swiglu(z, out_norm)
    return gdn.out_proj(out_gated.reshape(B, S, -1))


# ---------------------------------------------------------------------------
# Unified Result Container
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FastPrediction:
    action: UnifiedAction
    op_idx: int
    op_logits: mx.array
    spatial_logits: Tuple[mx.array, ...]
    entropy: float
    uncertainty: float
    runtime_features: mx.array
    writer_tokens: Tuple[int, ...] = ()
    writer_raw: Optional[str] = None
    writer_finish: Optional[str] = None
    vision_ms: float = 0.0
    prefill_ms: float = 0.0
    head_ms: float = 0.0
    decode_ms: float = 0.0
    total_ms: float = 0.0
    input_tokens: int = 0


# ---------------------------------------------------------------------------
# Main Pure-MLX Dual-Speed Model
# ---------------------------------------------------------------------------


class SkyCUAPolicyModel:
    """Dual-speed SkyCUA-27B runtime built directly on mlx_vlm's qwen3_5.Model."""

    def __init__(
        self,
        backbone: nn.Module,
        config: SkyCUAPolicyConfig,
        *,
        policy_weights: Optional[Dict[str, mx.array]] = None,
        fp32_gdn_state: bool = True,
    ):
        self.backbone = backbone
        self.config = config
        self.fp32_gdn_state = fp32_gdn_state

        lm = backbone.language_model
        text_cfg = lm.args
        vis_cfg = backbone.config.vision_config
        self.num_q_heads = int(text_cfg.num_attention_heads)
        self.num_kv_heads = int(text_cfg.num_key_value_heads)
        self.head_dim = int(text_cfg.head_dim or (text_cfg.hidden_size // self.num_q_heads))
        self.vision_width = int(vis_cfg.hidden_size)
        self.spatial_merge_size = int(vis_cfg.spatial_merge_size)

        # Promote GDN A_log and linear_attn.norm.weight strictly to FP32.
        promote_gdn_fp32(lm)

        # Learned FP32 latent & action slot tables.
        self.latent_slots = mx.zeros((32, config.hidden_size), dtype=mx.float32)
        self.action_slots = mx.zeros((1, config.hidden_size), dtype=mx.float32)

        # Policy heads (FP32).
        if config.format_version == "legacy" and config.action_version == 3 and policy_weights is not None and "heads.refusal.0.weight" in policy_weights:
            self.heads: SkyCUAHeads = SkyCUAHeads(config, self.num_q_heads, self.vision_width)
        else:
            self.heads = UnifiedHeads(config, self.num_q_heads, self.vision_width)

        # Attach toggleable FP32 LoRA adapters to exact 298 target layers.
        self.adapters: List[ToggleableLoRALinear] = []
        self._merged_fast_only = False
        if config.stage == "1b":
            self.adapters = attach_lora_adapters(
                lm,
                config.lora_targets(),
                r=config.lora_rank,
                alpha=config.lora_alpha,
                weights=policy_weights,
            )

        if policy_weights is not None:
            self._load_slots_and_heads(policy_weights)

    def merge_lora_for_fast_serve(self) -> "SkyCUAPolicyModel":
        """Fold FP32 LoRA into BF16 base weights for zero-adapter-overhead fast serving.

        Matches Accio-org/SkyCUA ``merge_lora_for_fast_serve()``. Disables ``native_route``.
        """
        if self._merged_fast_only or not self.adapters:
            return self
        from .lora import merge_lora_into_language_model

        merge_lora_into_language_model(
            self.backbone.language_model, self.config.lora_targets()
        )
        self.adapters = []
        self._merged_fast_only = True
        return self

    def set_fast_lora_bf16(self, enabled: bool = True) -> "SkyCUAPolicyModel":
        """Toggle cached BF16 LoRA compute (keeps FP32 master weights).

        Useful for 4-bit/8-bit quantized backbones where LoRA cannot be merged into
        QuantizedLinear weights. Default remains exact FP32 LoRA accumulation.
        """
        if not self.adapters:
            return self
        from .lora import set_lora_compute_dtype

        set_lora_compute_dtype(self.adapters, mx.bfloat16 if enabled else mx.float32)
        return self

    def _load_slots_and_heads(self, weights: Dict[str, mx.array]) -> None:
        if "latent_slots.weight" not in weights or "action_slots.weight" not in weights:
            raise KeyError("Missing latent_slots.weight or action_slots.weight in policy weights")
        self.latent_slots = weights["latent_slots.weight"].astype(mx.float32)
        self.action_slots = weights["action_slots.weight"].astype(mx.float32)

        # Build exact translated head weight dict and verify strict completeness.
        head_updates = []
        seen_pt_head_keys = set()
        for k, v in weights.items():
            if k.startswith("heads."):
                seen_pt_head_keys.add(k)
                rel = k[len("heads.") :]
                mlx_rel = map_pt_head_key_to_mlx(rel)
                head_updates.append((mlx_rel, v.astype(mx.float32)))

        if head_updates:
            self.heads.load_weights(head_updates, strict=True)

        # Verify no unhandled non-LoRA policy keys exist.
        expected_prefixes = ("latent_slots.", "action_slots.", "heads.", "backbone.base_model.model.")
        extra = [k for k in weights if not k.startswith(expected_prefixes)]
        if extra:
            raise ValueError(f"Unexpected policy tensor keys: {extra[:5]}")

        mx.eval(self.latent_slots, self.action_slots, self.heads.parameters())

    @contextmanager
    def native_route(self) -> Iterator[None]:
        """Disable fast-path LoRA so slow-path CoT shares the frozen backbone."""
        if self._merged_fast_only:
            raise RuntimeError(
                "Cannot invoke native_route() after merge_lora_for_fast_serve()"
            )
        with lora_disabled(self.adapters):
            yield

    def _run_decoder_layers(
        self,
        h: mx.array,
        position_ids: mx.array,
        cache: List[Any],
        *,
        is_causal: bool,
        tap_action_pos: Optional[int] = None,
        tap_image_positions: Optional[mx.array] = None,
    ) -> Tuple[mx.array, List[Tuple]]:
        lm = self.backbone.language_model.model
        taps: List[Tuple] = []
        fa_mask = "causal" if (is_causal and h.shape[1] > 1) else None
        # Compute shared M-RoPE tables once across all full-attention layers.
        pos_emb = None
        for layer in lm.layers:
            if not layer.is_linear:
                pos_emb = layer.self_attn.rotary_emb(h, position_ids)
                break
        for layer, layer_cache in zip(lm.layers, cache):
            normed = layer.input_layernorm(h)
            if layer.is_linear:
                r = _gdn_forward_fp32_state(
                    layer.linear_attn,
                    normed,
                    mask=None,
                    cache=layer_cache,
                    fp32_state=self.fp32_gdn_state,
                )
            else:
                r, tap = _full_attn_forward_with_tap(
                    layer.self_attn,
                    normed,
                    mask=fa_mask,
                    cache=layer_cache,
                    position_ids=position_ids,
                    position_embeddings=pos_emb,
                    tap_action_pos=tap_action_pos,
                    tap_image_positions=tap_image_positions,
                )
                if tap is not None:
                    taps.append(tap)
            h = h + r
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        return lm.norm(h), taps

    def write_xml_suffix(
        self,
        action: UnifiedAction,
        tokenizer: Any,
        cache: List[Any],
        last_pos: int,
        *,
        max_new_tokens: int = 96,
    ) -> Tuple[Optional[UnifiedAction], List[int], str]:
        """Causal short XML writer for Type / LaunchApp on top of prefix cache."""
        opener = writer_prefix_ids(tokenizer, action.kind, self.config.format_version)
        eos_set = {IM_END_ID, ENDOFTEXT_ID}
        tok_eos = getattr(tokenizer, "eos_token_id", None)
        if tok_eos is not None:
            eos_set.add(int(tok_eos))

        budget = min(int(max_new_tokens), 96)
        if budget <= 0:
            raise ValueError("max_new_tokens must be positive")

        lm = self.backbone.language_model
        cur_ids = mx.array([opener], dtype=mx.int32)
        cur_pos = last_pos
        tokens: List[int] = []
        value = ""

        for _ in range(budget):
            width = int(cur_ids.shape[1])
            pos_1d = mx.arange(cur_pos + 1, cur_pos + 1 + width, dtype=mx.int32)
            pos_3d = mx.broadcast_to(pos_1d.reshape(1, 1, width), (3, 1, width))
            h_in = lm.model.embed_tokens(cur_ids)
            h_out, _ = self._run_decoder_layers(
                h_in, pos_3d, cache, is_causal=True
            )
            cur_pos = int(pos_1d[-1].item())
            logits = lm.lm_head(h_out[0, -1]).astype(mx.float32)
            tok = int(mx.argmax(logits).item())
            tokens.append(tok)
            decoded = decode_writer_result(
                tokenizer,
                tokens,
                eos_ids=tuple(eos_set),
                format_version=self.config.format_version,
            )
            if decoded.finish_reason == "closed":
                value = decoded.text or ""
                break
            if decoded.finish_reason != "unclosed_at_32":
                return None, tokens, decoded.finish_reason
            cur_ids = mx.array([[tok]], dtype=mx.int32)
        else:
            reason = "unclosed_at_96" if budget >= 96 else f"unclosed_at_{budget}"
            return None, tokens, reason

        field_name = "text" if action.kind == "type" else "name"
        return replace(action, **{field_name: value}), tokens, "closed"

    def predict_fast(
        self,
        *,
        input_ids: mx.array,
        pixel_values: mx.array,
        image_grid_thw: mx.array,
        slot_positions: Sequence[int],
        image_positions: Sequence[int],
        grid_hw: Tuple[int, int],
        tokenizer: Any = None,
        domain: str = "desktop",
        observable_state: Optional[Dict[str, Any]] = None,
        capabilities: Optional[Sequence[str]] = None,
        history_actions: Sequence[Any] = (),
        max_steps: int = 25,
        screen_unchanged: bool = False,
        max_writer_tokens: int = 96,
    ) -> FastPrediction:
        """Execute single-forward fast-path action prediction (+ optional XML writer)."""
        t0 = time.perf_counter()
        lm = self.backbone.language_model
        embed = lm.model.embed_tokens(input_ids)

        # 1. Vision encoding + pre-merger capture.
        merged, pre_all = encode_vision_with_pre_merger(
            self.backbone.vision_tower, pixel_values, image_grid_thw
        )
        mx.eval(merged, pre_all)
        t_vis = time.perf_counter()

        # Scatter all image patch embeddings into input sequence.
        all_img_mask = input_ids == IMAGE_PAD_ID
        all_img_mask_3d = mx.broadcast_to(all_img_mask[..., None], embed.shape)
        try:
            from mlx_vlm.models.base import masked_scatter
        except ImportError:
            from mlx_vlm.models.qwen3_vl.qwen3_vl import masked_scatter

        embed = masked_scatter(embed, all_img_mask_3d, merged.astype(embed.dtype))

        # Scatter FP32 latent + action slot embeddings.
        n_lat = self.config.num_latent_slots
        slots = mx.concatenate([self.latent_slots[:n_lat], self.action_slots], axis=0).astype(embed.dtype)
        slot_idx = mx.array(list(slot_positions), dtype=mx.int32)
        action_pos = int(slot_positions[-1])
        # Functional scatter at slot positions for batch=1.
        seq_e = embed[0]
        seq_e = mx.put_along_axis(
            seq_e,
            mx.broadcast_to(slot_idx[:, None], slots.shape),
            slots,
            axis=0,
        )
        embed = seq_e[None]

        # 2. Exact multi-image M-RoPE positions.
        pos_ids = compute_mrope_position_ids(
            input_ids,
            image_grid_thw,
            spatial_merge_size=self.spatial_merge_size,
        )
        img_pos_mx = mx.array(list(image_positions), dtype=mx.int32)

        # 3. Prefix prefill (bidirectional on full-attention, causal on GDN).
        cache = lm.make_cache()
        states, taps = self._run_decoder_layers(
            embed,
            pos_ids,
            cache,
            is_causal=not self.config.prefix_bidir,
            tap_action_pos=action_pos,
            tap_image_positions=img_pos_mx,
        )
        mx.eval(states)
        t_prefill = time.perf_counter()

        # 4. Attention logits + factorized UnifiedHeads.
        attn_logits = compute_action_attention_logits(
            taps,
            num_q_heads=self.num_q_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
        )
        current_patches = grid_hw[0] * grid_hw[1]
        pre_current = pre_merger_rows(pre_all[-current_patches * 4 :], current_patches, self.vision_width)
        h_action = states[0, action_pos]
        vis_current = mx.take(states[0], img_pos_mx, axis=0)

        support = action_support(domain, self.config.action_version, observable_state, capabilities)
        head_out = self.heads.decode_greedy(
            h_action,
            vis_current,
            grid_hw,
            attn_logits,
            pre_current,
            domain=domain,
            support=support,
        )
        action: UnifiedAction = head_out["action"]
        op_logits: mx.array = head_out["op_logits"]
        spatial_logits: Tuple[mx.array, ...] = head_out["spatial_logits"]
        scored_patches = () if action.kind in NON_PRECISION else spatial_logits
        entropy, uncertainty = gate_scores(op_logits, scored_patches)

        op_prob = float(mx.max(mx.softmax(op_logits.astype(mx.float32), axis=-1)).item())
        patch_prob = float(head_out["start"]["patch_prob"].item()) if head_out["start"] is not None else 1.0
        patch_ent = float(head_out["start"]["entropy"].item()) / math.log(max(2, current_patches)) if head_out["start"] is not None else 0.0
        is_loop = repeated_action(history_actions, action.kind)
        rt_feats = extract_gate_features(
            op_prob=op_prob,
            op_entropy=entropy,
            patch_prob=patch_prob,
            patch_entropy=patch_ent,
            is_loop=is_loop,
            loop_count=sum(1 for a in history_actions if a == action.kind),
            step_idx=len(history_actions) + 1,
            max_steps=max_steps,
            screen_unchanged=screen_unchanged,
        )
        t_head = time.perf_counter()

        # 5. Optional short XML writer continuation for type / open_app.
        writer_tokens: List[int] = []
        writer_raw: Optional[str] = None
        writer_finish: Optional[str] = None
        if action.kind in ("type", "open_app") and tokenizer is not None:
            last_pos = int(mx.max(pos_ids).item())
            written, writer_tokens, writer_finish = self.write_xml_suffix(
                action, tokenizer, cache, last_pos, max_new_tokens=max_writer_tokens
            )
            if written is not None:
                action = written
            writer_raw = tokenizer.decode(writer_tokens, skip_special_tokens=False)
        t_end = time.perf_counter()

        return FastPrediction(
            action=action,
            op_idx=int(head_out["op_idx"]),
            op_logits=op_logits,
            spatial_logits=spatial_logits,
            entropy=entropy,
            uncertainty=uncertainty,
            runtime_features=rt_feats,
            writer_tokens=tuple(writer_tokens),
            writer_raw=writer_raw,
            writer_finish=writer_finish,
            vision_ms=(t_vis - t0) * 1000.0,
            prefill_ms=(t_prefill - t_vis) * 1000.0,
            head_ms=(t_head - t_prefill) * 1000.0,
            decode_ms=(t_end - t_head) * 1000.0 if writer_tokens else 0.0,
            total_ms=(t_end - t0) * 1000.0,
            input_tokens=int(input_ids.shape[1]),
        )

    def generate_slow(
        self,
        *,
        input_ids: mx.array,
        pixel_values: mx.array,
        image_grid_thw: mx.array,
        tokenizer: Any,
        max_new_tokens: int = 384,
        temperature: float = 0.0,
    ) -> Tuple[str, List[int], float]:
        """Slow-path CoT generation sharing the exact frozen qwen3_5 backbone (LoRA OFF)."""
        t0 = time.perf_counter()
        lm = self.backbone.language_model
        eos_set = {IM_END_ID, ENDOFTEXT_ID}
        tok_eos = getattr(tokenizer, "eos_token_id", None)
        if tok_eos is not None:
            eos_set.add(int(tok_eos))

        with self.native_route():
            embed = lm.model.embed_tokens(input_ids)
            merged, _ = encode_vision_with_pre_merger(
                self.backbone.vision_tower, pixel_values, image_grid_thw
            )
            all_img_mask = mx.broadcast_to((input_ids == IMAGE_PAD_ID)[..., None], embed.shape)
            try:
                from mlx_vlm.models.base import masked_scatter
            except ImportError:
                from mlx_vlm.models.qwen3_vl.qwen3_vl import masked_scatter

            embed = masked_scatter(embed, all_img_mask, merged.astype(embed.dtype))
            pos_ids = compute_mrope_position_ids(
                input_ids, image_grid_thw, spatial_merge_size=self.spatial_merge_size
            )
            cache = lm.make_cache()
            h_out, _ = self._run_decoder_layers(embed, pos_ids, cache, is_causal=True)
            last_pos = int(mx.max(pos_ids).item())
            logits = lm.lm_head(h_out[0, -1]).astype(mx.float32)

            generated: List[int] = []
            for _ in range(max_new_tokens):
                if temperature <= 0.0:
                    tok = int(mx.argmax(logits).item())
                else:
                    tok = int(mx.random.categorical(logits / temperature).item())
                generated.append(tok)
                if tok in eos_set:
                    break
                next_pos = mx.full((3, 1, 1), last_pos + 1, dtype=mx.int32)
                last_pos += 1
                next_e = lm.model.embed_tokens(mx.array([[tok]], dtype=mx.int32))
                h_step, _ = self._run_decoder_layers(
                    next_e, next_pos, cache, is_causal=True
                )
                logits = lm.lm_head(h_step[0, -1]).astype(mx.float32)

        text = tokenizer.decode(generated, skip_special_tokens=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return text, generated, elapsed_ms


def load_skycua_from_bundle(
    bundle_dir: str | Path,
    *,
    quantize_bits: Optional[int] = None,
    quantize_group_size: int = 64,
    fp32_gdn_state: bool = True,
) -> Tuple[SkyCUAPolicyModel, Any]:
    """Load Accio-Lab/SkyCUA-27B (backbone/ + policy/) directly into pure MLX."""
    from mlx_vlm.utils import load_model
    from transformers import AutoProcessor

    root = Path(bundle_dir)
    backbone_dir = root / "backbone"
    policy_dir = root / "policy"
    policy_cfg = SkyCUAPolicyConfig.from_policy_json(
        json.loads((policy_dir / "config.json").read_text())
    )
    weights_path = policy_dir / "model.safetensors"
    if not weights_path.is_file():
        weights_path = policy_dir / "delta.safetensors"

    # Load Qwen3.5 backbone via mlx_vlm upstream loader (reusing qwen3_5).
    backbone = load_model(backbone_dir, lazy=True)
    promote_gdn_fp32(backbone.language_model)

    if quantize_bits is not None:
        from .quantize import quantize_backbone_in_place

        quantize_backbone_in_place(
            backbone, bits=quantize_bits, group_size=quantize_group_size
        )

    policy_weights = mx.load(str(weights_path))
    model = SkyCUAPolicyModel(
        backbone,
        policy_cfg,
        policy_weights=policy_weights,
        fp32_gdn_state=fp32_gdn_state,
    )
    processor = AutoProcessor.from_pretrained(backbone_dir, local_files_only=True, use_fast=False)
    return model, processor
