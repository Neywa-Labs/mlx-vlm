"""Pure-MLX FP32 SkyCUA action, pointer, attention-router, offset, and refusal heads."""

from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn

from .config import (
    DIRECTIONS,
    FLAGS,
    HOTKEYS,
    KEYS,
    OP_NAMES_V3,
    OP_NAMES_V4,
    SPATIAL_OPS,
    SkyCUAPolicyConfig,
    full_layers,
)
from .geometry import decode_expectation_mx, decode_mx


def _safe_xlogy_sum_neg(p: mx.array) -> mx.array:
    safe_p = mx.where(p > 0, p, mx.ones_like(p))
    return -mx.sum(mx.where(p > 0, p * mx.log(safe_p), mx.zeros_like(p)), axis=-1)


def standardize_maps(logits: mx.array, mask: Optional[mx.array] = None) -> mx.array:
    """Per-head population z-scores (correction=0), variance clamped min=1e-2."""
    x = logits.astype(mx.float32)
    if mask is None:
        mean = mx.mean(x, axis=-1, keepdims=True)
        centered = x - mean
        variance = mx.mean(centered * centered, axis=-1, keepdims=True)
    else:
        mf = mask.astype(mx.float32)
        count = mx.maximum(mx.sum(mf), mx.array(1.0, dtype=mx.float32))
        masked_x = mx.where(mask, x, mx.zeros_like(x))
        mean = mx.sum(masked_x, axis=-1, keepdims=True) / count
        centered = mx.where(mask, x - mean, mx.zeros_like(x))
        variance = mx.sum(centered * centered, axis=-1, keepdims=True) / count
    return centered * mx.rsqrt(mx.maximum(variance, mx.array(1e-2, dtype=mx.float32)))


def gather_3x3_neighbors(
    indices: mx.array,
    grid_hw: Tuple[int, int],
    patch_logits: mx.array,
    z_maps: Optional[mx.array],
    head_count: int,
) -> Tuple[mx.array, mx.array]:
    """Gather detached [S, head_count*9] and [S, 9] neighborhood features in row-major order."""
    height, width = grid_hw
    s = int(indices.shape[0])
    offsets = mx.arange(9, dtype=mx.int32)
    idx = indices.astype(mx.int32)
    rows = idx[:, None] // width + offsets // 3 - 1
    cols = idx[:, None] % width + offsets % 3 - 1
    valid = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    flat = mx.where(valid, rows * width + cols, mx.zeros_like(rows)).reshape(-1)

    local = mx.take(patch_logits.astype(mx.float32), flat, axis=0).reshape(s, 9)
    valid = valid & mx.isfinite(local)
    local = mx.where(valid, local, mx.zeros_like(local))
    valid = valid & valid[:, 4:5]
    rel = mx.clip(local - local[:, 4:5], -10.0, 10.0)
    relative = mx.where(valid, rel, mx.zeros_like(rel))

    if z_maps is None:
        maps = mx.zeros((s, head_count * 9), dtype=mx.float32)
    else:
        # z_maps: [head_count, N] -> transpose to [N, head_count] for row gather
        zm_t = z_maps.astype(mx.float32).T
        gathered = mx.take(zm_t, flat, axis=0).reshape(s, 9, head_count)
        gathered = mx.where(valid[..., None], gathered, mx.zeros_like(gathered))
        maps = gathered.transpose(0, 2, 1).reshape(s, head_count * 9)
    return mx.stop_gradient(maps), mx.stop_gradient(relative)


def spatial_refusal_features(
    logits: mx.array, probabilities: mx.array, entropy: mx.array
) -> mx.array:
    """Five confidence cues matching SkyCUA model.py spatial_refusal_features."""
    k = min(5, int(logits.shape[0]))
    order = mx.argsort(-logits)[:k]
    peak = mx.take(logits, order, axis=0)
    top = mx.take(probabilities, order, axis=0)
    if k > 1:
        second = mx.where(mx.isfinite(peak[1]), peak[1], peak[0])
        margin = (peak[0] - second) / 10.0
    else:
        margin = mx.array(0.0, dtype=mx.float32)
    count = mx.maximum(
        mx.sum(mx.isfinite(logits).astype(mx.float32)),
        mx.array(2.0, dtype=mx.float32),
    )
    return mx.stack(
        [
            mx.clip(peak[0] / 10.0, -10.0, 10.0),
            top[0],
            mx.sum(top),
            entropy / mx.log(count),
            mx.minimum(margin, mx.array(10.0, dtype=mx.float32)),
        ]
    )


def pre_merger_rows(states: mx.array, patches: int, width: int) -> mx.array:
    """Reshape consecutive groups of four ViT pre-merger rows -> [patches, 4, width]."""
    if states.ndim == 3 and states.shape[0] == 1:
        states = states[0]
    if tuple(states.shape) != (patches * 4, width):
        raise ValueError(
            f"Expected {(patches * 4, width)} pre-merger rows, got {tuple(states.shape)}"
        )
    return states.reshape(patches, 4, width)


def _layer_norm_fp32(ln: nn.LayerNorm, x: mx.array) -> mx.array:
    """Pure FP32 LayerNorm matching PyTorch nn.LayerNorm (eps=1e-5)."""
    xf = x.astype(mx.float32)
    mean = mx.mean(xf, axis=-1, keepdims=True)
    diff = xf - mean
    var = mx.mean(diff * diff, axis=-1, keepdims=True)
    out = diff * mx.rsqrt(var + ln.eps)
    if "weight" in ln:
        out = out * ln.weight.astype(mx.float32)
    if "bias" in ln:
        out = out + ln.bias.astype(mx.float32)
    return out


def _linear_fp32(lin: nn.Linear, x: mx.array) -> mx.array:
    out = x.astype(mx.float32) @ lin.weight.astype(mx.float32).T
    if "bias" in lin:
        out = out + lin.bias.astype(mx.float32)
    return out


def _gelu_fp32(x: mx.array) -> mx.array:
    """Exact erf GELU matching PyTorch nn.GELU(approximate='none')."""
    xf = x.astype(mx.float32)
    return 0.5 * xf * (1.0 + mx.erf(xf * (1.0 / math.sqrt(2.0))))


def _seq_proj_fp32(seq: nn.Sequential, x: mx.array) -> mx.array:
    h = x.astype(mx.float32)
    for mod in seq.layers:
        if isinstance(mod, nn.LayerNorm):
            h = _layer_norm_fp32(mod, h)
        elif isinstance(mod, nn.Linear):
            h = _linear_fp32(mod, h)
        elif isinstance(mod, nn.GELU):
            h = _gelu_fp32(h)
        else:
            h = mod(h)
    return h


class AttentionRouter(nn.Module):
    def __init__(self, hidden: int, head_count: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.route = nn.Linear(hidden, head_count, bias=True)
        self.gain = mx.array(1.0, dtype=mx.float32)

    def __call__(
        self, h: mx.array, maps: mx.array, mask: Optional[mx.array]
    ) -> mx.array:
        weights = mx.softmax(_linear_fp32(self.route, _layer_norm_fp32(self.norm, h)), axis=0)
        return self.gain.astype(mx.float32) * (weights @ standardize_maps(maps, mask))


class SignedAttentionRouter(nn.Module):
    """Signed spatial prior plus a small query-dependent adjustment."""

    def __init__(self, hidden: int, head_count: int):
        super().__init__()
        self.prior = mx.zeros((head_count,), dtype=mx.float32)
        self.norm = nn.LayerNorm(hidden)
        self.route = nn.Linear(hidden, head_count, bias=False)
        self.cond_scale = mx.array(0.05, dtype=mx.float32)

    def __call__(self, h: mx.array, z_maps: mx.array) -> mx.array:
        adj = _linear_fp32(self.route, _layer_norm_fp32(self.norm, h))
        weights = self.prior.astype(mx.float32) + self.cond_scale.astype(mx.float32) * adj
        return weights @ z_maps.astype(mx.float32)


class PointerHead(nn.Module):
    def __init__(self, hidden: int, width: int):
        super().__init__()
        self.query = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width, bias=False))
        self.key = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width, bias=False))
        self.scale = math.sqrt(width)

    def __call__(
        self, h: mx.array, keys: mx.array, mask: Optional[mx.array] = None
    ) -> mx.array:
        scores = (_seq_proj_fp32(self.key, keys) @ _seq_proj_fp32(self.query, h)) / self.scale
        if mask is not None:
            if tuple(mask.shape) != tuple(scores.shape):
                raise ValueError("Candidate mask shape mismatch")
            scores = mx.where(mask, scores, mx.full(scores.shape, -math.inf, dtype=mx.float32))
        return scores


class OffsetHead(nn.Module):
    def __init__(self, hidden: int, width: int, vision_skip: bool = False):
        super().__init__()
        in_dim = (3 if vision_skip else 2) * hidden
        self.layers = [
            nn.LayerNorm(2 * hidden),
            nn.Linear(in_dim, width),
            nn.GELU(),
            nn.Linear(width, 64),
        ]

    def __call__(
        self, h: mx.array, selected: mx.array, vision: Optional[mx.array] = None
    ) -> mx.array:
        h_exp = mx.broadcast_to(h[None, :], selected.shape).astype(mx.float32)
        features = _layer_norm_fp32(self.layers[0], mx.concatenate([h_exp, selected.astype(mx.float32)], axis=-1))
        if vision is not None:
            features = mx.concatenate([features, vision.astype(mx.float32)], axis=-1)
        hidden = _gelu_fp32(_linear_fp32(self.layers[1], features))
        return _linear_fp32(self.layers[3], hidden)


class OffsetHeadV2(nn.Module):
    """Sparse local visual evidence and additive 8x8 logit model with joint residual."""

    def __init__(self, hidden: int, vision_width: int, head_count: int):
        super().__init__()
        self.head_count = head_count
        self.action = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 256))
        self.visual = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 256))
        self.subpatch = nn.Sequential(nn.LayerNorm(vision_width), nn.Linear(vision_width, 128))
        self.attention = nn.Sequential(
            nn.LayerNorm(head_count * 9), nn.Linear(head_count * 9, 256)
        )
        self.fuse = nn.Sequential(nn.Linear(3 * 256 + 4 * 128 + 9, 256), nn.GELU())
        self.ox = nn.Linear(256, 8)
        self.oy = nn.Linear(256, 8)
        self.res64 = nn.Linear(256, 64)

    def __call__(
        self,
        h: mx.array,
        selected: mx.array,
        subpatch: mx.array,
        maps: mx.array,
        relative: mx.array,
    ) -> mx.array:
        s = int(selected.shape[0])
        act_f = mx.broadcast_to(_seq_proj_fp32(self.action, h)[None, :], (s, 256))
        vis_f = _seq_proj_fp32(self.visual, selected)
        sub_f = _seq_proj_fp32(self.subpatch, subpatch).reshape(s, 4 * 128)
        att_f = _seq_proj_fp32(self.attention, maps)
        fused = _seq_proj_fp32(
            self.fuse,
            mx.concatenate([act_f, vis_f, sub_f, att_f, relative.astype(mx.float32)], axis=-1),
        )
        joint = _linear_fp32(self.oy, fused)[:, :, None] + _linear_fp32(self.ox, fused)[:, None, :]
        return joint.reshape(s, 64) + _linear_fp32(self.res64, fused)


class SkyCUAHeads(nn.Module):
    """Base SkyCUA heads (pointer + router + subpatch offset + optional refusal MLP)."""

    def __init__(
        self,
        config: SkyCUAPolicyConfig,
        num_query_heads: int = 24,
        vision_width: int = 1152,
    ):
        super().__init__()
        hidden, width = config.hidden_size, config.width
        self.pointer = PointerHead(hidden, width)
        self.head_count = len(full_layers(config.layer_types)) * num_query_heads
        self.vision_width = vision_width
        self.offset_decode = config.offset_decode
        self.offset = (
            OffsetHeadV2(hidden, vision_width, self.head_count)
            if config.offset_mode == "subpatch_local"
            else OffsetHead(hidden, width, config.offset_vision_skip)
        )
        self.vision_norm = nn.LayerNorm(hidden) if config.offset_vision_skip else None
        self.refusal: Optional[nn.Sequential] = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, width),
            nn.GELU(),
            nn.Linear(width, 1),
        )
        self.key_source = config.key_source
        if self.key_source != "final":
            weights = [0.1, 0.2, 0.7] if self.key_source == "multilayer_23_27_31" else [0.2, 0.8]
            self.mix = mx.log(mx.array(weights, dtype=mx.float32))
            self.norms = [nn.LayerNorm(hidden) for _ in weights]
        self.native_ref_scale = (
            mx.array(1.0, dtype=mx.float32) if config.native_refusal_prior else None
        )
        self.refusal_spatial_proj = (
            nn.Linear(5, width, bias=False) if config.refusal_spatial_features else None
        )
        self.router = None
        self.pointer_scale = None
        if config.pointer_mode == "attn_fused":
            self.router = AttentionRouter(hidden, self.head_count)
        elif config.pointer_mode == "attn_fused_v2":
            self.router = SignedAttentionRouter(hidden, self.head_count)
            self.pointer_scale = mx.array(0.1, dtype=mx.float32)

    def forward_spatial(
        self,
        h: mx.array,
        visual: mx.array,
        grid_hw: Tuple[int, int],
        *,
        target_indices: Optional[mx.array] = None,
        extra_keys: Tuple[mx.array, ...] = (),
        candidate_mask: Optional[mx.array] = None,
        attention_logits: Optional[mx.array] = None,
        merger: Optional[mx.array] = None,
        pre_merger: Optional[mx.array] = None,
        native_refusal_logit: Optional[mx.array] = None,
        select_patch: Optional[Callable[[mx.array], mx.array]] = None,
        pointer_only: bool = False,
    ) -> Dict[str, mx.array]:
        h32 = h.astype(mx.float32)
        visual32 = visual.astype(mx.float32)
        n_patches = grid_hw[0] * grid_hw[1]
        if tuple(visual32.shape) != (n_patches, int(h32.shape[0])) or h32.ndim != 1:
            raise ValueError(
                f"Expected visual {(n_patches, int(h32.shape[0]))} and 1-D h, got {visual32.shape}, {h32.shape}"
            )
        keys = visual32
        if self.key_source != "final":
            ws = mx.softmax(self.mix.astype(mx.float32), axis=0)
            acc = mx.zeros_like(visual32)
            for idx, (norm, src) in enumerate(zip(self.norms, (*extra_keys, visual32))):
                acc = acc + ws[idx] * _layer_norm_fp32(norm, src)
            keys = acc

        if self.router is not None and attention_logits is None and not pointer_only:
            raise ValueError("Missing visual attention maps")
        if attention_logits is not None and tuple(attention_logits.shape) != (
            self.head_count,
            n_patches,
        ):
            raise ValueError(
                f"Expected attention_logits {(self.head_count, n_patches)}, got {tuple(attention_logits.shape)}"
            )

        z_maps = None
        if pointer_only:
            if attention_logits is not None:
                raise ValueError("Pointer-only prediction cannot use action attention")
            logits = self.pointer(h32, keys, candidate_mask)
        elif isinstance(self.router, SignedAttentionRouter):
            z_maps = standardize_maps(attention_logits, candidate_mask)
            logits = self.pointer_scale.astype(mx.float32) * self.pointer(h32, keys) + self.router(
                h32, z_maps
            )
            if candidate_mask is not None:
                logits = mx.where(
                    candidate_mask, logits, mx.full(logits.shape, -math.inf, dtype=mx.float32)
                )
        else:
            logits = self.pointer(h32, keys, candidate_mask)
            if self.router is not None:
                logits = logits + self.router(h32, attention_logits, candidate_mask)

        p = mx.softmax(logits, axis=0)
        entropy = _safe_xlogy_sum_neg(p)

        if self.refusal is None:
            gate = mx.array(0.0, dtype=mx.float32)
        elif self.refusal_spatial_proj is None:
            gate = _seq_proj_fp32(self.refusal, h32)[0]
        else:
            cues = spatial_refusal_features(logits, p, entropy)
            mid = _linear_fp32(self.refusal.layers[1], _layer_norm_fp32(self.refusal.layers[0], h32))
            mid = mid + _linear_fp32(self.refusal_spatial_proj, cues)
            gate = _linear_fp32(self.refusal.layers[3], _gelu_fp32(mid))[0]

        if self.native_ref_scale is not None:
            if native_refusal_logit is None:
                raise ValueError("Missing native refusal log-odds")
            gate = gate + self.native_ref_scale.astype(mx.float32) * mx.stop_gradient(
                native_refusal_logit.astype(mx.float32)
            )

        j = mx.argmax(logits) if select_patch is None else select_patch(logits)
        j_1d = j.reshape(1).astype(mx.int32)
        indices = j_1d if target_indices is None else mx.concatenate([j_1d, target_indices.astype(mx.int32)])
        selected = mx.take(visual32, indices, axis=0)

        if isinstance(self.offset, OffsetHeadV2):
            if pre_merger is None or tuple(pre_merger.shape) != (n_patches, 4, self.vision_width):
                raise ValueError(
                    f"Missing or misaligned pre-merger features: expected {(n_patches, 4, self.vision_width)}"
                )
            if z_maps is None and attention_logits is not None:
                z_maps = standardize_maps(mx.stop_gradient(attention_logits), candidate_mask)
            maps, relative = gather_3x3_neighbors(indices, grid_hw, logits, z_maps, self.head_count)
            offsets = self.offset(h32, selected, mx.take(pre_merger.astype(mx.float32), indices, axis=0), maps, relative)
        else:
            vision = None
            if self.vision_norm is not None:
                if merger is None or tuple(merger.shape) != tuple(visual32.shape):
                    raise ValueError("Missing or misaligned post-merger features")
                vision = _layer_norm_fp32(self.vision_norm, mx.take(merger.astype(mx.float32), indices, axis=0))
            offsets = self.offset(h32, selected, vision)

        top = offsets[0]
        u = mx.argmax(top)
        patch_prob = mx.max(p) if select_patch is None else p[j]
        p_off = mx.softmax(top, axis=0)
        offset_prob = mx.max(p_off)
        point = (
            decode_expectation_mx(j, p_off, grid_hw)
            if self.offset_decode == "expectation"
            else decode_mx(j, u, grid_hw)
        )
        refusal_prob = mx.sigmoid(gate)
        return {
            "refusal_logit": gate,
            "refusal_prob": refusal_prob,
            "patch_logits": logits,
            "offset_logits": top,
            "target_offset_logits": offsets[1:],
            "patch_idx": j,
            "offset_idx": u,
            "point": point,
            "patch_prob": patch_prob,
            "offset_prob": offset_prob,
            "confidence": mx.sigmoid(-gate) * patch_prob * offset_prob,
            "entropy": entropy,
        }


class UnifiedHeads(SkyCUAHeads):
    """SkyCUA-27B (checkpoint v3) factorized 17-op heads with start-conditioned drag."""

    def __init__(
        self,
        config: SkyCUAPolicyConfig,
        num_query_heads: int = 24,
        vision_width: int = 1152,
    ):
        super().__init__(config, num_query_heads, vision_width)
        h = config.hidden_size
        self.op_names = OP_NAMES_V3 if config.action_version == 3 else OP_NAMES_V4
        self.refusal = None
        self.variable_browser_scroll = config.variable_browser_scroll

        self.op_head = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, len(self.op_names)))
        arg_specs = {
            "key": len(KEYS),
            "combo": len(HOTKEYS),
            "direction": len(DIRECTIONS),
            "amount": 8,
            "grounded": 2,
            **dict.fromkeys(FLAGS, 2),
        }
        self.arguments = {f"{name}_head": nn.Linear(h, count) for name, count in arg_specs.items()}
        self.point_embedding = nn.Embedding(len(self.op_names) + 1, h)
        self.start_projection: Optional[nn.Sequential] = None
        if config.drag_end_condition == "start_conditioned":
            self.start_projection = nn.Sequential(
                nn.LayerNorm(h),
                nn.Linear(h, config.width, bias=False),
                nn.Linear(config.width, h, bias=False),
            )

    def point_scores(
        self,
        h: mx.array,
        visual: mx.array,
        grid_hw: Tuple[int, int],
        attention_logits: Optional[mx.array],
        pre_merger: mx.array,
        op_index: int,
        endpoint: int,
        start_patch: Optional[mx.array] = None,
    ) -> Dict[str, mx.array]:
        h32 = h.astype(mx.float32)
        emb_idx = len(self.op_names) if endpoint else op_index
        query = h32 + self.point_embedding.weight[emb_idx].astype(mx.float32)
        conditioned = bool(endpoint and self.start_projection is not None)
        if conditioned:
            if start_patch is None:
                raise ValueError("Missing drag start patch")
            patch_vec = visual[start_patch].astype(mx.float32)
            query = query + _seq_proj_fp32(self.start_projection, patch_vec)
        return self.forward_spatial(
            query,
            visual,
            grid_hw,
            pre_merger=pre_merger,
            pointer_only=conditioned,
            attention_logits=None if conditioned else attention_logits,
        )

    def decode_greedy(
        self,
        h: mx.array,
        visual: mx.array,
        grid_hw: Tuple[int, int],
        attention_logits: mx.array,
        pre_merger: mx.array,
        *,
        domain: str = "desktop",
        support: Optional[frozenset[str]] = None,
    ) -> Dict[str, object]:
        from .protocol import UnifiedAction, fixed_argument

        h32 = h.astype(mx.float32)
        op_logits = _seq_proj_fp32(self.op_head, h32)
        if support is not None:
            allowed = mx.array([name in support for name in self.op_names], dtype=mx.bool_)
            if not bool(mx.any(allowed).item()):
                raise ValueError("Empty action support")
            op_logits = mx.where(
                allowed, op_logits, mx.full(op_logits.shape, -math.inf, dtype=mx.float32)
            )
        op_idx = int(mx.argmax(op_logits).item())
        kind = self.op_names[op_idx]

        def pick_arg(name: str, choices: Sequence):
            forced = fixed_argument(
                domain, name, variable_browser_scroll=self.variable_browser_scroll
            )
            if forced is not None:
                return forced
            scores = _linear_fp32(self.arguments[f"{name}_head"], h32)
            return choices[int(mx.argmax(scores).item())]

        kwargs: Dict[str, object] = {}
        if kind == "type":
            for flag in FLAGS:
                kwargs[flag] = pick_arg(flag, (False, True))
            kwargs["text"] = ""
        elif kind == "open_app":
            kwargs["name"] = ""
        elif kind == "key":
            kwargs["key"] = pick_arg("key", KEYS)
        elif kind == "hotkey":
            kwargs["combo"] = pick_arg("combo", HOTKEYS)
        elif kind == "scroll":
            kwargs["direction"] = pick_arg("direction", DIRECTIONS)
            kwargs["amount"] = int(pick_arg("amount", tuple(range(1, 9))))

        spatial_logits = []
        cells = []
        need_point = (kind in SPATIAL_OPS and not (domain == "mobile" and kind == "scroll")) or (
            kind == "type" and pick_arg("grounded", (False, True))
        )
        start_out = None
        end_out = None
        if need_point:
            start_out = self.point_scores(
                h32, visual, grid_hw, attention_logits, pre_merger, op_idx, endpoint=0
            )
            j0 = int(start_out["patch_idx"].item())
            u0 = int(start_out["offset_idx"].item())
            cells.append((j0, u0))
            spatial_logits.append(start_out["patch_logits"])
            if kind == "drag":
                end_out = self.point_scores(
                    h32,
                    visual,
                    grid_hw,
                    attention_logits,
                    pre_merger,
                    op_idx,
                    endpoint=1,
                    start_patch=start_out["patch_idx"],
                )
                j1 = int(end_out["patch_idx"].item())
                u1 = int(end_out["offset_idx"].item())
                cells.append((j1, u1))
                spatial_logits.append(end_out["patch_logits"])

        action = UnifiedAction.from_cells(kind, cells, grid_hw, **kwargs)
        return {
            "action": action,
            "op_idx": op_idx,
            "op_logits": op_logits,
            "spatial_logits": tuple(spatial_logits),
            "start": start_out,
            "end": end_out,
        }


def map_pt_head_key_to_mlx(key: str) -> str:
    """Translate PyTorch SkyCUA policy/model.safetensors head keys to MLX module paths.

    PyTorch ``nn.Sequential`` indexes children directly as ``.<idx>.``, whereas
    MLX ``nn.Sequential`` stores them under ``.layers.<idx>.``.
    """
    seq_prefixes = (
        "pointer.query.",
        "pointer.key.",
        "offset.action.",
        "offset.visual.",
        "offset.subpatch.",
        "offset.attention.",
        "offset.fuse.",
        "op_head.",
        "start_projection.",
        "refusal.",
    )
    if key.startswith("offset.") and key.split(".")[1].isdigit():
        return "offset.layers." + key[len("offset.") :]
    for pfx in seq_prefixes:
        if key.startswith(pfx):
            rest = key[len(pfx) :]
            first = rest.split(".", 1)[0]
            if first.isdigit():
                return f"{pfx}layers.{rest}"
    return key
