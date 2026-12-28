from typing import Dict, List, Sequence, Tuple, Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .config import VisionConfig


def _normalize_grid_thw(
    grid_thw: Union[mx.array, np.ndarray, Sequence[Sequence[int]]],
) -> List[Tuple[int, int, int]]:
    if isinstance(grid_thw, mx.array):
        arr = np.asarray(grid_thw)
    elif isinstance(grid_thw, np.ndarray):
        arr = grid_thw
    else:
        arr = np.asarray(grid_thw)

    if arr.ndim == 1:
        if arr.shape[0] != 3:
            raise ValueError(
                f"Expected `grid_thw` to have 3 columns (t, h, w), got shape {tuple(arr.shape)}."
            )
        arr = arr[None, :]
    elif arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(
            f"Expected 2D `grid_thw` of shape (N, 3), got shape {tuple(arr.shape)}."
        )

    grids: List[Tuple[int, int, int]] = []
    for row in arr.tolist():
        t, h, w = int(row[0]), int(row[1]), int(row[2])
        if t <= 0 or h <= 0 or w <= 0:
            raise ValueError(f"Invalid non-positive grid_thw entry: {(t, h, w)}.")
        grids.append((t, h, w))
    return grids


def _vision_activation(name: str):
    key = (name or "gelu").lower()
    if key == "gelu":
        return nn.gelu
    if key in ("gelu_pytorch_tanh", "gelu_new", "gelu_fast", "quick_gelu"):
        return nn.gelu_approx
    if key == "silu":
        return nn.silu
    if key == "relu":
        return nn.relu
    raise ValueError(f"Unsupported HYV4-Flash vision activation: {name!r}")


class VisionMLP(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.dense_h_to_4h = nn.Linear(
            self.hidden_size, self.intermediate_size, bias=True
        )
        self.dense_4h_to_h = nn.Linear(
            self.intermediate_size, self.hidden_size, bias=True
        )
        self.act_fn = _vision_activation(config.hidden_act)

    def __call__(self, x: mx.array) -> mx.array:
        return self.dense_4h_to_h(self.act_fn(self.dense_h_to_4h(x)))


class VisionAttention(nn.Module):
    """Bidirectional per-frame self-attention matching HYV4VLVisionAttention."""

    def __init__(self, config: VisionConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.scale = self.head_dim**-0.5

        self.q_proj = nn.Linear(
            self.hidden_size, self.num_heads * self.head_dim, bias=True
        )
        self.k_proj = nn.Linear(
            self.hidden_size, self.num_heads * self.head_dim, bias=True
        )
        self.v_proj = nn.Linear(
            self.hidden_size, self.num_heads * self.head_dim, bias=True
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, self.hidden_size, bias=True
        )

    def __call__(
        self,
        x: mx.array,
        grid_thw: List[Tuple[int, int, int]],
    ) -> mx.array:
        queries = self.q_proj(x)
        keys = self.k_proj(x)
        values = self.v_proj(x)

        outputs = []
        offset = 0
        for t, h, w in grid_thw:
            frame_len = h * w
            seg_len = t * frame_len
            q_seg = (
                queries[0, offset : offset + seg_len]
                .reshape(t, frame_len, self.num_heads, self.head_dim)
                .transpose(0, 2, 1, 3)
            )
            k_seg = (
                keys[0, offset : offset + seg_len]
                .reshape(t, frame_len, self.num_heads, self.head_dim)
                .transpose(0, 2, 1, 3)
            )
            v_seg = (
                values[0, offset : offset + seg_len]
                .reshape(t, frame_len, self.num_heads, self.head_dim)
                .transpose(0, 2, 1, 3)
            )
            out_seg = mx.fast.scaled_dot_product_attention(
                q_seg,
                k_seg,
                v_seg,
                scale=self.scale,
            )
            outputs.append(out_seg.transpose(0, 2, 1, 3).reshape(1, seg_len, -1))
            offset += seg_len

        attn_output = (
            outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=1)
        )
        return self.o_proj(attn_output)


class VisionBlock(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.LayerNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.self_attn = VisionAttention(config)
        self.mlp = VisionMLP(config)

    def __call__(
        self,
        x: mx.array,
        grid_thw: List[Tuple[int, int, int]],
    ) -> mx.array:
        x = x + self.self_attn(self.input_layernorm(x), grid_thw)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class PatchEmbed(nn.Module):
    """Conv2d patch embedding + dynamically interpolated 2D learned position grid."""

    def __init__(self, config: VisionConfig):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.patch_size = config.patch_size
        self.num_channels = config.num_channels
        self.interpolate_mode = config.interpolate_mode

        self.patch_embedding = nn.Conv2d(
            in_channels=self.num_channels,
            out_channels=self.embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            bias=config.add_patchemb_bias,
        )

        self.position_edge = config.max_image_size // self.patch_size
        self.max_num_patches = self.position_edge * self.position_edge
        self.num_positions = self.max_num_patches + 1
        self.position_embedding = nn.Embedding(self.num_positions, self.embed_dim)

    def _target_dtype(self) -> mx.Dtype:
        if hasattr(self.patch_embedding, "scales"):
            return self.patch_embedding.scales.dtype
        return self.patch_embedding.weight.dtype

    def interpolate_pos_encoding(
        self,
        height: int,
        width: int,
        target_dtype: mx.Dtype,
    ) -> mx.array:
        """Interpolate the learned patch positional grid matching PyTorch F.interpolate."""
        src_h = self.position_edge
        src_w = self.position_edge
        out_h = int(height)
        out_w = int(width)

        positions = mx.arange(1, self.max_num_patches + 1, dtype=mx.int32)
        base = (
            self.position_embedding(positions)
            .reshape(src_h, src_w, self.embed_dim)
            .astype(mx.float32)
        )
        if src_h == out_h and src_w == out_w:
            return base.reshape(1, out_h * out_w, self.embed_dim).astype(target_dtype)

        if self.interpolate_mode == "bilinear":
            # Matches torch.nn.functional.interpolate(..., scale_factor=((h+0.1)/edge, (w+0.1)/edge),
            # mode="bilinear", align_corners=False) including PyTorch's per-axis exact-size shortcut.
            h_real_scale = 1.0 if out_h == src_h else src_h / (out_h + 0.1)
            w_real_scale = 1.0 if out_w == src_w else src_w / (out_w + 0.1)

            h_coords = (mx.arange(out_h, dtype=mx.float32) + 0.5) * h_real_scale - 0.5
            w_coords = (mx.arange(out_w, dtype=mx.float32) + 0.5) * w_real_scale - 0.5
            h_coords = mx.clip(h_coords, 0.0, float(src_h - 1))
            w_coords = mx.clip(w_coords, 0.0, float(src_w - 1))

            i0 = mx.floor(h_coords).astype(mx.int32)
            j0 = mx.floor(w_coords).astype(mx.int32)
            i1 = mx.minimum(i0 + 1, src_h - 1)
            j1 = mx.minimum(j0 + 1, src_w - 1)

            di = (h_coords - i0.astype(mx.float32))[:, None, None]
            dj = (w_coords - j0.astype(mx.float32))[None, :, None]

            p00 = base[i0][:, j0]
            p01 = base[i0][:, j1]
            p10 = base[i1][:, j0]
            p11 = base[i1][:, j1]
            out = (
                (1.0 - di) * (1.0 - dj) * p00
                + (1.0 - di) * dj * p01
                + di * (1.0 - dj) * p10
                + di * dj * p11
            )
            return out.reshape(1, out_h * out_w, self.embed_dim).astype(target_dtype)

        mode = "cubic" if self.interpolate_mode == "bicubic" else self.interpolate_mode
        scale_h = (out_h + 0.1) / src_h
        scale_w = (out_w + 0.1) / src_w
        upsampler = nn.Upsample(
            scale_factor=(scale_h, scale_w),
            mode=mode,
            align_corners=False,
        )
        out = upsampler(base[None, :, :, :])
        return (
            out[:, :out_h, :out_w, :]
            .reshape(1, out_h * out_w, self.embed_dim)
            .astype(target_dtype)
        )

    def __call__(
        self,
        pixel_values: mx.array,
        grid_thw: List[Tuple[int, int, int]],
    ) -> mx.array:
        num_patches = pixel_values.shape[0]
        target_dtype = self._target_dtype()

        patches = pixel_values.reshape(
            num_patches, self.num_channels, self.patch_size, self.patch_size
        )
        patches = patches.transpose(0, 2, 3, 1).astype(target_dtype)
        patch_embeds = self.patch_embedding(patches).reshape(
            num_patches, self.embed_dim
        )

        pos_embeddings = []
        for t, h, w in grid_thw:
            pos = self.interpolate_pos_encoding(h, w, patch_embeds.dtype).squeeze(0)
            if t > 1:
                pos = mx.tile(pos, (t, 1))
            pos_embeddings.append(pos)

        pos_embed = (
            pos_embeddings[0]
            if len(pos_embeddings) == 1
            else mx.concatenate(pos_embeddings, axis=0)
        )
        return (patch_embeds + pos_embed)[None, :, :]


class PatchMerger(nn.Module):
    """RMSNorm -> Conv2d(k=merge, s=merge) -> GELU -> Conv2d(1x1) + per-row image_newline."""

    def __init__(self, config: VisionConfig):
        super().__init__()
        self.config = config
        self.spatial_merge_size = config.spatial_merge_size
        self.hidden_size = config.hidden_size
        self.out_hidden_size = config.out_hidden_size
        merge_hidden = self.hidden_size * (self.spatial_merge_size**2)

        self.norm = nn.RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.proj = [
            nn.Conv2d(
                self.hidden_size,
                merge_hidden,
                kernel_size=self.spatial_merge_size,
                stride=self.spatial_merge_size,
                bias=True,
            ),
            nn.GELU(),
            nn.Conv2d(
                merge_hidden,
                self.out_hidden_size,
                kernel_size=1,
                stride=1,
                bias=True,
            ),
        ]
        self.image_newline = mx.zeros((self.out_hidden_size,))

    def __call__(
        self,
        hidden_states: mx.array,
        grid_h: int,
        grid_w: int,
    ) -> mx.array:
        x = self.norm(hidden_states)
        dtype = x.dtype
        # Each video frame is spatially merged independently along batch axis 0.
        x = x.reshape(-1, grid_h, grid_w, self.hidden_size)
        for layer in self.proj:
            x = layer(x)

        batch_t, merged_h, _, out_dim = x.shape
        newlines = mx.broadcast_to(
            self.image_newline.astype(dtype)[None, None, None, :],
            (batch_t, merged_h, 1, out_dim),
        )
        x = mx.concatenate([x, newlines], axis=2)
        return x.reshape(1, -1, out_dim)


class VisionModel(nn.Module):
    """HY4.1-Flash vision tower (`vit.*` -> `vision_tower.*`)."""

    def __init__(self, config: VisionConfig):
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.embeddings = PatchEmbed(config)
        self.layers = [VisionBlock(config) for _ in range(config.num_hidden_layers)]
        self.perceive = PatchMerger(config)

    def __call__(
        self,
        pixel_values: mx.array,
        grid_thw: Union[mx.array, np.ndarray, Sequence[Sequence[int]]],
    ) -> mx.array:
        grids = _normalize_grid_thw(grid_thw)
        merge = self.config.spatial_merge_size
        expected_patches = 0
        for t, h, w in grids:
            if h % merge != 0 or w % merge != 0:
                raise ValueError(
                    f"Vision grid spatial dims {(h, w)} must be divisible by "
                    f"spatial_merge_size={merge}."
                )
            expected_patches += t * h * w

        if pixel_values.ndim != 2 or pixel_values.shape[0] != expected_patches:
            raise ValueError(
                f"Expected `pixel_values` with {expected_patches} patches for grid_thw={grids}, "
                f"got shape {tuple(pixel_values.shape)}."
            )

        hidden_states = self.embeddings(pixel_values, grids)
        for layer in self.layers:
            hidden_states = layer(hidden_states, grids)

        processed = []
        offset = 0
        for t, h, w in grids:
            seg_len = t * h * w
            item = hidden_states[:, offset : offset + seg_len, :]
            processed.append(self.perceive(item, h, w))
            offset += seg_len

        return (
            processed[0] if len(processed) == 1 else mx.concatenate(processed, axis=1)
        )


def _maybe_transpose_conv2d(
    weight: mx.array,
    *,
    in_channels: int,
    kernel_size: int,
) -> mx.array:
    """Idempotently transpose PyTorch NCHW Conv2d weights `(O, I, k, k)` -> MLX NHWC `(O, k, k, I)`."""
    if weight.ndim != 4:
        return weight
    _, d1, d2, d3 = weight.shape
    is_nchw = d1 == in_channels and d2 == kernel_size and d3 == kernel_size
    is_nhwc = d1 == kernel_size and d2 == kernel_size and d3 == in_channels
    if is_nchw and not is_nhwc:
        return mx.contiguous(weight.transpose(0, 2, 3, 1))
    return weight


def sanitize_vision_weights(
    weights: Dict[str, mx.array],
    config: VisionConfig,
) -> Dict[str, mx.array]:
    """Idempotently map raw `vit.*` or HF `model.vision_tower.*` keys into `vision_tower.*`."""
    hf_renames = (
        (".layer_norm1.", ".input_layernorm."),
        (".layer_norm2.", ".post_attention_layernorm."),
        (".mlp.fc1.", ".mlp.dense_h_to_4h."),
        (".mlp.fc2.", ".mlp.dense_4h_to_h."),
        (".patch_merger.before_rms.", ".perceive.norm."),
        (".patch_merger.proj_conv.", ".perceive.proj.0."),
        (".patch_merger.proj_out.", ".perceive.proj.2."),
        (".patch_merger.image_newline", ".perceive.image_newline"),
    )

    merge = config.spatial_merge_size
    merge_hidden = config.hidden_size * (merge**2)

    sanitized: Dict[str, mx.array] = {}
    for key, value in weights.items():
        if key.startswith("vit."):
            new_key = "vision_tower." + key[len("vit.") :]
        elif key.startswith("model.vision_tower."):
            new_key = "vision_tower." + key[len("model.vision_tower.") :]
        elif key.startswith("vision_tower."):
            new_key = key
        else:
            continue

        for src, dst in hf_renames:
            if src in new_key:
                new_key = new_key.replace(src, dst)

        if new_key.endswith(".embeddings.patch_embedding.weight"):
            value = _maybe_transpose_conv2d(
                value,
                in_channels=config.num_channels,
                kernel_size=config.patch_size,
            )
        elif new_key.endswith(".perceive.proj.0.weight"):
            value = _maybe_transpose_conv2d(
                value,
                in_channels=config.hidden_size,
                kernel_size=merge,
            )
        elif new_key.endswith(".perceive.proj.2.weight"):
            value = _maybe_transpose_conv2d(
                value,
                in_channels=merge_hidden,
                kernel_size=1,
            )

        sanitized[new_key] = value

    return sanitized


__all__ = [
    "PatchEmbed",
    "PatchMerger",
    "VisionAttention",
    "VisionBlock",
    "VisionMLP",
    "VisionModel",
    "sanitize_vision_weights",
]
