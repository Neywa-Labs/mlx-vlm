"""Pure MLX NHWC implementation of PP-HGNetv2 (b0..b6) for LibreYOLO26.

Zero PyTorch / timm dependency at inference time. Mirrors timm.models.hgnet
(Apache-2.0) with optional fused Conv2d+BatchNorm2d layers and FastStem.
"""

from __future__ import annotations

from typing import List, Tuple

import mlx.core as mx
import mlx.nn as nn

from .config import HGNETV2_CFGS, resolve_backbone_key


def make_act(act_type: str = "silu") -> nn.Module:
    if act_type == "relu":
        return nn.ReLU()
    if act_type == "silu":
        return nn.SiLU()
    raise ValueError(f"Unsupported act_type={act_type!r}; choose 'silu' or 'relu'.")


class ConvBNAct(nn.Module):
    """Conv2d + optional BatchNorm2d + activation, supporting fused inference."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int | Tuple[int, int] = 3,
        stride: int | Tuple[int, int] = 1,
        padding: int | Tuple[int, int] | None = None,
        groups: int = 1,
        act: bool = True,
        act_type: str = "silu",
        bn_eps: float = 1e-3,
        fused: bool = True,
    ) -> None:
        super().__init__()
        if padding is None:
            if isinstance(kernel_size, tuple):
                padding = (kernel_size[0] // 2, kernel_size[1] // 2)
            else:
                padding = kernel_size // 2
        self.fused = bool(fused)
        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=self.fused,
        )
        self.bn = None if self.fused else nn.BatchNorm(out_ch, eps=bn_eps)
        self.act = make_act(act_type) if act else nn.Identity()

    def __call__(self, x: mx.array) -> mx.array:
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        return self.act(x)


class LearnableAffineBlock(nn.Module):
    """Scalar learnable affine transform applied after ReLU in HGNetv2 b0..b3."""

    def __init__(self, scale_value: float = 1.0, bias_value: float = 0.0) -> None:
        super().__init__()
        self.scale = mx.array([scale_value], dtype=mx.float32)
        self.bias = mx.array([bias_value], dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        return self.scale.astype(x.dtype) * x + self.bias.astype(x.dtype)


class HGConvBNAct(nn.Module):
    """HGNetv2 ConvBNAct (ReLU activation, bn_eps=1e-5, optional LAB)."""

    def __init__(
        self,
        in_chs: int,
        out_chs: int,
        kernel_size: int,
        stride: int = 1,
        groups: int = 1,
        padding: int | None = None,
        use_act: bool = True,
        use_lab: bool = False,
        fused: bool = True,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.fused = bool(fused)
        self.conv = nn.Conv2d(
            in_chs,
            out_chs,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=self.fused,
        )
        self.bn = None if self.fused else nn.BatchNorm(out_chs, eps=1e-5)
        self.act = nn.ReLU() if use_act else nn.Identity()
        self.lab = LearnableAffineBlock() if (use_act and use_lab) else None

    def __call__(self, x: mx.array) -> mx.array:
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        x = self.act(x)
        if self.lab is not None:
            x = self.lab(x)
        return x


class LightConvBNAct(nn.Module):
    """Pointwise 1x1 (linear) + depthwise kxk (ReLU)."""

    def __init__(
        self,
        in_chs: int,
        out_chs: int,
        kernel_size: int,
        use_lab: bool = False,
        fused: bool = True,
    ) -> None:
        super().__init__()
        self.conv1 = HGConvBNAct(
            in_chs,
            out_chs,
            kernel_size=1,
            padding=0,
            use_act=False,
            use_lab=use_lab,
            fused=fused,
        )
        self.conv2 = HGConvBNAct(
            out_chs,
            out_chs,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=out_chs,
            use_act=True,
            use_lab=use_lab,
            fused=fused,
        )

    def __call__(self, x: mx.array) -> mx.array:
        return self.conv2(self.conv1(x))


class StemV2(nn.Module):
    """PP-HGNetv2 stem with exact PaddleClas/timm asymmetric SAME padding."""

    def __init__(
        self,
        in_chs: int,
        mid_chs: int,
        out_chs: int,
        use_lab: bool = False,
        fused: bool = True,
    ) -> None:
        super().__init__()
        self.stem1 = HGConvBNAct(
            in_chs,
            mid_chs,
            kernel_size=3,
            stride=2,
            padding=1,
            use_lab=use_lab,
            fused=fused,
        )
        self.stem2a = HGConvBNAct(
            mid_chs,
            mid_chs // 2,
            kernel_size=2,
            stride=1,
            padding=0,
            use_lab=use_lab,
            fused=fused,
        )
        self.stem2b = HGConvBNAct(
            mid_chs // 2,
            mid_chs,
            kernel_size=2,
            stride=1,
            padding=0,
            use_lab=use_lab,
            fused=fused,
        )
        self.stem3 = HGConvBNAct(
            mid_chs * 2,
            mid_chs,
            kernel_size=3,
            stride=2,
            padding=1,
            use_lab=use_lab,
            fused=fused,
        )
        self.stem4 = HGConvBNAct(
            mid_chs,
            out_chs,
            kernel_size=1,
            stride=1,
            padding=0,
            use_lab=use_lab,
            fused=fused,
        )
        self.pool = nn.MaxPool2d(kernel_size=2, stride=1)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.stem1(x)
        x_pool = mx.pad(
            x, [(0, 0), (0, 1), (0, 1), (0, 0)], constant_values=-float("inf")
        )
        x1 = self.pool(x_pool)
        x2 = mx.pad(x, [(0, 0), (0, 1), (0, 1), (0, 0)], constant_values=0.0)
        x2 = self.stem2a(x2)
        x2 = mx.pad(x2, [(0, 0), (0, 1), (0, 1), (0, 0)], constant_values=0.0)
        x2 = self.stem2b(x2)
        x = mx.concatenate([x1, x2], axis=-1)
        return self.stem4(self.stem3(x))


class FastStem(nn.Module):
    """Two stride-2 3x3 convolutions (plus optional residual refine) used in LibreYOLO26n."""

    def __init__(
        self,
        in_ch: int = 3,
        mid_ch: int = 24,
        out_ch: int = 16,
        act_type: str = "relu",
        refine: bool = False,
        fused: bool = True,
    ) -> None:
        super().__init__()
        self.c1 = ConvBNAct(
            in_ch,
            mid_ch,
            kernel_size=3,
            stride=2,
            act_type=act_type,
            bn_eps=1e-3,
            fused=fused,
        )
        self.c2 = ConvBNAct(
            mid_ch,
            out_ch,
            kernel_size=3,
            stride=2,
            act_type=act_type,
            bn_eps=1e-3,
            fused=fused,
        )
        self.refine = (
            ConvBNAct(
                out_ch,
                out_ch,
                kernel_size=3,
                stride=1,
                act_type=act_type,
                bn_eps=1e-3,
                fused=fused,
            )
            if refine
            else None
        )

    def __call__(self, x: mx.array) -> mx.array:
        y = self.c2(self.c1(x))
        if self.refine is not None:
            y = y + self.refine(y)
        return y


class HighPerfGpuBlock(nn.Module):
    """Dense-style feature concatenation block with SE 1x1 aggregation."""

    def __init__(
        self,
        in_chs: int,
        mid_chs: int,
        out_chs: int,
        layer_num: int,
        kernel_size: int = 3,
        residual: bool = False,
        light_block: bool = False,
        use_lab: bool = False,
        fused: bool = True,
    ) -> None:
        super().__init__()
        self.residual = residual
        self.layers = [
            (
                LightConvBNAct(
                    in_chs if i == 0 else mid_chs,
                    mid_chs,
                    kernel_size,
                    use_lab=use_lab,
                    fused=fused,
                )
                if light_block
                else HGConvBNAct(
                    in_chs if i == 0 else mid_chs,
                    mid_chs,
                    kernel_size=kernel_size,
                    stride=1,
                    padding=kernel_size // 2,
                    use_lab=use_lab,
                    fused=fused,
                )
            )
            for i in range(layer_num)
        ]
        total_chs = in_chs + layer_num * mid_chs
        self.aggregation = nn.Sequential(
            HGConvBNAct(
                total_chs,
                out_chs // 2,
                kernel_size=1,
                stride=1,
                padding=0,
                use_lab=use_lab,
                fused=fused,
            ),
            HGConvBNAct(
                out_chs // 2,
                out_chs,
                kernel_size=1,
                stride=1,
                padding=0,
                use_lab=use_lab,
                fused=fused,
            ),
        )

    def __call__(self, x: mx.array) -> mx.array:
        identity = x
        outputs = [x]
        cur = x
        for layer in self.layers:
            cur = layer(cur)
            outputs.append(cur)
        out = self.aggregation(mx.concatenate(outputs, axis=-1))
        return out + identity if self.residual else out


class HighPerfGpuStage(nn.Module):
    """Single HGNetv2 stage with optional depthwise stride-2 downsample."""

    def __init__(
        self,
        in_chs: int,
        mid_chs: int,
        out_chs: int,
        block_num: int,
        layer_num: int,
        downsample: bool = True,
        light_block: bool = False,
        kernel_size: int = 3,
        use_lab: bool = False,
        fused: bool = True,
    ) -> None:
        super().__init__()
        self.downsample = (
            HGConvBNAct(
                in_chs,
                in_chs,
                kernel_size=3,
                stride=2,
                padding=1,
                groups=in_chs,
                use_act=False,
                use_lab=use_lab,
                fused=fused,
            )
            if downsample
            else None
        )
        self.blocks = [
            HighPerfGpuBlock(
                in_chs if i == 0 else out_chs,
                mid_chs,
                out_chs,
                layer_num,
                kernel_size=kernel_size,
                residual=(i > 0),
                light_block=light_block,
                use_lab=use_lab,
                fused=fused,
            )
            for i in range(block_num)
        ]

    def __call__(self, x: mx.array) -> mx.array:
        if self.downsample is not None:
            x = self.downsample(x)
        for block in self.blocks:
            x = block(x)
        return x


class HGNetv2Backbone(nn.Module):
    """Pure MLX PP-HGNetv2 exposing multi-scale (P2, P3, P4, P5) NHWC features."""

    def __init__(
        self,
        model_name: str,
        strip_lab: bool = True,
        fast_stem: bool = False,
        fast_stem_act: str = "relu",
        fast_stem_mid_ch: int = 24,
        fast_stem_refine: bool = False,
        backbone_trim_s2: int = 0,
        normalize_input: bool = False,
        fused: bool = True,
    ) -> None:
        super().__init__()
        key = resolve_backbone_key(model_name)
        cfg = HGNETV2_CFGS[key]
        self.model_name = model_name
        self.normalize_input = bool(normalize_input)
        use_lab = bool(cfg["has_lab"]) and not bool(strip_lab)

        stem_mid, stem_out = cfg["stem_chs"]
        if fast_stem:
            self.stem = FastStem(
                in_ch=3,
                mid_ch=int(fast_stem_mid_ch),
                out_ch=stem_out,
                act_type=fast_stem_act,
                refine=fast_stem_refine,
                fused=fused,
            )
        else:
            self.stem = StemV2(3, stem_mid, stem_out, use_lab=use_lab, fused=fused)

        self.channels: List[int] = []
        stage_names = ("stages_0", "stages_1", "stages_2", "stages_3")
        for idx, (stage_name, scfg) in enumerate(zip(stage_names, cfg["stages"])):
            in_c, mid_c, out_c, blk_n, ds, light, ksz, lyr_n = scfg
            if idx == 2 and backbone_trim_s2 > 0:
                blk_n = max(1, blk_n - int(backbone_trim_s2))
            stage = HighPerfGpuStage(
                in_chs=in_c,
                mid_chs=mid_c,
                out_chs=out_c,
                block_num=blk_n,
                layer_num=lyr_n,
                downsample=ds,
                light_block=light,
                kernel_size=ksz,
                use_lab=use_lab,
                fused=fused,
            )
            setattr(self, stage_name, stage)
            self.channels.append(out_c)

        self._mean = mx.array([0.485, 0.456, 0.406], dtype=mx.float32).reshape(
            1, 1, 1, 3
        )
        self._std = mx.array([0.229, 0.224, 0.225], dtype=mx.float32).reshape(
            1, 1, 1, 3
        )

    def __call__(self, x: mx.array) -> Tuple[mx.array, mx.array, mx.array, mx.array]:
        if self.normalize_input:
            x = (x - self._mean.astype(x.dtype)) / self._std.astype(x.dtype)
        x = self.stem(x)
        p2 = self.stages_0(x)
        p3 = self.stages_1(p2)
        p4 = self.stages_2(p3)
        p5 = self.stages_3(p4)
        return p2, p3, p4, p5


# ---------------------------------------------------------------------------
# Shared NHWC ops & lightweight conv blocks
# ---------------------------------------------------------------------------


def resize_nearest(x: mx.array, target_h: int, target_w: int) -> mx.array:
    """Nearest-neighbor resize for NHWC tensors."""
    _, h, w, _ = x.shape
    if h == target_h and w == target_w:
        return x
    if target_h % h == 0 and target_w % w == 0:
        sy, sx = target_h // h, target_w // w
        return nn.Upsample(scale_factor=(sy, sx), mode="nearest")(x)
    iy = mx.minimum(
        mx.floor(mx.arange(target_h, dtype=mx.float32) * (h / target_h)).astype(
            mx.int32
        ),
        h - 1,
    )
    ix = mx.minimum(
        mx.floor(mx.arange(target_w, dtype=mx.float32) * (w / target_w)).astype(
            mx.int32
        ),
        w - 1,
    )
    return mx.take(mx.take(x, iy, axis=1), ix, axis=2)


def resize_bilinear(x: mx.array, target_h: int, target_w: int) -> mx.array:
    """Bilinear resize with align_corners=False for NHWC tensors."""
    _, h, w, _ = x.shape
    if h == target_h and w == target_w:
        return x
    if target_h % h == 0 and target_w % w == 0:
        sy, sx = target_h // h, target_w // w
        return nn.Upsample(scale_factor=(sy, sx), mode="linear", align_corners=False)(x)
    # Separable linear interpolation matching torch.nn.functional.interpolate(align_corners=False)
    y = (mx.arange(target_h, dtype=mx.float32) + 0.5) * (h / target_h) - 0.5
    y = mx.clip(y, 0.0, float(h - 1))
    y0 = mx.floor(y).astype(mx.int32)
    y1 = mx.minimum(y0 + 1, h - 1)
    wy = (y - y0.astype(mx.float32)).reshape(1, target_h, 1, 1).astype(x.dtype)
    x_y = mx.take(x, y0, axis=1) * (1.0 - wy) + mx.take(x, y1, axis=1) * wy

    cx = (mx.arange(target_w, dtype=mx.float32) + 0.5) * (w / target_w) - 0.5
    cx = mx.clip(cx, 0.0, float(w - 1))
    x0 = mx.floor(cx).astype(mx.int32)
    x1 = mx.minimum(x0 + 1, w - 1)
    wx = (cx - x0.astype(mx.float32)).reshape(1, 1, target_w, 1).astype(x.dtype)
    return mx.take(x_y, x0, axis=2) * (1.0 - wx) + mx.take(x_y, x1, axis=2) * wx


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


class DWConvBlock(nn.Module):
    """Depthwise kxk ConvBNAct + Pointwise 1x1 ConvBNAct."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        act_type: str = "silu",
        fused: bool = True,
    ) -> None:
        super().__init__()
        self.dw = ConvBNAct(
            in_ch,
            in_ch,
            kernel_size=kernel_size,
            groups=in_ch,
            act_type=act_type,
            fused=fused,
        )
        self.pw = ConvBNAct(
            in_ch, out_ch, kernel_size=1, act_type=act_type, fused=fused
        )

    def __call__(self, x: mx.array) -> mx.array:
        return self.pw(self.dw(x))


class StripContext2D(nn.Module):
    """Residual depthwise 1xk + kx1 strip context block for elongated objects."""

    def __init__(
        self, ch: int, k: int = 11, act_type: str = "silu", fused: bool = True
    ) -> None:
        super().__init__()
        pad = k // 2
        self.dw_h = ConvBNAct(
            ch,
            ch,
            kernel_size=(1, k),
            padding=(0, pad),
            groups=ch,
            act_type=act_type,
            fused=fused,
        )
        self.dw_v = ConvBNAct(
            ch,
            ch,
            kernel_size=(k, 1),
            padding=(pad, 0),
            groups=ch,
            act_type=act_type,
            fused=fused,
        )
        self.pw = nn.Conv2d(ch, ch, kernel_size=1, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return x + self.pw(self.dw_v(self.dw_h(x)))
