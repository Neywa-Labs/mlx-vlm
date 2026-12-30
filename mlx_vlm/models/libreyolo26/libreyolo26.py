"""Pure MLX implementation of LibreYOLO26 (det / seg / pose / obb / cls).

Ports the Apache-2.0 LibreYOLO26 architecture (HGNetv2 backbone, CSP-PAFPN
neck with SPPF, SCDown, PartialAttention, decoupled anchor-free heads with
direct signed LTRB regression, v3_edge prototype segmentation, RTMO-style
Dynamic Coordinate Classification pose head, StripContext2D/vector oriented
bounding boxes, and ImageNet classification head) to MLX NHWC format.

Zero PyTorch or timm dependency at inference time.
Reference: https://github.com/LibreYOLO/libreyolo26 (Apache-2.0).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn

from .backbone import ConvBNAct, HGNetv2Backbone, resize_bilinear, resize_nearest
from .config import LibreYOLO26Config
from .heads import DecoupledDetectHead, DynamicCoordinateClassifier

PA_HEADS = 4


class SCDown(nn.Module):
    """Spatial-Channel Decoupled Downsampling (stride-2 DWConv -> 1x1 PWConv)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 2,
        act_type: str = "silu",
        fused: bool = True,
    ) -> None:
        super().__init__()
        self.dw = ConvBNAct(
            in_ch,
            in_ch,
            kernel_size=kernel_size,
            stride=stride,
            groups=in_ch,
            act_type=act_type,
            fused=fused,
        )
        self.pw = ConvBNAct(
            in_ch, out_ch, kernel_size=1, stride=1, act_type=act_type, fused=fused
        )

    def __call__(self, x: mx.array) -> mx.array:
        return self.pw(self.dw(x))


class Bottleneck(nn.Module):
    """Plain 3x3 -> 3x3 residual bottleneck."""

    def __init__(
        self,
        ch: int,
        shortcut: bool = True,
        expansion: float = 0.5,
        act_type: str = "silu",
        fused: bool = True,
    ) -> None:
        super().__init__()
        hidden = max(16, int(ch * expansion))
        self.cv1 = ConvBNAct(ch, hidden, kernel_size=3, act_type=act_type, fused=fused)
        self.cv2 = ConvBNAct(hidden, ch, kernel_size=3, act_type=act_type, fused=fused)
        self.add = shortcut

    def __call__(self, x: mx.array) -> mx.array:
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y


class CSPStage(nn.Module):
    """CSPNet stage retaining intermediate branches (VoVNet-style join)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        depth: int = 2,
        shortcut: bool = False,
        expansion: float = 0.5,
        act_type: str = "silu",
        fused: bool = True,
    ) -> None:
        super().__init__()
        hidden = max(16, int(out_ch * expansion))
        self.in_proj = ConvBNAct(
            in_ch, 2 * hidden, kernel_size=1, act_type=act_type, fused=fused
        )
        self.blocks = [
            Bottleneck(
                hidden, shortcut=shortcut, expansion=1.0, act_type=act_type, fused=fused
            )
            for _ in range(depth)
        ]
        self.out_proj = ConvBNAct(
            (2 + depth) * hidden, out_ch, kernel_size=1, act_type=act_type, fused=fused
        )

    def __call__(self, x: mx.array) -> mx.array:
        y0, y1 = mx.split(self.in_proj(x), 2, axis=-1)
        branches = [y0, y1]
        cur = y1
        for block in self.blocks:
            cur = block(cur)
            branches.append(cur)
        return self.out_proj(mx.concatenate(branches, axis=-1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast with optional residual shortcut."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        pool_size: int = 5,
        act_type: str = "silu",
        shortcut: bool = False,
        fused: bool = True,
    ) -> None:
        super().__init__()
        hidden = in_ch // 2
        self.add = bool(shortcut and in_ch == out_ch)
        self.cv1 = ConvBNAct(
            in_ch, hidden, kernel_size=1, act_type=act_type, fused=fused
        )
        self.pool = nn.MaxPool2d(
            kernel_size=pool_size, stride=1, padding=pool_size // 2
        )
        self.cv2 = ConvBNAct(
            hidden * 4, out_ch, kernel_size=1, act_type=act_type, fused=fused
        )

    def __call__(self, x: mx.array) -> mx.array:
        h = self.cv1(x)
        y1 = self.pool(h)
        y2 = self.pool(y1)
        y3 = self.pool(y2)
        out = self.cv2(mx.concatenate([h, y1, y2, y3], axis=-1))
        return x + out if self.add else out


class PartialAttention(nn.Module):
    """Half-channel self-attention with depthwise positional conv and LeViT QKV."""

    def __init__(
        self, channels: int, act_type: str = "silu", fused: bool = True
    ) -> None:
        super().__init__()
        if channels % 8:
            raise ValueError(f"channels must be divisible by 8, got {channels}")
        half = channels // 2
        value_size = half // PA_HEADS
        key_size = max(16, 16 * math.ceil((value_size // 2) / 16))
        self.half = half
        self.key_size = key_size
        self.value_size = value_size
        self.scale = key_size**-0.5

        self.in_proj = ConvBNAct(
            channels, channels, kernel_size=1, act_type=act_type, fused=fused
        )
        self.pos_embed = ConvBNAct(
            half,
            half,
            kernel_size=3,
            groups=half,
            act=False,
            act_type=act_type,
            fused=fused,
        )
        self.qkv_proj = ConvBNAct(
            half,
            PA_HEADS * (2 * key_size + value_size),
            kernel_size=1,
            act=False,
            act_type=act_type,
            fused=fused,
        )
        self.attn_proj = ConvBNAct(
            half, half, kernel_size=1, act=False, act_type=act_type, fused=fused
        )
        self.mlp = nn.Sequential(
            ConvBNAct(half, 2 * half, kernel_size=1, act_type=act_type, fused=fused),
            ConvBNAct(
                2 * half, half, kernel_size=1, act=False, act_type=act_type, fused=fused
            ),
        )
        self.out_proj = ConvBNAct(
            channels, channels, kernel_size=1, act_type=act_type, fused=fused
        )

    def attend(self, x: mx.array) -> mx.array:
        b, h, w, _ = x.shape
        kd, vd = self.key_size, self.value_size
        qkv = self.qkv_proj(x).reshape(b, h * w, PA_HEADS, 2 * kd + vd)
        qkv = mx.transpose(qkv, (0, 2, 1, 3))  # (B, HEADS, N, 2*kd+vd)
        q, k, v = mx.split(qkv, [kd, 2 * kd], axis=-1)
        scores = mx.matmul(q, mx.swapaxes(k, -1, -2)) * self.scale
        weights = mx.softmax(scores, axis=-1)
        gathered = mx.matmul(weights, v)  # (B, HEADS, N, vd)
        gathered = mx.transpose(gathered, (0, 2, 1, 3)).reshape(b, h, w, self.half)
        return self.attn_proj(gathered)

    def __call__(self, x: mx.array) -> mx.array:
        waiting, active = mx.split(self.in_proj(x), 2, axis=-1)
        active = active + self.pos_embed(active)
        active = active + self.attend(active)
        active = active + self.mlp(active)
        return self.out_proj(mx.concatenate([waiting, active], axis=-1))


# ---------------------------------------------------------------------------
# Neck: CSP-PAFPN
# ---------------------------------------------------------------------------


class CSPPAFPNNeck(nn.Module):
    """Lateral 1x1 projections + SPPF + PartialAttention + CSP-PAFPN."""

    def __init__(
        self,
        in_channels: Tuple[int, int, int],
        out_channels: Tuple[int, int, int],
        depth: int = 2,
        p2_in_channels: int = 0,
        act_type: str = "silu",
        p5_context: str = "peg_bn_attn",
        neck_down: str = "scdown",
        sppf_shortcut: bool = True,
        pan_p5_context: str = "none",
        csp_shortcut: bool = False,
        neck_up4_mode: str = "nearest",
        stage_depths: Optional[Sequence[int]] = None,
        p2_n3_in_channels: int = 0,
        pan5_hidden: int = 0,
        dense_p45: bool = False,
        fused: bool = True,
    ) -> None:
        super().__init__()
        in3, in4, in5 = in_channels
        c3, c4, c5 = out_channels
        self.neck_up4_mode = neck_up4_mode
        d_fpn4, d_fpn3, d_pan4, d_pan5 = (
            tuple(stage_depths)
            if stage_depths is not None
            else (depth, depth, depth, depth)
        )

        def _stage(ic: int, oc: int, d: int, exp: float = 0.5) -> CSPStage:
            return CSPStage(
                ic,
                oc,
                depth=d,
                shortcut=csp_shortcut,
                expansion=exp,
                act_type=act_type,
                fused=fused,
            )

        def _down(ch: int) -> nn.Module:
            if neck_down == "scdown":
                return SCDown(
                    ch, ch, kernel_size=3, stride=2, act_type=act_type, fused=fused
                )
            return ConvBNAct(
                ch, ch, kernel_size=3, stride=2, act_type=act_type, fused=fused
            )

        if p2_in_channels > 0:
            p2_proj_ch = max(64, c3 // 2)
            self.p2_proj = ConvBNAct(
                p2_in_channels,
                p2_proj_ch,
                kernel_size=2,
                stride=2,
                padding=0,
                act_type=act_type,
                fused=fused,
            )
            lat3_in = in3 + p2_proj_ch
        else:
            self.p2_proj = None
            lat3_in = in3

        if p2_n3_in_channels > 0:
            self.p2_to_n3 = nn.Sequential(
                ConvBNAct(
                    p2_n3_in_channels,
                    64,
                    kernel_size=2,
                    stride=2,
                    padding=0,
                    act_type=act_type,
                    fused=fused,
                ),
                nn.Conv2d(64, c3, kernel_size=1, bias=True),
            )
        else:
            self.p2_to_n3 = None

        self.lat3 = ConvBNAct(
            lat3_in, c3, kernel_size=1, act_type=act_type, fused=fused
        )
        self.lat4 = ConvBNAct(in4, c4, kernel_size=1, act_type=act_type, fused=fused)
        self.lat5 = ConvBNAct(in5, c5, kernel_size=1, act_type=act_type, fused=fused)
        self.sppf = SPPF(
            c5, c5, pool_size=5, act_type=act_type, shortcut=sppf_shortcut, fused=fused
        )
        self.p5_ctx = (
            PartialAttention(c5, act_type=act_type, fused=fused)
            if p5_context == "peg_bn_attn"
            else None
        )

        self.fpn_p4 = _stage(c5 + c4, c4, d_fpn4)
        self.fpn_p3 = _stage(c4 + c3, c3, d_fpn3)

        self.down_p3 = _down(c3)
        self.pan_p4 = _stage(c3 + c4, c4, d_pan4)
        self.down_p4 = (
            ConvBNAct(c4, c4, kernel_size=3, stride=2, act_type=act_type, fused=fused)
            if dense_p45
            else _down(c4)
        )
        pan5_exp = (pan5_hidden / c5) if pan5_hidden else 0.5
        self.pan_p5 = _stage(c4 + c5, c5, d_pan5, exp=pan5_exp)
        self.pan_p5_ctx = (
            PartialAttention(c5, act_type=act_type, fused=fused)
            if pan_p5_context == "peg_bn_attn"
            else None
        )

    def __call__(
        self,
        feats: Tuple[mx.array, mx.array, mx.array],
        p2: Optional[mx.array] = None,
    ) -> Tuple[mx.array, mx.array, mx.array]:
        p3, p4, p5 = feats
        if self.p2_proj is not None and p2 is not None:
            p2_s8 = resize_nearest(self.p2_proj(p2), p3.shape[1], p3.shape[2])
            p3 = mx.concatenate([p3, p2_s8], axis=-1)

        p3 = self.lat3(p3)
        p4 = self.lat4(p4)
        p5 = self.sppf(self.lat5(p5))
        if self.p5_ctx is not None:
            p5 = self.p5_ctx(p5)

        up5 = resize_nearest(p5, p4.shape[1], p4.shape[2])
        n4 = self.fpn_p4(mx.concatenate([up5, p4], axis=-1))

        if self.neck_up4_mode == "bilinear":
            up4 = resize_bilinear(n4, p3.shape[1], p3.shape[2])
        else:
            up4 = resize_nearest(n4, p3.shape[1], p3.shape[2])
        n3 = self.fpn_p3(mx.concatenate([up4, p3], axis=-1))

        if self.p2_to_n3 is not None and p2 is not None:
            p2_res = resize_nearest(self.p2_to_n3(p2), n3.shape[1], n3.shape[2])
            n3 = n3 + p2_res

        o4 = self.pan_p4(mx.concatenate([self.down_p3(n3), n4], axis=-1))
        o5 = self.pan_p5(mx.concatenate([self.down_p4(o4), p5], axis=-1))
        if self.pan_p5_ctx is not None:
            o5 = self.pan_p5_ctx(o5)
        return n3, o4, o5


# ---------------------------------------------------------------------------
# Segmentation Prototype Heads
# ---------------------------------------------------------------------------


class ClsHead(nn.Module):
    """GAP -> optional 1x1 conv+ReLU -> Linear classification head."""

    def __init__(self, in_ch: int, num_classes: int = 1000, head_dim: int = 0) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.last_conv = (
            nn.Conv2d(in_ch, self.head_dim, kernel_size=1, bias=False)
            if self.head_dim > 0
            else None
        )
        fc_in = self.head_dim if self.head_dim > 0 else in_ch
        self.fc = nn.Linear(fc_in, int(num_classes), bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        x = mx.mean(x, axis=(1, 2), keepdims=True)
        if self.last_conv is not None:
            x = nn.relu(self.last_conv(x))
        x = x.reshape(x.shape[0], -1)
        return self.fc(x)


class LibreYOLO26Classifier(nn.Module):
    """Pure MLX LibreYOLO26 Image Classifier (HGNetv2 + ClsHead)."""

    def __init__(self, config: LibreYOLO26Config) -> None:
        super().__init__()
        self.config = config
        self.task = "cls"
        self.num_classes = int(config.num_classes)
        self.backbone = HGNetv2Backbone(
            model_name=config.backbone,
            strip_lab=config.strip_lab,
            fast_stem=config.fast_stem,
            fast_stem_act=config.fast_stem_act,
            fast_stem_mid_ch=config.fast_stem_mid_ch,
            fast_stem_refine=config.fast_stem_refine,
            backbone_trim_s2=config.backbone_trim_s2,
            normalize_input=config.normalize_input,
            fused=config.fused,
        )
        self.head = ClsHead(
            in_ch=self.backbone.channels[-1],
            num_classes=self.num_classes,
            head_dim=config.head_dim,
        )

    def __call__(self, x: mx.array) -> mx.array:
        return self.head(self.backbone(x)[-1])


class LibreYOLO26(nn.Module):
    """Pure MLX LibreYOLO26 detector / segmenter / pose estimator / OBB detector."""

    def __init__(self, config: LibreYOLO26Config) -> None:
        super().__init__()
        if config.task not in ("det", "seg", "pose", "obb"):
            raise ValueError(
                f"Expected task in ('det','seg','pose','obb'), got {config.task!r}"
            )
        self.config = config
        self.task = config.task
        self.num_classes = int(config.num_classes)
        self.num_masks = int(config.num_masks) if config.task == "seg" else 0
        self.num_keypoints = int(config.num_keypoints) if config.task == "pose" else 0
        self.pose_dcc = bool(config.pose_dcc) and config.task == "pose"

        self.backbone = HGNetv2Backbone(
            model_name=config.backbone,
            strip_lab=config.strip_lab,
            fast_stem=config.fast_stem,
            fast_stem_act=config.fast_stem_act,
            fast_stem_mid_ch=config.fast_stem_mid_ch,
            fast_stem_refine=config.fast_stem_refine,
            backbone_trim_s2=config.backbone_trim_s2,
            normalize_input=config.normalize_input,
            fused=config.fused,
        )
        in_p345 = (
            self.backbone.channels[1],
            self.backbone.channels[2],
            self.backbone.channels[3],
        )
        p2_ch = self.backbone.channels[0]
        self.neck = CSPPAFPNNeck(
            in_channels=in_p345,
            out_channels=tuple(config.neck_channels),
            depth=config.neck_depth,
            p2_in_channels=p2_ch if config.p2_fusion else 0,
            act_type=config.neck_act,
            p5_context=config.p5_context,
            neck_down=config.neck_down,
            sppf_shortcut=config.sppf_shortcut,
            pan_p5_context=config.pan_p5_context,
            csp_shortcut=config.csp_shortcut,
            neck_up4_mode=config.neck_up4_mode,
            stage_depths=config.neck_stage_depths,
            p2_n3_in_channels=p2_ch if config.p2_bridge == "n3_fact" else 0,
            pan5_hidden=config.pan5_hidden,
            dense_p45=config.dense_p45,
            fused=config.fused,
        )
        need_head_p2 = (
            self.num_masks > 0 and config.proto_fusion in ("p2p3p4", "v3_edge")
        ) or config.p2_bridge == "box"
        self.head = DecoupledDetectHead(
            in_channels=tuple(config.neck_channels),
            config=config,
            p2_channels=p2_ch if need_head_p2 else 0,
        )

    def __call__(self, x: mx.array):
        p2, p3, p4, p5 = self.backbone(x)
        neck_p2 = (
            p2
            if (self.config.p2_fusion or self.config.p2_bridge == "n3_fact")
            else None
        )
        neck_feats = self.neck((p3, p4, p5), p2=neck_p2)
        head_p2 = (
            p2
            if (
                (
                    self.num_masks > 0
                    and self.config.proto_fusion in ("p2p3p4", "v3_edge")
                )
                or self.config.p2_bridge == "box"
            )
            else None
        )
        return self.head(neck_feats, p2=head_p2)


def build_model(config: LibreYOLO26Config) -> nn.Module:
    if config.task == "cls":
        return LibreYOLO26Classifier(config)
    return LibreYOLO26(config)


# ---------------------------------------------------------------------------
# Pure MLX Conv+BN Fusion
# ---------------------------------------------------------------------------


def fuse_conv_bn_mlx(conv: nn.Conv2d, bn: nn.BatchNorm) -> nn.Conv2d:
    """Analytically fold an MLX BatchNorm into its preceding Conv2d (FP32 math)."""
    w = conv.weight.astype(mx.float32)  # (O, kH, kW, I/g)
    gamma = (
        bn.weight.astype(mx.float32)
        if bn.weight is not None
        else mx.ones((w.shape[0],), dtype=mx.float32)
    )
    beta = (
        bn.bias.astype(mx.float32)
        if bn.bias is not None
        else mx.zeros((w.shape[0],), dtype=mx.float32)
    )
    mean = bn.running_mean.astype(mx.float32)
    var = bn.running_var.astype(mx.float32)
    scale = gamma / mx.sqrt(var + bn.eps)
    w_fused = w * scale.reshape(-1, 1, 1, 1)
    if "bias" in conv and conv.bias is not None:
        b_fused = (conv.bias.astype(mx.float32) - mean) * scale + beta
    else:
        b_fused = -mean * scale + beta

    out_ch = w.shape[0]
    fused_conv = nn.Conv2d(
        in_channels=conv.weight.shape[-1] * conv.groups,
        out_channels=out_ch,
        kernel_size=(w.shape[1], w.shape[2]),
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
    )
    fused_conv.weight = w_fused.astype(conv.weight.dtype)
    fused_conv.bias = b_fused.astype(conv.weight.dtype)
    return fused_conv


def fuse_model(model: nn.Module) -> nn.Module:
    """Recursively fuse unfused Conv+BN blocks and DCC linear+BN in-place."""
    model.eval()

    def _visit(mod):
        if isinstance(mod, list):
            for item in mod:
                _visit(item)
            return
        if not isinstance(mod, nn.Module):
            return
        if (
            hasattr(mod, "conv")
            and hasattr(mod, "bn")
            and isinstance(mod.conv, nn.Conv2d)
            and isinstance(mod.bn, nn.BatchNorm)
        ):
            mod.conv = fuse_conv_bn_mlx(mod.conv, mod.bn)
            mod.bn = None
            if hasattr(mod, "fused"):
                mod.fused = True
        if (
            isinstance(mod, DynamicCoordinateClassifier)
            and mod.pose_to_kpts_bn is not None
        ):
            bn = mod.pose_to_kpts_bn
            fc = mod.pose_to_kpts_fc
            w = fc.weight.astype(mx.float32)
            b = (
                fc.bias.astype(mx.float32)
                if "bias" in fc and fc.bias is not None
                else mx.zeros((w.shape[0],), dtype=mx.float32)
            )
            scale = bn.weight.astype(mx.float32) / mx.sqrt(
                bn.running_var.astype(mx.float32) + bn.eps
            )
            fc.weight = (w * scale[:, None]).astype(fc.weight.dtype)
            fc.bias = (
                (b - bn.running_mean.astype(mx.float32)) * scale
                + bn.bias.astype(mx.float32)
            ).astype(fc.weight.dtype)
            mod.pose_to_kpts_bn = None
        for v in mod.values():
            if isinstance(v, (nn.Module, list)):
                _visit(v)

    _visit(model)
    if hasattr(model, "config"):
        model.config.fused = True
    return model


# ---------------------------------------------------------------------------
# Pure MLX NMS & Geometry Helpers
# ---------------------------------------------------------------------------


def box_iou(box1: mx.array, box2: mx.array) -> mx.array:
    """Pairwise IoU between xyxy box arrays (N, 4) and (M, 4)."""
    x1 = mx.maximum(box1[:, 0:1], box2[:, 0].reshape(1, -1))
    y1 = mx.maximum(box1[:, 1:2], box2[:, 1].reshape(1, -1))
    x2 = mx.minimum(box1[:, 2:3], box2[:, 2].reshape(1, -1))
    y2 = mx.minimum(box1[:, 3:4], box2[:, 3].reshape(1, -1))
    inter = mx.maximum(x2 - x1, 0.0) * mx.maximum(y2 - y1, 0.0)
    area1 = mx.maximum(box1[:, 2] - box1[:, 0], 0.0) * mx.maximum(
        box1[:, 3] - box1[:, 1], 0.0
    )
    area2 = mx.maximum(box2[:, 2] - box2[:, 0], 0.0) * mx.maximum(
        box2[:, 3] - box2[:, 1], 0.0
    )
    union = area1.reshape(-1, 1) + area2.reshape(1, -1) - inter
    return inter / mx.maximum(union, 1e-7)


def non_max_suppression(
    boxes_xyxy: mx.array,
    scores: mx.array,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.7,
    max_det: int = 300,
    max_nms: int = 10000,
) -> List[Tuple[mx.array, mx.array, mx.array, mx.array]]:
    """Per-class multi-label batched NMS matching ly26.core.postprocess.

    Returns a list (len B) of `(boxes, scores, labels, anchor_indices)`.
    """
    import numpy as np

    results: List[Tuple[mx.array, mx.array, mx.array, mx.array]] = []
    b_all = np.asarray(boxes_xyxy)
    s_all = np.asarray(scores)
    for bi in range(b_all.shape[0]):
        bx = b_all[bi]
        sc = s_all[bi]
        cand_a, cand_c = np.nonzero(sc > conf_thresh)
        if cand_a.size == 0:
            results.append(
                (
                    mx.zeros((0, 4), dtype=mx.float32),
                    mx.zeros((0,), dtype=mx.float32),
                    mx.zeros((0,), dtype=mx.int32),
                    mx.zeros((0,), dtype=mx.int32),
                )
            )
            continue
        cb = bx[cand_a]
        cs = sc[cand_a, cand_c]
        cc = cand_c.astype(np.int32)
        valid = (cb[:, 2] > cb[:, 0]) & (cb[:, 3] > cb[:, 1])
        cb, cs, cc, cand_a = cb[valid], cs[valid], cc[valid], cand_a[valid]
        if cs.size == 0:
            results.append(
                (
                    mx.zeros((0, 4), dtype=mx.float32),
                    mx.zeros((0,), dtype=mx.float32),
                    mx.zeros((0,), dtype=mx.int32),
                    mx.zeros((0,), dtype=mx.int32),
                )
            )
            continue
        order = np.argsort(-cs, kind="mergesort")[:max_nms]
        cb, cs, cc, cand_a = cb[order], cs[order], cc[order], cand_a[order]

        shift = max(0.0, float(-cb.min()))
        coord_range = float((cb + shift).max()) + 1.0
        nb = cb + shift + (cc[:, None].astype(np.float32) * coord_range)

        x1, y1, x2, y2 = nb[:, 0], nb[:, 1], nb[:, 2], nb[:, 3]
        areas = np.maximum(x2 - x1, 0.0) * np.maximum(y2 - y1, 0.0)
        suppressed = np.zeros(cs.size, dtype=bool)
        keep: List[int] = []
        for i in range(cs.size):
            if suppressed[i]:
                continue
            keep.append(i)
            if len(keep) >= max_det:
                break
            rem = np.nonzero(~suppressed[i + 1 :])[0] + (i + 1)
            if rem.size == 0:
                break
            xx1 = np.maximum(x1[i], x1[rem])
            yy1 = np.maximum(y1[i], y1[rem])
            xx2 = np.minimum(x2[i], x2[rem])
            yy2 = np.minimum(y2[i], y2[rem])
            inter = np.maximum(xx2 - xx1, 0.0) * np.maximum(yy2 - yy1, 0.0)
            union = areas[i] + areas[rem] - inter
            ious = inter / np.maximum(union, 1e-7)
            suppressed[rem[ious > iou_thresh]] = True

        k = np.asarray(keep, dtype=np.int64)
        results.append(
            (
                mx.array(cb[k], dtype=mx.float32),
                mx.array(cs[k], dtype=mx.float32),
                mx.array(cc[k], dtype=mx.int32),
                mx.array(cand_a[k].astype(np.int32), dtype=mx.int32),
            )
        )
    return results


# ---------------------------------------------------------------------------
# Strict Weight Loader (Zero PyTorch)
# ---------------------------------------------------------------------------


def _resolve_child(obj, name: str):
    if isinstance(obj, list):
        return obj[int(name)]
    layers = getattr(obj, "layers", None)
    if layers is not None and name.isdigit():
        return layers[int(name)]
    return getattr(obj, name)


def load_weights(
    model: nn.Module, weights: Dict[str, mx.array], strict: bool = True
) -> None:
    """Load converted MLX safetensors dict into LibreYOLO26 / LibreYOLO26Classifier."""
    model.eval()
    expected = dict(_flatten_params(model))
    loaded = set()
    missing = []
    unexpected = []
    mismatched = []

    for key, val in weights.items():
        if key not in expected:
            unexpected.append(key)
            continue
        tgt = expected[key]
        if tuple(tgt.shape) != tuple(val.shape):
            mismatched.append(
                f"{key}: got {tuple(val.shape)} vs expected {tuple(tgt.shape)}"
            )
            continue
        parts = key.split(".")
        obj = model
        for p in parts[:-1]:
            obj = _resolve_child(obj, p)
        setattr(obj, parts[-1], val)
        loaded.add(key)

    missing = sorted(set(expected.keys()) - loaded)
    if strict and (missing or unexpected or mismatched):
        raise ValueError(
            f"Weight load mismatch: missing={len(missing)} ({missing[:5]}), "
            f"unexpected={len(unexpected)} ({unexpected[:5]}), "
            f"mismatched={len(mismatched)} ({mismatched[:3]})"
        )


def _flatten_params(module, prefix: str = "") -> List[Tuple[str, mx.array]]:
    items: List[Tuple[str, mx.array]] = []
    if isinstance(module, nn.Sequential):
        for idx, elem in enumerate(module.layers):
            items.extend(_flatten_params(elem, f"{prefix}{idx}."))
        return items
    if isinstance(module, nn.Module):
        for k, v in module.items():
            full = f"{prefix}{k}"
            if isinstance(v, mx.array):
                if k in ("_mean", "_std", "x_base", "y_base", "inv_dim_t"):
                    continue
                items.append((full, v))
            elif isinstance(v, nn.Module):
                items.extend(_flatten_params(v, f"{full}."))
            elif isinstance(v, list):
                for idx, elem in enumerate(v):
                    if isinstance(elem, nn.Module):
                        items.extend(_flatten_params(elem, f"{full}.{idx}."))
    return items
