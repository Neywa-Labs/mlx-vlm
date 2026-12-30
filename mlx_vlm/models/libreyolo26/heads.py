"""Multi-task heads for LibreYOLO26 (seg prototypes, DCC pose, OBB, detect)."""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn

from .backbone import (
    ConvBNAct,
    DWConvBlock,
    StripContext2D,
    resize_bilinear,
    resize_nearest,
)
from .config import LibreYOLO26Config

MIN_OBB_SIDE = 0.001


def _make_proto_refine(
    ch: int, mode: str, act_type: str = "silu", fused: bool = True
) -> nn.Module:
    if mode == "dw_pw":
        return DWConvBlock(ch, ch, kernel_size=3, act_type=act_type, fused=fused)
    if mode == "g4":
        groups = 4 if (ch % 4 == 0) else 1
        return nn.Sequential(
            ConvBNAct(
                ch, ch, kernel_size=3, groups=groups, act_type=act_type, fused=fused
            ),
            ConvBNAct(ch, ch, kernel_size=1, act_type=act_type, fused=fused),
        )
    if mode == "dense":
        return ConvBNAct(ch, ch, kernel_size=3, act_type=act_type, fused=fused)
    raise ValueError(f"Unsupported proto_block={mode!r}")


class FusedEdgeProtoTrunk(nn.Module):
    """Mask prototype basis fusing P3/P4/P5 at stride 8 with P2 edges at stride 4."""

    def __init__(
        self,
        in_channels: Tuple[int, int, int],
        p2_channels: int,
        proto_ch: int = 128,
        num_masks: int = 64,
        proto_block: str = "hybrid",
        act_type: str = "silu",
        fused: bool = True,
    ) -> None:
        super().__init__()
        self.p3_lat = ConvBNAct(
            in_channels[0], proto_ch, kernel_size=1, act_type=act_type, fused=fused
        )
        self.p4_lat = ConvBNAct(
            in_channels[1], proto_ch, kernel_size=1, act_type=act_type, fused=fused
        )
        self.p5_lat = ConvBNAct(
            in_channels[2], proto_ch, kernel_size=1, act_type=act_type, fused=fused
        )

        s8_mode = "dense" if proto_block == "hybrid" else proto_block
        s4_mode = "dw_pw" if proto_block == "hybrid" else proto_block
        self.s8_refine = _make_proto_refine(
            proto_ch, s8_mode, act_type=act_type, fused=fused
        )
        self.p2_lat = (
            ConvBNAct(
                p2_channels, proto_ch, kernel_size=1, act_type=act_type, fused=fused
            )
            if p2_channels > 0
            else None
        )
        self.s4_refine1 = _make_proto_refine(
            proto_ch, s4_mode, act_type=act_type, fused=fused
        )
        self.s4_refine2 = _make_proto_refine(
            proto_ch, s4_mode, act_type=act_type, fused=fused
        )
        self.out_proj = ConvBNAct(
            proto_ch,
            num_masks,
            kernel_size=1,
            act=False,
            act_type=act_type,
            fused=fused,
        )

    def __call__(
        self, feats: Sequence[mx.array], p2: Optional[mx.array] = None
    ) -> mx.array:
        p3, p4, p5 = feats[0], feats[1], feats[2]
        h8, w8 = p3.shape[1], p3.shape[2]
        s8 = (
            self.p3_lat(p3)
            + resize_bilinear(self.p4_lat(p4), h8, w8)
            + resize_bilinear(self.p5_lat(p5), h8, w8)
        )
        s8 = s8 + self.s8_refine(s8)
        h4, w4 = (
            (p2.shape[1], p2.shape[2])
            if (p2 is not None and self.p2_lat is not None)
            else (h8 * 2, w8 * 2)
        )
        s4 = resize_bilinear(s8, h4, w4)
        if p2 is not None and self.p2_lat is not None:
            s4 = s4 + self.p2_lat(p2)
        s4 = s4 + self.s4_refine1(s4)
        s4 = s4 + self.s4_refine2(s4)
        return self.out_proj(s4)


class MultiScaleProtoNet(nn.Module):
    """Legacy p2p3p4 prototype network."""

    def __init__(
        self,
        in_channels: Tuple[int, int, int],
        p2_channels: int,
        proto_ch: int = 256,
        num_masks: int = 32,
        p2_proj_ch: int = 64,
        fused: bool = True,
    ) -> None:
        super().__init__()
        self.p4_proj = ConvBNAct(
            in_channels[1], in_channels[0], kernel_size=1, fused=fused
        )
        self.p3_conv = ConvBNAct(in_channels[0], proto_ch, kernel_size=3, fused=fused)
        self.p2_proj = (
            ConvBNAct(p2_channels, p2_proj_ch, kernel_size=1, fused=fused)
            if p2_channels > 0
            else None
        )
        fuse_in = proto_ch + (p2_proj_ch if p2_channels > 0 else 0)
        self.fuse = nn.Sequential(
            ConvBNAct(fuse_in, proto_ch, kernel_size=3, fused=fused),
            ConvBNAct(proto_ch, proto_ch, kernel_size=3, fused=fused),
            ConvBNAct(proto_ch, num_masks, kernel_size=1, act=False, fused=fused),
        )

    def __call__(
        self, feats: Sequence[mx.array], p2: Optional[mx.array] = None
    ) -> mx.array:
        p3, p4 = feats[0], feats[1]
        x = self.p3_conv(
            p3 + resize_bilinear(self.p4_proj(p4), p3.shape[1], p3.shape[2])
        )
        h4, w4 = (
            (p2.shape[1], p2.shape[2])
            if (p2 is not None and self.p2_proj is not None)
            else (x.shape[1] * 2, x.shape[2] * 2)
        )
        x = resize_bilinear(x, h4, w4)
        if p2 is not None and self.p2_proj is not None:
            x = mx.concatenate([x, self.p2_proj(p2)], axis=-1)
        return self.fuse(x)


# ---------------------------------------------------------------------------
# Pose Dynamic Coordinate Classifier (RTMO-style, Apache-2.0)
# ---------------------------------------------------------------------------


class FusedSkeletonGAU(nn.Module):
    """Per-joint gated attention unit across the K keypoints of one person."""

    def __init__(
        self,
        num_keypoints: int = 17,
        dim: int = 128,
        s: int = 128,
        expansion: int = 2,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.num_keypoints = int(num_keypoints)
        self.dim = int(dim)
        self.e = int(dim * expansion)
        self.s = int(s)
        self.eps = float(eps)
        self.sqrt_s = math.sqrt(float(s))

        self.norm_g = mx.ones((1,), dtype=mx.float32)
        self.uv = nn.Linear(self.dim, 2 * self.e + self.s, bias=False)
        self.o = nn.Linear(self.e, self.dim, bias=False)
        self.gamma_q = mx.ones((self.s,), dtype=mx.float32)
        self.gamma_k = mx.ones((self.s,), dtype=mx.float32)
        self.beta_q = mx.zeros((self.num_keypoints, self.s), dtype=mx.float32)
        self.beta_k = mx.zeros((self.num_keypoints, self.s), dtype=mx.float32)
        self.res_scale = mx.ones((self.dim,), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        rms = mx.sqrt(mx.maximum(mx.mean(x * x, axis=-1, keepdims=True), self.eps))
        x_norm = (x / rms) * self.norm_g
        uv = nn.silu(self.uv(x_norm))
        u, v, base = mx.split(uv, [self.e, 2 * self.e], axis=-1)
        q = base * self.gamma_q + self.beta_q
        k = base * self.gamma_k + self.beta_k
        qk = mx.matmul(q, mx.swapaxes(k, -1, -2)) * (1.0 / self.sqrt_s)
        attn = nn.relu(qk)
        attn = attn * attn
        out = self.o(u * mx.matmul(attn, v))
        return x * self.res_scale + out


class DynamicCoordinateClassifier(nn.Module):
    """Pure MLX RTMO Dynamic Coordinate Classifier for LibreYOLO26-Pose."""

    def __init__(
        self,
        in_channels: int = 256,
        num_keypoints: int = 17,
        feat_channels: int = 128,
        spe_channels: int = 128,
        num_bins: Sequence[int] = (192, 256),
        bbox_padding: float = 1.25,
        spe_temperature: float = 300.0,
        fused: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_keypoints = int(num_keypoints)
        self.feat_channels = int(feat_channels)
        self.spe_channels = int(spe_channels)
        self.num_bins = (int(num_bins[0]), int(num_bins[1]))
        self.bbox_padding = float(bbox_padding)
        self.spe_temperature = float(spe_temperature)

        out_kpt_dim = self.num_keypoints * self.feat_channels
        self.pose_to_kpts_fc = nn.Linear(self.in_channels, out_kpt_dim, bias=True)
        self.pose_to_kpts_bn = None if fused else nn.BatchNorm(out_kpt_dim, eps=1e-5)
        self.gau = FusedSkeletonGAU(
            num_keypoints=self.num_keypoints,
            dim=self.feat_channels,
            s=self.feat_channels,
            expansion=2,
        )
        self.x_fc = nn.Linear(self.spe_channels, self.feat_channels, bias=True)
        self.y_fc = nn.Linear(self.spe_channels, self.feat_channels, bias=True)

        self.x_base = mx.linspace(-0.5, 0.5, self.num_bins[0]).astype(mx.float32)
        self.y_base = mx.linspace(-0.5, 0.5, self.num_bins[1]).astype(mx.float32)
        half = self.spe_channels // 2
        dim_t = self.spe_temperature ** (
            mx.arange(half, dtype=mx.float32) / float(half)
        )
        self.inv_dim_t = (1.0 / dim_t).astype(mx.float32)

    def forward_decode(
        self,
        pose_vecs: mx.array,  # (..., C)
        boxes_xyxy: mx.array,  # (..., 4) pixels
        grids: mx.array,  # (..., 2) pixels (anchor * stride)
    ) -> mx.array:
        lead_shape = pose_vecs.shape[:-1]
        n_tot = int(pose_vecs[..., 0].size)
        if n_tot == 0:
            return mx.zeros((*lead_shape, self.num_keypoints, 2), dtype=mx.float32)
        flat_pv = pose_vecs.reshape(n_tot, self.in_channels)
        h = self.pose_to_kpts_fc(flat_pv)
        if self.pose_to_kpts_bn is not None:
            h = self.pose_to_kpts_bn(h)
        kpt_feats = h.reshape(*lead_shape, self.num_keypoints, self.feat_channels)
        kpt_feats = self.gau(kpt_feats)

        cx = 0.5 * (boxes_xyxy[..., 0:1] + boxes_xyxy[..., 2:3]) - grids[..., 0:1]
        cy = 0.5 * (boxes_xyxy[..., 1:2] + boxes_xyxy[..., 3:4]) - grids[..., 1:2]
        sx = (
            mx.maximum(boxes_xyxy[..., 2:3] - boxes_xyxy[..., 0:1], 16.0)
            * self.bbox_padding
        )
        sy = (
            mx.maximum(boxes_xyxy[..., 3:4] - boxes_xyxy[..., 1:2], 16.0)
            * self.bbox_padding
        )

        view_ones = (1,) * len(lead_shape)
        xb = self.x_base.astype(pose_vecs.dtype).reshape(*view_ones, -1)
        yb = self.y_base.astype(pose_vecs.dtype).reshape(*view_ones, -1)
        inv_dt = self.inv_dim_t.astype(pose_vecs.dtype).reshape(*view_ones, 1, -1)

        x_bins_rel = xb * sx + cx
        y_bins_rel = yb * sy + cy

        fx = x_bins_rel[..., None] * inv_dt
        fy = y_bins_rel[..., None] * inv_dt
        spe_x = mx.concatenate([mx.cos(fx), mx.sin(fx)], axis=-1)
        spe_y = mx.concatenate([mx.cos(fy), mx.sin(fy)], axis=-1)

        x_enc = mx.swapaxes(self.x_fc(spe_x), -1, -2)
        y_enc = mx.swapaxes(self.y_fc(spe_y), -1, -2)

        x_logits = mx.clip(mx.matmul(kpt_feats, x_enc), -50.0, 50.0)
        y_logits = mx.clip(mx.matmul(kpt_feats, y_enc), -50.0, 50.0)
        x_prob = mx.softmax(x_logits, axis=-1)
        y_prob = mx.softmax(y_logits, axis=-1)

        px = mx.sum(x_prob * x_bins_rel[..., None, :], axis=-1) + grids[..., 0:1]
        py = mx.sum(y_prob * y_bins_rel[..., None, :], axis=-1) + grids[..., 1:2]
        return mx.stack([px, py], axis=-1)


# ---------------------------------------------------------------------------
# Grid & box decoding helpers (exact match to ly26/boxes.py & ly26/tasks/obb.py)
# ---------------------------------------------------------------------------


def cell_centers(
    sizes: Sequence[Tuple[int, int]],
    strides: Sequence[int],
) -> Tuple[mx.array, mx.array]:
    """Return anchor centers (N, 2) in grid cells and strides (N, 1) in pixels."""
    centers, cell_strides = [], []
    for (height, width), stride in zip(sizes, strides):
        sx = mx.arange(width, dtype=mx.float32) + 0.5
        sy = mx.arange(height, dtype=mx.float32) + 0.5
        gy, gx = mx.meshgrid(sy, sx, indexing="ij")
        centers.append(mx.stack([gx.reshape(-1), gy.reshape(-1)], axis=-1))
        cell_strides.append(
            mx.full((height * width, 1), float(stride), dtype=mx.float32)
        )
    return mx.concatenate(centers, axis=0), mx.concatenate(cell_strides, axis=0)


def boxes_from_distances(
    ltrb: mx.array, centers: mx.array, strides: mx.array
) -> mx.array:
    """Decode (..., 4) ltrb distances into pixel xyxy boxes."""
    tl = (centers - ltrb[..., :2]) * strides
    br = (centers + ltrb[..., 2:]) * strides
    return mx.concatenate([tl, br], axis=-1)


def decode_obb_ltrb_uv(
    ltrb: mx.array,
    raw_uv: mx.array,
    anchors: mx.array,
    strides: mx.array,
    eps: float = 1e-4,
) -> mx.array:
    """Decode ltrb distances + 2D orientation vector (u, v) -> (cx, cy, w, h, theta)."""
    u = raw_uv[..., 0:1]
    v = raw_uv[..., 1:2]
    inv_n = mx.rsqrt(u * u + v * v + eps)
    c = u * inv_n
    s = v * inv_n

    left, top, right, bottom = mx.split(ltrb, 4, axis=-1)
    cell_x, cell_y = mx.split(anchors, 2, axis=-1)
    along = 0.5 * (right - left)
    across = 0.5 * (bottom - top)
    cx = (cell_x + along * c - across * s) * strides
    cy = (cell_y + along * s + across * c) * strides
    w = mx.maximum(left + right, MIN_OBB_SIDE) * strides
    h = mx.maximum(top + bottom, MIN_OBB_SIDE) * strides
    c_safe = mx.where(c >= 0.0, mx.maximum(c, 1e-4), mx.minimum(c, -1e-4))
    theta = mx.arctan(s / c_safe)
    return mx.concatenate([cx, cy, w, h, theta], axis=-1)


def decode_obb_ltrb_angle(
    ltrb: mx.array,
    raw_angle: mx.array,
    anchors: mx.array,
    strides: mx.array,
) -> mx.array:
    if raw_angle.shape[-1] == 2:
        return decode_obb_ltrb_uv(ltrb, raw_angle, anchors, strides)
    theta = (mx.sigmoid(raw_angle) - 0.5) * math.pi
    c, s = mx.cos(theta), mx.sin(theta)
    left, top, right, bottom = mx.split(ltrb, 4, axis=-1)
    cell_x, cell_y = mx.split(anchors, 2, axis=-1)
    along = 0.5 * (right - left)
    across = 0.5 * (bottom - top)
    cx = (cell_x + along * c - across * s) * strides
    cy = (cell_y + along * s + across * c) * strides
    w = mx.maximum(left + right, MIN_OBB_SIDE) * strides
    h = mx.maximum(top + bottom, MIN_OBB_SIDE) * strides
    return mx.concatenate([cx, cy, w, h, theta], axis=-1)


# ---------------------------------------------------------------------------
# Decoupled Multi-Task Head
# ---------------------------------------------------------------------------


class DecoupledDetectHead(nn.Module):
    """Decoupled anchor-free head supporting det, seg, pose (DCC & direct), and obb."""

    def __init__(
        self,
        in_channels: Tuple[int, int, int],
        config: LibreYOLO26Config,
        p2_channels: int = 0,
    ) -> None:
        super().__init__()
        fused = config.fused
        act = config.head_act
        self.num_classes = int(config.num_classes)
        self.signed_ltrb = bool(config.signed_ltrb)
        self.head_type = config.head_type
        self.num_masks = int(config.num_masks) if config.task == "seg" else 0
        self.num_keypoints = int(config.num_keypoints) if config.task == "pose" else 0
        self.is_obb = config.task == "obb"
        self.pose_p45_only = (
            bool(config.pose_p45_only)
            and self.num_keypoints > 0
            and len(in_channels) >= 3
        )
        self.pose_dcc_enabled = bool(config.pose_dcc) and self.num_keypoints > 0
        self.strides: Tuple[int, ...] = (16, 32) if self.pose_p45_only else (8, 16, 32)

        p3_in_ch = int(in_channels[0])
        head_in = in_channels[1:] if self.pose_p45_only else in_channels
        self.num_scales = len(head_in)
        self.p2_box_channels = (
            0
            if self.pose_p45_only
            else (p2_channels if config.p2_bridge == "box" else 0)
        )

        # Box towers
        reg_ch = max(64, p3_in_ch // 4)
        if config.head_box_widths is not None:
            fbw = tuple(int(v) for v in config.head_box_widths)
            box_widths = fbw[1:] if (self.pose_p45_only and len(fbw) == 3) else fbw
        else:
            box_widths = (reg_ch,) * self.num_scales
        self.box_towers = [
            nn.Sequential(
                ConvBNAct(c, bw, kernel_size=3, act_type=act, fused=fused),
                ConvBNAct(bw, bw, kernel_size=3, act_type=act, fused=fused),
                nn.Conv2d(bw, 4, kernel_size=1, bias=True),
            )
            for c, bw in zip(head_in, box_widths)
        ]
        self.p2_to_box = (
            nn.Conv2d(
                self.p2_box_channels,
                box_widths[0],
                kernel_size=2,
                stride=2,
                padding=0,
                bias=True,
            )
            if self.p2_box_channels > 0
            else None
        )

        # Cls towers
        if self.head_type == "dw":
            cls_ch = max(p3_in_ch, min(self.num_classes, 128))
            if config.head_cls_widths is not None:
                fcw = tuple(int(v) for v in config.head_cls_widths)
                cls_widths = fcw[1:] if (self.pose_p45_only and len(fcw) == 3) else fcw
            else:
                cls_widths = (cls_ch,) * self.num_scales
            self.cls_stems = [
                nn.Sequential(
                    DWConvBlock(c, w, kernel_size=3, act_type=act, fused=fused),
                    DWConvBlock(
                        w,
                        w,
                        kernel_size=(
                            config.head_p3_dw_k
                            if (idx == 0 and not self.pose_p45_only)
                            else 3
                        ),
                        act_type=act,
                        fused=fused,
                    ),
                )
                for idx, (c, w) in enumerate(zip(head_in, cls_widths))
            ]
            self.ctx_s16_to_s8 = None
        elif self.head_type == "dw_cls":
            w_full = max(128, p3_in_ch)
            if config.head_cls_widths is not None:
                fcw = tuple(int(v) for v in config.head_cls_widths)
                cls_widths = fcw[1:] if (self.pose_p45_only and len(fcw) == 3) else fcw
            else:
                cls_widths = (w_full,) * self.num_scales
            stems = []
            for idx, (c, w) in enumerate(zip(head_in, cls_widths)):
                orig_idx = idx + (1 if self.pose_p45_only else 0)
                if (config.dense_p45_cls or config.dense_p45) and orig_idx >= 1:
                    stems.append(
                        nn.Sequential(
                            ConvBNAct(c, w, kernel_size=3, act_type=act, fused=fused),
                            ConvBNAct(w, w, kernel_size=3, act_type=act, fused=fused),
                        )
                    )
                else:
                    stems.append(
                        nn.Sequential(
                            DWConvBlock(c, w, kernel_size=3, act_type=act, fused=fused),
                            DWConvBlock(
                                w,
                                w,
                                kernel_size=(
                                    config.head_p3_dw_k if orig_idx == 0 else 3
                                ),
                                act_type=act,
                                fused=fused,
                            ),
                        )
                    )
            self.cls_stems = stems
            self.ctx_s16_to_s8 = (
                nn.Conv2d(cls_widths[1], cls_widths[0], kernel_size=1, bias=True)
                if not self.pose_p45_only
                else None
            )
        else:
            if config.head_cls_widths is not None:
                fcw = tuple(int(v) for v in config.head_cls_widths)
                cls_widths = fcw[1:] if (self.pose_p45_only and len(fcw) == 3) else fcw
            elif self.head_type == "dense":
                w_full = max(128, p3_in_ch)
                cls_widths = (w_full,) * self.num_scales
            else:
                fcw = (
                    max(64, p3_in_ch // 2),
                    max(128, p3_in_ch),
                    max(160, int(round(p3_in_ch * 1.25 / 16) * 16)),
                )
                cls_widths = fcw[1:] if self.pose_p45_only else fcw
            self.cls_stems = [
                nn.Sequential(
                    ConvBNAct(c, w, kernel_size=3, act_type=act, fused=fused),
                    ConvBNAct(w, w, kernel_size=3, act_type=act, fused=fused),
                )
                for c, w in zip(head_in, cls_widths)
            ]
            self.ctx_s16_to_s8 = (
                nn.Conv2d(cls_widths[1], cls_widths[0], kernel_size=1, bias=True)
                if not self.pose_p45_only
                else None
            )
        self.cls_preds = [
            nn.Conv2d(w, self.num_classes, kernel_size=1, bias=True) for w in cls_widths
        ]

        # Segmentation branch
        self.proto = None
        self.mask_stems = None
        self.mask_preds = None
        self.mask_towers = None
        self.mask_ctx_s16_to_s8 = None
        self.box_to_mask = None
        self.mask_iou_preds = None
        if self.num_masks > 0:
            if config.proto_fusion == "v3_edge":
                p_ch = (
                    int(config.proto_ch)
                    if config.proto_ch > 0
                    else min(192, max(64, int(round(in_channels[0] * 0.67 / 16) * 16)))
                )
                self.proto = FusedEdgeProtoTrunk(
                    in_channels=in_channels,
                    p2_channels=p2_channels,
                    proto_ch=p_ch,
                    num_masks=self.num_masks,
                    proto_block=config.proto_block,
                    act_type=act,
                    fused=fused,
                )
            else:
                p_ch = int(config.proto_ch) if config.proto_ch > 0 else 256
                self.proto = MultiScaleProtoNet(
                    in_channels=in_channels,
                    p2_channels=p2_channels,
                    proto_ch=p_ch,
                    num_masks=self.num_masks,
                    fused=fused,
                )
            mc_ch = (
                int(config.mask_ch) if config.mask_ch > 0 else max(64, self.num_masks)
            )
            if config.mask_tower_type == "stride_aware":
                self.mask_stems = [
                    (
                        nn.Sequential(
                            DWConvBlock(
                                c, mc_ch, kernel_size=3, act_type=act, fused=fused
                            ),
                            DWConvBlock(
                                mc_ch, mc_ch, kernel_size=3, act_type=act, fused=fused
                            ),
                        )
                        if idx == 0
                        else nn.Sequential(
                            ConvBNAct(
                                c, mc_ch, kernel_size=3, act_type=act, fused=fused
                            ),
                            ConvBNAct(
                                mc_ch, mc_ch, kernel_size=3, act_type=act, fused=fused
                            ),
                        )
                    )
                    for idx, c in enumerate(in_channels)
                ]
                self.mask_preds = [
                    nn.Conv2d(mc_ch, self.num_masks, kernel_size=1, bias=True)
                    for _ in in_channels
                ]
                self.mask_ctx_s16_to_s8 = nn.Conv2d(
                    mc_ch, mc_ch, kernel_size=1, bias=True
                )
                if config.box_to_mask:
                    self.box_to_mask = [
                        nn.Conv2d(bw, mc_ch, kernel_size=1, bias=True)
                        for bw in box_widths
                    ]
                if config.mask_iou:
                    self.mask_iou_preds = [
                        nn.Conv2d(mc_ch, 1, kernel_size=1, bias=True)
                        for _ in in_channels
                    ]
            else:
                self.mask_towers = [
                    nn.Sequential(
                        ConvBNAct(c, mc_ch, kernel_size=3, act_type=act, fused=fused),
                        ConvBNAct(
                            mc_ch, mc_ch, kernel_size=3, act_type=act, fused=fused
                        ),
                        nn.Conv2d(mc_ch, self.num_masks, kernel_size=1, bias=True),
                    )
                    for c in in_channels
                ]
                if config.mask_iou:
                    self.mask_iou_preds = [
                        nn.Conv2d(c, 1, kernel_size=1, bias=True) for c in in_channels
                    ]

        # Pose branch
        self.kpt_stems = None
        self.kpt_preds = None
        self.kpt_vis_preds = None
        self.kpt_pose_projs = None
        self.dcc = None
        self.kpt_ctx_s16_to_s8 = None
        self.kpt_ctx_s32_to_s16 = None
        self.box_to_kpt = None
        self.kpt_oks_preds = None
        if self.num_keypoints > 0:
            kc_ch = (
                int(config.kpt_ch)
                if config.kpt_ch > 0
                else max(64, min(96, int(round((p3_in_ch // 2) / 16) * 16)))
            )
            n_blk = (
                max(3, config.kpt_blocks)
                if config.kpt_tower_type == "stride_aware_v2"
                else max(1, config.kpt_blocks)
            )
            k_stems = []
            for idx, c in enumerate(head_in):
                orig_idx = idx + (1 if self.pose_p45_only else 0)
                if config.kpt_tower_type == "stride_aware_v2" and orig_idx == 0:
                    k_stems.append(
                        nn.Sequential(
                            *[
                                DWConvBlock(
                                    c if j == 0 else kc_ch,
                                    kc_ch,
                                    kernel_size=5,
                                    act_type=act,
                                    fused=fused,
                                )
                                for j in range(n_blk)
                            ]
                        )
                    )
                elif (
                    config.kpt_tower_type == "stride_aware" and orig_idx == 0
                ) or config.kpt_tower_type == "dw":
                    k_stems.append(
                        nn.Sequential(
                            *[
                                DWConvBlock(
                                    c if j == 0 else kc_ch,
                                    kc_ch,
                                    kernel_size=3,
                                    act_type=act,
                                    fused=fused,
                                )
                                for j in range(n_blk)
                            ]
                        )
                    )
                else:
                    k_stems.append(
                        nn.Sequential(
                            *[
                                ConvBNAct(
                                    c if j == 0 else kc_ch,
                                    kc_ch,
                                    kernel_size=3,
                                    act_type=act,
                                    fused=fused,
                                )
                                for j in range(n_blk)
                            ]
                        )
                    )
            self.kpt_stems = k_stems

            if self.pose_dcc_enabled:
                dcc_in = (
                    int(config.pose_dcc_in_ch) if config.pose_dcc_in_ch > 0 else kc_ch
                )
                self.kpt_vis_preds = [
                    nn.Conv2d(kc_ch, self.num_keypoints, kernel_size=1, bias=True)
                    for _ in head_in
                ]
                self.kpt_pose_projs = [
                    nn.Conv2d(kc_ch, dcc_in, kernel_size=1, bias=True) for _ in head_in
                ]
                self.dcc = DynamicCoordinateClassifier(
                    in_channels=dcc_in,
                    num_keypoints=self.num_keypoints,
                    feat_channels=int(config.pose_dcc_feat_ch),
                    spe_channels=128,
                    num_bins=tuple(config.pose_dcc_bins),
                    fused=fused,
                )
            else:
                self.kpt_preds = [
                    nn.Conv2d(kc_ch, self.num_keypoints * 3, kernel_size=1, bias=True)
                    for _ in head_in
                ]

            if not self.pose_p45_only:
                self.kpt_ctx_s16_to_s8 = nn.Conv2d(
                    kc_ch, kc_ch, kernel_size=1, bias=True
                )
            if self.pose_p45_only or (
                config.kpt_tower_type == "stride_aware_v2" and len(head_in) >= 3
            ):
                self.kpt_ctx_s32_to_s16 = nn.Conv2d(
                    kc_ch, kc_ch, kernel_size=1, bias=True
                )
            if config.box_to_kpt:
                self.box_to_kpt = [
                    nn.Conv2d(bw, kc_ch, kernel_size=1, bias=True) for bw in box_widths
                ]
            if config.pose_oks_iou:
                self.kpt_oks_preds = [
                    nn.Conv2d(kc_ch, 1, kernel_size=1, bias=True) for _ in head_in
                ]

        # OBB branch
        self.angle_stems = None
        self.angle_strip_ctx = None
        self.angle_preds = None
        self.angle_ctx_s32_to_s16 = None
        self.angle_ctx_s16_to_s8 = None
        self.box_to_angle = None
        self.obb_iou_preds = None
        if self.is_obb:
            ac_ch = int(config.obb_angle_ch) if config.obb_angle_ch > 0 else 64
            tt = config.obb_angle_tower_type
            a_stems = []
            for idx, c in enumerate(head_in):
                if tt == "stride_aware_strip" and idx == 0:
                    a_stems.append(
                        nn.Sequential(
                            DWConvBlock(
                                c, ac_ch, kernel_size=5, act_type=act, fused=fused
                            ),
                            DWConvBlock(
                                ac_ch, ac_ch, kernel_size=5, act_type=act, fused=fused
                            ),
                        )
                    )
                elif (tt == "stride_aware" and idx == 0) or tt == "dw":
                    a_stems.append(
                        nn.Sequential(
                            DWConvBlock(
                                c, ac_ch, kernel_size=3, act_type=act, fused=fused
                            ),
                            DWConvBlock(
                                ac_ch, ac_ch, kernel_size=3, act_type=act, fused=fused
                            ),
                        )
                    )
                else:
                    a_stems.append(
                        nn.Sequential(
                            ConvBNAct(
                                c, ac_ch, kernel_size=3, act_type=act, fused=fused
                            ),
                            ConvBNAct(
                                ac_ch, ac_ch, kernel_size=3, act_type=act, fused=fused
                            ),
                        )
                    )
            self.angle_stems = a_stems
            if tt == "stride_aware_strip":
                self.angle_strip_ctx = [
                    StripContext2D(ac_ch, k=11, act_type=act, fused=fused)
                    for _ in head_in
                ]
            self.angle_preds = [
                nn.Conv2d(ac_ch, 2, kernel_size=1, bias=True) for _ in head_in
            ]
            if len(head_in) >= 3:
                self.angle_ctx_s32_to_s16 = nn.Conv2d(
                    ac_ch, ac_ch, kernel_size=1, bias=True
                )
            self.angle_ctx_s16_to_s8 = nn.Conv2d(ac_ch, ac_ch, kernel_size=1, bias=True)
            if config.box_to_angle:
                self.box_to_angle = [
                    nn.Conv2d(bw, ac_ch, kernel_size=1, bias=True) for bw in box_widths
                ]
            if config.obb_iou:
                self.obb_iou_preds = [
                    nn.Conv2d(ac_ch, 1, kernel_size=1, bias=True) for _ in head_in
                ]

    def _flatten_nhwc(self, outs: Sequence[mx.array]) -> mx.array:
        parts = []
        for o in outs:
            b, h, w, c = o.shape
            parts.append(o.reshape(b, h * w, c))
        return mx.concatenate(parts, axis=1)

    def __call__(self, feats: Sequence[mx.array], p2: Optional[mx.array] = None):
        head_feats = feats[1:] if self.pose_p45_only else feats
        need_box_feats = (
            self.box_to_mask is not None
            or self.box_to_kpt is not None
            or self.box_to_angle is not None
        )

        box_feats: Optional[List[mx.array]] = None
        if self.p2_to_box is not None and p2 is not None:
            b0 = self.box_towers[0].layers[0](head_feats[0])
            p2_b = resize_nearest(self.p2_to_box(p2), b0.shape[1], b0.shape[2])
            bf0 = self.box_towers[0].layers[1](b0 + p2_b)
            if need_box_feats:
                box_feats = [bf0] + [
                    t.layers[1](t.layers[0](f))
                    for t, f in zip(self.box_towers[1:], head_feats[1:])
                ]
                box_outs = [
                    t.layers[2](bf) for t, bf in zip(self.box_towers, box_feats)
                ]
            else:
                box_outs = [self.box_towers[0].layers[2](bf0)] + [
                    t(f) for t, f in zip(self.box_towers[1:], head_feats[1:])
                ]
        elif need_box_feats:
            box_feats = [
                t.layers[1](t.layers[0](f)) for t, f in zip(self.box_towers, head_feats)
            ]
            box_outs = [t.layers[2](bf) for t, bf in zip(self.box_towers, box_feats)]
        else:
            box_outs = [t(f) for t, f in zip(self.box_towers, head_feats)]

        cls_feats = [stem(f) for stem, f in zip(self.cls_stems, head_feats)]
        if self.ctx_s16_to_s8 is not None:
            ctx = resize_nearest(
                self.ctx_s16_to_s8(cls_feats[1]),
                cls_feats[0].shape[1],
                cls_feats[0].shape[2],
            )
            cls_feats[0] = cls_feats[0] + ctx
        cls_outs = [pred(cf) for pred, cf in zip(self.cls_preds, cls_feats)]

        sizes = [(o.shape[1], o.shape[2]) for o in box_outs]
        anchors, strides_t = cell_centers(sizes, self.strides)
        anchors = anchors[None]
        strides_t = strides_t[None]

        box_flat = self._flatten_nhwc(box_outs).astype(mx.float32)
        cls_flat = self._flatten_nhwc(cls_outs).astype(mx.float32)
        ltrb = box_flat if self.signed_ltrb else nn.relu(box_flat)
        scores = mx.sigmoid(cls_flat)

        if (
            self.is_obb
            and self.angle_stems is not None
            and self.angle_preds is not None
        ):
            ang_feats = [stem(f) for stem, f in zip(self.angle_stems, head_feats)]
            if self.angle_strip_ctx is not None:
                ang_feats = [sc(af) for sc, af in zip(self.angle_strip_ctx, ang_feats)]
            if self.box_to_angle is not None and box_feats is not None:
                ang_feats = [
                    af + tap(bf)
                    for af, tap, bf in zip(ang_feats, self.box_to_angle, box_feats)
                ]
            if self.angle_ctx_s32_to_s16 is not None and len(ang_feats) >= 3:
                actx32 = resize_nearest(
                    self.angle_ctx_s32_to_s16(ang_feats[2]),
                    ang_feats[1].shape[1],
                    ang_feats[1].shape[2],
                )
                ang_feats[1] = ang_feats[1] + actx32
            if self.angle_ctx_s16_to_s8 is not None and len(ang_feats) >= 2:
                actx = resize_nearest(
                    self.angle_ctx_s16_to_s8(ang_feats[1]),
                    ang_feats[0].shape[1],
                    ang_feats[0].shape[2],
                )
                ang_feats[0] = ang_feats[0] + actx
            ang_outs = [pred(af) for pred, af in zip(self.angle_preds, ang_feats)]
            ang_flat = self._flatten_nhwc(ang_outs).astype(mx.float32)
            obbs = decode_obb_ltrb_angle(ltrb, ang_flat, anchors, strides_t)
            if self.obb_iou_preds is not None:
                oi_outs = [pred(af) for pred, af in zip(self.obb_iou_preds, ang_feats)]
                oi_flat = mx.sigmoid(self._flatten_nhwc(oi_outs).astype(mx.float32))
                return obbs, scores, oi_flat
            return obbs, scores

        boxes_xyxy = boxes_from_distances(ltrb, anchors, strides_t)

        if self.num_masks > 0 and self.proto is not None:
            miou_outs = None
            if self.mask_stems is not None and self.mask_preds is not None:
                mc_feats = [stem(f) for stem, f in zip(self.mask_stems, feats)]
                if self.box_to_mask is not None and box_feats is not None:
                    mc_feats = [
                        mf + tap(bf)
                        for mf, tap, bf in zip(mc_feats, self.box_to_mask, box_feats)
                    ]
                if self.mask_ctx_s16_to_s8 is not None:
                    mctx = resize_nearest(
                        self.mask_ctx_s16_to_s8(mc_feats[1]),
                        mc_feats[0].shape[1],
                        mc_feats[0].shape[2],
                    )
                    mc_feats[0] = mc_feats[0] + mctx
                mc_outs = [pred(mf) for pred, mf in zip(self.mask_preds, mc_feats)]
                if self.mask_iou_preds is not None:
                    miou_outs = [
                        pred(mf) for pred, mf in zip(self.mask_iou_preds, mc_feats)
                    ]
            else:
                mc_outs = [mt(f) for mt, f in zip(self.mask_towers, feats)]
                if self.mask_iou_preds is not None:
                    miou_outs = [pred(f) for pred, f in zip(self.mask_iou_preds, feats)]
            protos = self.proto(feats, p2=p2).astype(mx.float32)  # (B, Hm, Wm, M)
            mc_flat = self._flatten_nhwc(mc_outs).astype(mx.float32)
            if miou_outs is not None:
                miou_flat = mx.sigmoid(self._flatten_nhwc(miou_outs).astype(mx.float32))
                return boxes_xyxy, scores, mc_flat, protos, miou_flat
            return boxes_xyxy, scores, mc_flat, protos

        if self.num_keypoints > 0 and self.kpt_stems is not None:
            kpt_feats = [stem(f) for stem, f in zip(self.kpt_stems, head_feats)]
            if self.box_to_kpt is not None and box_feats is not None:
                kpt_feats = [
                    kf + tap(bf)
                    for kf, tap, bf in zip(kpt_feats, self.box_to_kpt, box_feats)
                ]
            if self.kpt_ctx_s32_to_s16 is not None:
                src_i, dst_i = (1, 0) if self.pose_p45_only else (2, 1)
                kctx32 = resize_nearest(
                    self.kpt_ctx_s32_to_s16(kpt_feats[src_i]),
                    kpt_feats[dst_i].shape[1],
                    kpt_feats[dst_i].shape[2],
                )
                kpt_feats[dst_i] = kpt_feats[dst_i] + kctx32
            if self.kpt_ctx_s16_to_s8 is not None and not self.pose_p45_only:
                kctx = resize_nearest(
                    self.kpt_ctx_s16_to_s8(kpt_feats[1]),
                    kpt_feats[0].shape[1],
                    kpt_feats[0].shape[2],
                )
                kpt_feats[0] = kpt_feats[0] + kctx

            oks_flat = None
            if self.kpt_oks_preds is not None:
                oks_outs = [pred(kf) for pred, kf in zip(self.kpt_oks_preds, kpt_feats)]
                oks_flat = mx.sigmoid(self._flatten_nhwc(oks_outs).astype(mx.float32))

            if self.pose_dcc_enabled:
                vis_outs = [pred(kf) for pred, kf in zip(self.kpt_vis_preds, kpt_feats)]
                pvec_outs = [
                    proj(kf) for proj, kf in zip(self.kpt_pose_projs, kpt_feats)
                ]
                pvec_flat = self._flatten_nhwc(pvec_outs).astype(mx.float32)
                vis_flat = mx.sigmoid(self._flatten_nhwc(vis_outs).astype(mx.float32))
                if oks_flat is not None:
                    return boxes_xyxy, scores, pvec_flat, vis_flat, oks_flat
                return boxes_xyxy, scores, pvec_flat, vis_flat

            kpt_outs = [pred(kf) for pred, kf in zip(self.kpt_preds, kpt_feats)]
            kpt_flat = self._flatten_nhwc(kpt_outs).astype(mx.float32)
            b = box_outs[0].shape[0]
            kpt_view = kpt_flat.reshape(b, -1, self.num_keypoints, 3)
            kpt_xy = (kpt_view[..., :2] * 2.0 + anchors[:, :, None, :]) * strides_t[
                :, :, None, :
            ]
            kpt_vis = mx.sigmoid(kpt_view[..., 2:3])
            keypoints = mx.concatenate([kpt_xy, kpt_vis], axis=-1)
            if oks_flat is not None:
                return boxes_xyxy, scores, keypoints, oks_flat
            return boxes_xyxy, scores, keypoints

        return boxes_xyxy, scores


# ---------------------------------------------------------------------------
# Top-level Models
# ---------------------------------------------------------------------------
