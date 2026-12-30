"""Unified pure MLX inference, postprocessing, and visualization for LibreYOLO26."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Union

import mlx.core as mx
import numpy as np
from huggingface_hub import snapshot_download
from PIL import Image, ImageDraw

from .config import LibreYOLO26Config
from .heads import cell_centers
from .libreyolo26 import (
    LibreYOLO26,
    LibreYOLO26Classifier,
    build_model,
    load_weights,
    non_max_suppression,
)

ImageInput = Union[str, Path, Image.Image, np.ndarray]

COCO17_SKELETON: Tuple[Tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)

PALETTE: Tuple[Tuple[int, int, int], ...] = (
    (255, 56, 56),
    (255, 157, 151),
    (255, 112, 31),
    (255, 178, 29),
    (207, 210, 49),
    (72, 249, 10),
    (146, 204, 23),
    (61, 219, 134),
    (26, 147, 52),
    (0, 212, 187),
    (44, 153, 168),
    (0, 194, 255),
    (52, 69, 147),
    (100, 115, 255),
    (0, 24, 236),
    (132, 56, 255),
    (82, 0, 133),
    (203, 56, 255),
    (255, 149, 200),
    (255, 55, 199),
)


@dataclass
class DetectionResult:
    boxes: mx.array  # (K, 4) xyxy in original image coords
    scores: mx.array  # (K,)
    labels: mx.array  # (K,) int32
    names: dict
    image: Image.Image


@dataclass
class SegmentationResult:
    boxes: mx.array  # (K, 4) xyxy in original image coords
    scores: mx.array  # (K,)
    labels: mx.array  # (K,) int32
    masks: np.ndarray  # (K, H, W) uint8 binary masks in original image coords
    names: dict
    image: Image.Image


@dataclass
class PoseResult:
    boxes: mx.array  # (K, 4) xyxy in original image coords
    scores: mx.array  # (K,)
    labels: mx.array  # (K,) int32
    keypoints: mx.array  # (K, 17, 3) (x, y, vis) in original image coords
    names: dict
    image: Image.Image


@dataclass
class OBBResult:
    obbs: np.ndarray  # (K, 5) (cx, cy, w, h, theta_rad) in original image coords
    corners: np.ndarray  # (K, 4, 2) polygon corners in original image coords
    scores: np.ndarray  # (K,)
    labels: np.ndarray  # (K,) int32
    names: dict
    image: Image.Image


@dataclass
class ClassificationResult:
    top_indices: List[int]
    top_scores: List[float]
    top_names: List[str]
    logits: mx.array
    probs: mx.array
    image: Image.Image


AnyResult = Union[
    DetectionResult,
    SegmentationResult,
    PoseResult,
    OBBResult,
    ClassificationResult,
]


def load_model(
    model_path: Union[str, Path],
) -> Union[LibreYOLO26, LibreYOLO26Classifier]:
    """Load a converted LibreYOLO26 model directory (or HF repo ID) in pure MLX."""
    path = Path(model_path)
    if not path.exists():
        path = Path(snapshot_download(str(model_path)))
    if path.is_file():
        path = path.parent
    config = LibreYOLO26Config.from_dict(json.loads((path / "config.json").read_text()))
    model = build_model(config)
    load_weights(model, mx.load(str(path / "model.safetensors")), strict=True)
    return model


def load_detector(model_path: Union[str, Path]):
    """Alias matching mlx_vlm.models.yolo11.load_detector."""
    return load_model(model_path)


def _as_pil(image: ImageInput) -> Image.Image:
    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")
    if isinstance(image, np.ndarray):
        return Image.fromarray(image).convert("RGB")
    return image.convert("RGB")


def prepare_image(
    image: ImageInput,
    size: int = 640,
    stride: int = 32,
    center: bool = True,
) -> Tuple[mx.array, Image.Image, float, float, float]:
    """Letterbox image to square (or stride-aligned) NHWC float32 [0, 1] MLX array."""
    pil = _as_pil(image)
    w, h = pil.size
    gain = min(float(size) / w, float(size) / h)
    nw = max(1, round(w * gain))
    nh = max(1, round(h * gain))
    resized = (
        pil.resize((nw, nh), Image.Resampling.BILINEAR) if (nw, nh) != (w, h) else pil
    )
    pw = math.ceil(size / stride) * stride
    ph = math.ceil(size / stride) * stride
    left = (pw - nw) // 2 if center else 0
    top = (ph - nh) // 2 if center else 0
    canvas = Image.new("RGB", (pw, ph), (114, 114, 114))
    canvas.paste(resized, (left, top))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    return mx.array(arr)[None], pil, gain, float(left), float(top)


def prepare_cls_image(
    image: ImageInput,
    size: int = 224,
    crop_pct: float = 0.875,
) -> Tuple[mx.array, Image.Image]:
    """Resize shortest edge to int(size / crop_pct) with bicubic, center-crop, [0, 1] NHWC."""
    pil = _as_pil(image)
    w, h = pil.size
    scale_size = int(math.floor(size / crop_pct))
    if w < h:
        nw = scale_size
        nh = int(round(h * (scale_size / w)))
    else:
        nh = scale_size
        nw = int(round(w * (scale_size / h)))
    pil_r = pil.resize((nw, nh), Image.Resampling.BICUBIC)
    left = (nw - size) // 2
    top = (nh - size) // 2
    crop = pil_r.crop((left, top, left + size, top + size))
    arr = np.asarray(crop, dtype=np.float32) / 255.0
    return mx.array(arr)[None], pil


def _scale_boxes_to_orig(
    boxes: mx.array,
    gain: float,
    left: float,
    top: float,
    orig_w: int,
    orig_h: int,
) -> mx.array:
    if boxes.shape[0] == 0:
        return mx.zeros((0, 4), dtype=mx.float32)
    x1 = mx.clip((boxes[:, 0] - left) / gain, 0.0, float(orig_w))
    y1 = mx.clip((boxes[:, 1] - top) / gain, 0.0, float(orig_h))
    x2 = mx.clip((boxes[:, 2] - left) / gain, 0.0, float(orig_w))
    y2 = mx.clip((boxes[:, 3] - top) / gain, 0.0, float(orig_h))
    return mx.stack([x1, y1, x2, y2], axis=-1)


def _xywhr_to_corners(obb: np.ndarray) -> np.ndarray:
    obb = np.asarray(obb, dtype=np.float32).reshape(-1, 5)
    if obb.shape[0] == 0:
        return np.zeros((0, 4, 2), dtype=np.float32)
    cx, cy, w, h, th = obb[:, 0], obb[:, 1], obb[:, 2], obb[:, 3], obb[:, 4]
    c, s = np.cos(th), np.sin(th)
    dx_w, dy_w = 0.5 * w * c, 0.5 * w * s
    dx_h, dy_h = -0.5 * h * s, 0.5 * h * c
    p0 = np.stack((cx - dx_w - dx_h, cy - dy_w - dy_h), axis=-1)
    p1 = np.stack((cx + dx_w - dx_h, cy + dy_w - dy_h), axis=-1)
    p2 = np.stack((cx + dx_w + dx_h, cy + dy_w + dy_h), axis=-1)
    p3 = np.stack((cx - dx_w + dx_h, cy - dy_w + dy_h), axis=-1)
    return np.stack((p0, p1, p2, p3), axis=1)


def _rotated_nms_exact_np(
    obbs: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45
) -> np.ndarray:
    """Exact rotated polygon NMS using cv2.rotatedRectangleIntersection (avoids buggy cv2.dnn.NMSBoxesRotated)."""
    import cv2

    n = len(scores)
    if n == 0:
        return np.zeros((0,), dtype=np.int64)
    o = np.asarray(obbs, dtype=np.float32).reshape(n, 5)
    sc = np.asarray(scores, dtype=np.float32).reshape(n)
    order = np.argsort(-sc, kind="mergesort")
    if n == 1:
        return order.astype(np.int64)
    c, s = np.abs(np.cos(o[:, 4])), np.abs(np.sin(o[:, 4]))
    hw = 0.5 * (o[:, 2] * c + o[:, 3] * s)
    hh = 0.5 * (o[:, 2] * s + o[:, 3] * c)
    x1, y1, x2, y2 = o[:, 0] - hw, o[:, 1] - hh, o[:, 0] + hw, o[:, 1] + hh
    deg = np.degrees(o[:, 4])
    areas = np.maximum(o[:, 2] * o[:, 3], 1e-6)
    rects = [
        (
            (float(o[i, 0]), float(o[i, 1])),
            (float(max(o[i, 2], 1e-3)), float(max(o[i, 3], 1e-3))),
            float(deg[i]),
        )
        for i in range(n)
    ]
    suppressed = np.zeros(n, dtype=bool)
    kept: List[int] = []
    for pos in range(n):
        i = int(order[pos])
        if suppressed[i]:
            continue
        kept.append(i)
        rem = order[pos + 1 :]
        rem = rem[~suppressed[rem]]
        if rem.size == 0:
            break
        ov = (
            (x1[i] < x2[rem])
            & (x2[i] > x1[rem])
            & (y1[i] < y2[rem])
            & (y2[i] > y1[rem])
        )
        cand = rem[ov]
        ri, ai = rects[i], float(areas[i])
        for j in cand.tolist():
            rtype, pts = cv2.rotatedRectangleIntersection(ri, rects[j])
            if rtype == cv2.INTERSECT_NONE or pts is None or len(pts) < 3:
                continue
            inter = float(cv2.contourArea(cv2.convexHull(pts, returnPoints=True)))
            if inter <= 0.0:
                continue
            union = ai + float(areas[j]) - inter
            if union > 0.0 and (inter / union) > iou_thresh:
                suppressed[j] = True
    return np.asarray(kept, dtype=np.int64)


def decode_instance_masks(
    mask_coeffs: mx.array,  # (K, M)
    proto: mx.array,  # (Hm, Wm, M)
    orig_boxes: mx.array,  # (K, 4) xyxy in original image coords
    orig_w: int,
    orig_h: int,
    imgsz: int,
    gain: float,
    left: float,
    top: float,
) -> np.ndarray:
    """Decode K instance masks from (K, M) coeffs and (Hm, Wm, M) protos to (K, H, W) uint8."""
    k = int(mask_coeffs.shape[0])
    if k == 0 or orig_h <= 0 or orig_w <= 0:
        return np.zeros((0, max(1, orig_h), max(1, orig_w)), dtype=np.uint8)
    hm, wm, m = proto.shape
    # Combine prototypes: (Hm*Wm, M) @ (M, K) -> (1, Hm, Wm, K)
    logits = mx.matmul(proto.reshape(hm * wm, m), mask_coeffs.T).reshape(1, hm, wm, k)
    # Bilinear sample at original pixel centers mapped into letterbox coordinates
    ox = mx.arange(orig_w, dtype=mx.float32) + 0.5
    oy = mx.arange(orig_h, dtype=mx.float32) + 0.5
    lx = (ox * gain + left) * (wm / float(imgsz)) - 0.5
    ly = (oy * gain + top) * (hm / float(imgsz)) - 0.5

    y_valid = (ly >= -0.5) & (ly <= hm - 0.5)
    x_valid = (lx >= -0.5) & (lx <= wm - 0.5)
    ly_c = mx.clip(ly, 0.0, float(hm - 1))
    lx_c = mx.clip(lx, 0.0, float(wm - 1))
    y0 = mx.floor(ly_c).astype(mx.int32)
    y1 = mx.minimum(y0 + 1, hm - 1)
    wy = (ly_c - y0.astype(mx.float32)).reshape(1, orig_h, 1, 1)
    x0 = mx.floor(lx_c).astype(mx.int32)
    x1 = mx.minimum(x0 + 1, wm - 1)
    wx = (lx_c - x0.astype(mx.float32)).reshape(1, 1, orig_w, 1)

    m_y = mx.take(logits, y0, axis=1) * (1.0 - wy) + mx.take(logits, y1, axis=1) * wy
    m_up = mx.take(m_y, x0, axis=2) * (1.0 - wx) + mx.take(m_y, x1, axis=2) * wx
    m_up = m_up.squeeze(0)  # (H, W, K)
    m_up = mx.transpose(m_up, (2, 0, 1))  # (K, H, W)
    in_pad = y_valid.reshape(1, orig_h, 1) & x_valid.reshape(1, 1, orig_w)

    ob = orig_boxes
    in_box = (
        (ox.reshape(1, 1, orig_w) >= ob[:, 0].reshape(k, 1, 1))
        & (ox.reshape(1, 1, orig_w) <= ob[:, 2].reshape(k, 1, 1))
        & (oy.reshape(1, orig_h, 1) >= ob[:, 1].reshape(k, 1, 1))
        & (oy.reshape(1, orig_h, 1) <= ob[:, 3].reshape(k, 1, 1))
    )
    bin_masks = ((m_up > 0.0) & in_pad & in_box).astype(mx.uint8)
    mx.eval(bin_masks)
    return np.asarray(bin_masks)


def predict(
    model: Union[LibreYOLO26, LibreYOLO26Classifier],
    image: ImageInput,
    size: Optional[int] = None,
    conf_threshold: float = 0.25,
    iou_threshold: Optional[float] = None,
    max_detections: int = 300,
    top_k: int = 5,
) -> AnyResult:
    """Run task-appropriate pure MLX inference on a single image."""
    cfg = model.config
    imgsz = int(size if size is not None else cfg.imgsz)
    iou_th = float(
        iou_threshold
        if iou_threshold is not None
        else (cfg.nms_iou if cfg.nms_iou is not None else 0.7)
    )

    if cfg.task == "cls":
        inp, orig = prepare_cls_image(image, size=imgsz, crop_pct=cfg.eval_crop_pct)
        logits = model(inp)[0]
        probs = mx.softmax(logits, axis=-1)
        mx.eval(logits, probs)
        p_np = np.asarray(probs)
        k = min(int(top_k), p_np.shape[0])
        idxs = np.argsort(-p_np)[:k].tolist()
        return ClassificationResult(
            top_indices=idxs,
            top_scores=[float(p_np[i]) for i in idxs],
            top_names=[cfg.names.get(i, str(i)) for i in idxs],
            logits=logits,
            probs=probs,
            image=orig,
        )

    inp, orig, gain, left, top = prepare_image(image, size=imgsz)
    orig_w, orig_h = orig.size
    out = model(inp)
    mx.eval(*out)

    if cfg.task == "det":
        boxes, scores = out
        kb, ks, kl, _ = non_max_suppression(
            boxes, scores, conf_threshold, iou_th, max_detections
        )[0]
        kb = _scale_boxes_to_orig(kb, gain, left, top, orig_w, orig_h)
        mx.eval(kb, ks, kl)
        return DetectionResult(
            boxes=kb, scores=ks, labels=kl, names=cfg.names, image=orig
        )

    if cfg.task == "seg":
        if len(out) == 5:
            boxes, scores, mc, protos, miou = out
            miou_a = float(cfg.mask_iou_alpha)
            if miou_a > 0.0:
                scores_fused = mx.power(
                    mx.clip(scores, 1e-7, 1.0), 1.0 - miou_a
                ) * mx.power(mx.clip(miou, 1e-7, 1.0), miou_a)
            else:
                scores_fused = scores
        else:
            boxes, scores, mc, protos = out
            scores_fused = scores
        kb, ks, kl, ka = non_max_suppression(
            boxes, scores_fused, conf_threshold, iou_th, max_detections
        )[0]
        if kb.shape[0] == 0:
            return SegmentationResult(
                boxes=kb,
                scores=ks,
                labels=kl,
                masks=np.zeros((0, orig_h, orig_w), dtype=np.uint8),
                names=cfg.names,
                image=orig,
            )
        kb_orig = _scale_boxes_to_orig(kb, gain, left, top, orig_w, orig_h)
        mc_k = mx.take(mc[0], ka, axis=0)
        masks = decode_instance_masks(
            mc_k, protos[0], kb_orig, orig_w, orig_h, imgsz, gain, left, top
        )
        mx.eval(kb_orig, ks, kl)
        return SegmentationResult(
            boxes=kb_orig,
            scores=ks,
            labels=kl,
            masks=masks,
            names=cfg.names,
            image=orig,
        )

    if cfg.task == "pose":
        if model.pose_dcc:
            if len(out) == 5:
                boxes, scores, pvecs, vis, oks = out
                oa = float(cfg.pose_oks_alpha)
                scores_fused = (
                    mx.power(mx.clip(scores, 1e-7, 1.0), 1.0 - oa)
                    * mx.power(mx.clip(oks, 1e-7, 1.0), oa)
                    if oa > 0.0
                    else scores
                )
            else:
                boxes, scores, pvecs, vis = out
                scores_fused = scores
            kb, ks, kl, ka = non_max_suppression(
                boxes, scores_fused, conf_threshold, iou_th, max_detections
            )[0]
            if kb.shape[0] == 0:
                return PoseResult(
                    boxes=kb,
                    scores=ks,
                    labels=kl,
                    keypoints=mx.zeros((0, model.num_keypoints, 3), dtype=mx.float32),
                    names=cfg.names,
                    image=orig,
                )
            # Recompute grid centers matching head strides
            h_in, w_in = inp.shape[1], inp.shape[2]
            strides = model.head.strides
            centers, strides_t = cell_centers(
                [(h_in // s, w_in // s) for s in strides], strides
            )
            grids_all = centers * strides_t
            pv_k = mx.take(pvecs[0], ka, axis=0)
            vis_k = mx.take(vis[0], ka, axis=0)
            gr_k = mx.take(grids_all, ka, axis=0)
            xy_k = model.head.dcc.forward_decode(pv_k, kb, gr_k)
            kpts_in = mx.concatenate([xy_k, vis_k[..., None]], axis=-1)
        else:
            if len(out) == 4:
                boxes, scores, kpts, oks = out
                oa = float(cfg.pose_oks_alpha)
                scores_fused = (
                    mx.power(mx.clip(scores, 1e-7, 1.0), 1.0 - oa)
                    * mx.power(mx.clip(oks, 1e-7, 1.0), oa)
                    if oa > 0.0
                    else scores
                )
            else:
                boxes, scores, kpts = out
                scores_fused = scores
            kb, ks, kl, ka = non_max_suppression(
                boxes, scores_fused, conf_threshold, iou_th, max_detections
            )[0]
            if kb.shape[0] == 0:
                return PoseResult(
                    boxes=kb,
                    scores=ks,
                    labels=kl,
                    keypoints=mx.zeros((0, model.num_keypoints, 3), dtype=mx.float32),
                    names=cfg.names,
                    image=orig,
                )
            kpts_in = mx.take(kpts[0], ka, axis=0)
        kb_orig = _scale_boxes_to_orig(kb, gain, left, top, orig_w, orig_h)
        kx = mx.clip((kpts_in[..., 0] - left) / gain, 0.0, float(orig_w))
        ky = mx.clip((kpts_in[..., 1] - top) / gain, 0.0, float(orig_h))
        kv = kpts_in[..., 2]
        kpts_orig = mx.stack([kx, ky, kv], axis=-1)
        mx.eval(kb_orig, ks, kl, kpts_orig)
        return PoseResult(
            boxes=kb_orig,
            scores=ks,
            labels=kl,
            keypoints=kpts_orig,
            names=cfg.names,
            image=orig,
        )

    if cfg.task == "obb":
        if len(out) == 3:
            obbs, scores, oi = out
            oa = float(cfg.obb_iou_alpha)
            if oa > 0.0:
                scores_fused = mx.power(
                    mx.clip(scores, 1e-7, 1.0), 1.0 - oa
                ) * mx.power(mx.clip(oi, 1e-7, 1.0), oa)
            else:
                scores_fused = scores
        else:
            obbs, scores = out
            scores_fused = scores
        o_np = np.asarray(obbs[0])
        s_cls = np.asarray(scores[0])
        s_np = np.asarray(scores_fused[0])
        gate_thr = min(float(conf_threshold), 0.01)
        cand_a, cand_c = np.nonzero((s_cls > gate_thr) & (s_np > conf_threshold))
        if cand_a.size == 0:
            return OBBResult(
                obbs=np.zeros((0, 5), dtype=np.float32),
                corners=np.zeros((0, 4, 2), dtype=np.float32),
                scores=np.zeros((0,), dtype=np.float32),
                labels=np.zeros((0,), dtype=np.int32),
                names=cfg.names,
                image=orig,
            )
        co = o_np[cand_a]
        cs = s_np[cand_a, cand_c]
        cc = cand_c.astype(np.int32)
        keep_parts = []
        for cls_id in np.unique(cc):
            mask = np.nonzero(cc == cls_id)[0]
            k_loc = _rotated_nms_exact_np(co[mask], cs[mask], iou_thresh=iou_th)
            keep_parts.append(mask[k_loc])
        keep = np.concatenate(keep_parts, axis=0)
        order = np.argsort(-cs[keep], kind="mergesort")[:max_detections]
        keep = keep[order]
        ko = co[keep].copy()
        ko[:, 0] = (ko[:, 0] - left) / gain
        ko[:, 1] = (ko[:, 1] - top) / gain
        ko[:, 2] /= gain
        ko[:, 3] /= gain
        return OBBResult(
            obbs=ko,
            corners=_xywhr_to_corners(ko),
            scores=cs[keep],
            labels=cc[keep],
            names=cfg.names,
            image=orig,
        )

    raise ValueError(f"Unsupported task: {cfg.task!r}")


# ---------------------------------------------------------------------------
# Visualization & VLM Chaining Helpers
# ---------------------------------------------------------------------------


def draw_detections(result: DetectionResult) -> Image.Image:
    img = result.image.copy()
    draw = ImageDraw.Draw(img)
    for box, score, cls_id in zip(
        result.boxes.tolist(), result.scores.tolist(), result.labels.tolist()
    ):
        x1, y1, x2, y2 = box
        color = PALETTE[int(cls_id) % len(PALETTE)]
        label = result.names.get(int(cls_id), str(int(cls_id)))
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
        draw.text((x1 + 3, max(0, y1 - 12)), f"{label} {score:.2f}", fill=color)
    return img


def draw_segmentations(result: SegmentationResult, alpha: float = 0.45) -> Image.Image:
    base = np.asarray(result.image.convert("RGB"), dtype=np.float32)
    for mask, cls_id in zip(result.masks, result.labels.tolist()):
        color = np.asarray(PALETTE[int(cls_id) % len(PALETTE)], dtype=np.float32)
        m = mask.astype(bool)
        base[m] = base[m] * (1.0 - alpha) + color * alpha
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    for box, score, cls_id in zip(
        result.boxes.tolist(), result.scores.tolist(), result.labels.tolist()
    ):
        x1, y1, x2, y2 = box
        color = PALETTE[int(cls_id) % len(PALETTE)]
        label = result.names.get(int(cls_id), str(int(cls_id)))
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
        draw.text((x1 + 3, max(0, y1 - 12)), f"{label} {score:.2f}", fill=color)
    return img


def draw_poses(result: PoseResult, kpt_thresh: float = 0.35) -> Image.Image:
    img = result.image.copy()
    draw = ImageDraw.Draw(img)
    for box, score, kpts in zip(
        result.boxes.tolist(), result.scores.tolist(), result.keypoints.tolist()
    ):
        x1, y1, x2, y2 = box
        draw.rectangle((x1, y1, x2, y2), outline=(0, 212, 187), width=2)
        draw.text((x1 + 3, max(0, y1 - 12)), f"person {score:.2f}", fill=(0, 212, 187))
        for i, j in COCO17_SKELETON:
            if (
                i < len(kpts)
                and j < len(kpts)
                and kpts[i][2] > kpt_thresh
                and kpts[j][2] > kpt_thresh
            ):
                draw.line(
                    (kpts[i][0], kpts[i][1], kpts[j][0], kpts[j][1]),
                    fill=(255, 178, 29),
                    width=2,
                )
        for idx, (kx, ky, kv) in enumerate(kpts):
            if kv > kpt_thresh:
                c = PALETTE[idx % len(PALETTE)]
                draw.ellipse((kx - 3, ky - 3, kx + 3, ky + 3), fill=c)
    return img


def draw_obbs(result: OBBResult) -> Image.Image:
    img = result.image.copy()
    draw = ImageDraw.Draw(img)
    for pts, score, cls_id in zip(
        result.corners, result.scores.tolist(), result.labels.tolist()
    ):
        color = PALETTE[int(cls_id) % len(PALETTE)]
        poly = [(float(p[0]), float(p[1])) for p in pts]
        draw.polygon(poly, outline=color, width=2)
        label = result.names.get(int(cls_id), str(int(cls_id)))
        draw.text(
            (poly[0][0] + 2, max(0, poly[0][1] - 12)),
            f"{label} {score:.2f}",
            fill=color,
        )
    return img


def draw_classification(result: ClassificationResult) -> Image.Image:
    img = result.image.copy()
    draw = ImageDraw.Draw(img)
    y = 8
    for rank, (name, score) in enumerate(zip(result.top_names, result.top_scores), 1):
        draw.text((8, y), f"#{rank} {name}: {score * 100:.1f}%", fill=(255, 178, 29))
        y += 16
    return img


def draw_results(result: AnyResult) -> Image.Image:
    if isinstance(result, DetectionResult):
        return draw_detections(result)
    if isinstance(result, SegmentationResult):
        return draw_segmentations(result)
    if isinstance(result, PoseResult):
        return draw_poses(result)
    if isinstance(result, OBBResult):
        return draw_obbs(result)
    return draw_classification(result)


def crop_detections(
    result: Union[DetectionResult, SegmentationResult, PoseResult],
    max_crops: int = 8,
    min_score: float = 0.25,
    pad: int = 4,
) -> List[Tuple[Image.Image, str, float, Tuple[int, int, int, int]]]:
    """Crop detected regions in memory for direct chaining into mlx_vlm.generate()."""
    w, h = result.image.size
    crops = []
    for box, score, cls_id in zip(
        result.boxes.tolist(), result.scores.tolist(), result.labels.tolist()
    ):
        if score < min_score:
            continue
        x1 = max(0, int(math.floor(box[0])) - pad)
        y1 = max(0, int(math.floor(box[1])) - pad)
        x2 = min(w, int(math.ceil(box[2])) + pad)
        y2 = min(h, int(math.ceil(box[3])) + pad)
        if x2 <= x1 or y2 <= y1:
            continue
        label = result.names.get(int(cls_id), str(int(cls_id)))
        crops.append(
            (result.image.crop((x1, y1, x2, y2)), label, float(score), (x1, y1, x2, y2))
        )
        if len(crops) >= max_crops:
            break
    return crops
