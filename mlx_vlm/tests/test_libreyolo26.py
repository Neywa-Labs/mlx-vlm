"""Pure MLX unit tests for LibreYOLO26 (no PyTorch or timm required)."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
from PIL import Image

from mlx_vlm.models.libreyolo26 import (
    ConvBNAct,
    DynamicCoordinateClassifier,
    LibreYOLO26Config,
    PartialAttention,
    StripContext2D,
    build_model,
    decode_obb_ltrb_uv,
    fuse_conv_bn_mlx,
    fuse_model,
    non_max_suppression,
    prepare_cls_image,
    prepare_image,
)


def _eval_out(out):
    if isinstance(out, tuple):
        mx.eval(*out)
        return out
    mx.eval(out)
    return (out,)


@pytest.mark.parametrize("size", ["n", "s", "m", "l", "xl"])
@pytest.mark.parametrize("task", ["det", "seg", "pose", "obb", "cls"])
def test_preset_build_and_forward_shapes(size: str, task: str):
    cfg = LibreYOLO26Config.from_preset(size=size, task=task, fused=True)
    model = build_model(cfg)
    model.eval()
    imgsz = 64 if task == "cls" else 128
    x = mx.zeros((1, imgsz, imgsz, 3), dtype=mx.float32)
    outs = _eval_out(model(x))

    if task == "cls":
        assert outs[0].shape == (1, cfg.num_classes)
        return

    strides = (16, 32) if cfg.pose_p45_only else (8, 16, 32)
    n_anc = sum((imgsz // s) ** 2 for s in strides)
    if task == "det":
        assert len(outs) == 2
        assert outs[0].shape == (1, n_anc, 4)
        assert outs[1].shape == (1, n_anc, cfg.num_classes)
    elif task == "seg":
        assert len(outs) == 5
        assert outs[0].shape == (1, n_anc, 4)
        assert outs[1].shape == (1, n_anc, cfg.num_classes)
        assert outs[2].shape == (1, n_anc, cfg.num_masks)
        assert outs[3].shape == (1, imgsz // 4, imgsz // 4, cfg.num_masks)
        assert outs[4].shape == (1, n_anc, 1)
    elif task == "pose":
        assert len(outs) == 5
        assert outs[0].shape == (1, n_anc, 4)
        assert outs[1].shape == (1, n_anc, cfg.num_classes)
        assert outs[2].shape == (1, n_anc, cfg.pose_dcc_in_ch)
        assert outs[3].shape == (1, n_anc, cfg.num_keypoints)
        assert outs[4].shape == (1, n_anc, 1)
    elif task == "obb":
        assert len(outs) == 3
        assert outs[0].shape == (1, n_anc, 5)
        assert outs[1].shape == (1, n_anc, cfg.num_classes)
        assert outs[2].shape == (1, n_anc, 1)


def test_conv_bn_fusion_equivalence():
    mx.random.seed(0)
    block = ConvBNAct(
        16,
        24,
        kernel_size=3,
        stride=1,
        act=True,
        act_type="silu",
        bn_eps=1e-3,
        fused=False,
    )
    block.bn.running_mean = mx.random.normal((24,)) * 0.2
    block.bn.running_var = mx.abs(mx.random.normal((24,))) + 0.5
    block.bn.weight = mx.random.normal((24,)) * 0.3 + 1.0
    block.bn.bias = mx.random.normal((24,)) * 0.1
    block.eval()

    x = mx.random.normal((1, 16, 16, 16))
    y_unfused = block(x)
    mx.eval(y_unfused)

    block.conv = fuse_conv_bn_mlx(block.conv, block.bn)
    block.bn = None
    block.fused = True
    y_fused = block(x)
    mx.eval(y_fused)

    diff = float(mx.max(mx.abs(y_unfused - y_fused)).item())
    assert diff < 1e-5, f"Conv+BN fusion diff too high: {diff}"


def test_fuse_model_in_place_det_and_pose():
    mx.random.seed(1)
    for task in ("det", "pose"):
        cfg = LibreYOLO26Config.from_preset(size="n", task=task, fused=False)
        model = build_model(cfg)
        model.eval()
        x = mx.random.normal((1, 128, 128, 3))
        out_before = [np.asarray(t) for t in _eval_out(model(x))]
        fuse_model(model)
        assert model.config.fused is True
        out_after = [np.asarray(t) for t in _eval_out(model(x))]
        for a, b in zip(out_before, out_after):
            assert np.max(np.abs(a - b)) < 1e-4


def test_partial_attention_shape_and_divisibility():
    pa = PartialAttention(64, fused=True)
    x = mx.random.normal((2, 8, 8, 64))
    y = pa(x)
    mx.eval(y)
    assert y.shape == (2, 8, 8, 64)
    with pytest.raises(ValueError):
        PartialAttention(60)


def test_strip_context_2d():
    sc = StripContext2D(32, k=11, fused=True)
    x = mx.random.normal((1, 16, 16, 32))
    y = sc(x)
    mx.eval(y)
    assert y.shape == (1, 16, 16, 32)


def test_dcc_forward_decode():
    dcc = DynamicCoordinateClassifier(
        in_channels=64,
        num_keypoints=17,
        feat_channels=32,
        num_bins=(64, 64),
        fused=True,
    )
    pv = mx.random.normal((3, 64))
    boxes = mx.array(
        [[10.0, 20.0, 110.0, 220.0], [50.0, 50.0, 150.0, 180.0], [0.0, 0.0, 80.0, 80.0]]
    )
    grids = mx.array([[64.0, 128.0], [96.0, 112.0], [40.0, 40.0]])
    pts = dcc.forward_decode(pv, boxes, grids)
    mx.eval(pts)
    assert pts.shape == (3, 17, 2)
    assert bool(mx.all(mx.isfinite(pts)).item())


def test_decode_obb_ltrb_uv_axis_aligned():
    ltrb = mx.array([[[2.0, 1.0, 2.0, 1.0]]])
    uv = mx.array([[[1.0, 0.0]]])
    anchors = mx.array([[[5.5, 4.5]]])
    strides = mx.array([[[8.0]]])
    obb = decode_obb_ltrb_uv(ltrb, uv, anchors, strides)
    mx.eval(obb)
    arr = np.asarray(obb)[0, 0]
    assert np.allclose(arr, [44.0, 36.0, 32.0, 16.0, 0.0], atol=1e-4)


def test_nms_suppresses_duplicates_keeps_classes():
    boxes = mx.array(
        [[[0, 0, 10, 10], [1, 1, 10, 10], [0, 0, 10, 10]]], dtype=mx.float32
    )
    scores = mx.array([[[0.9, 0.0], [0.8, 0.0], [0.0, 0.85]]], dtype=mx.float32)
    kb, ks, kl, ka = non_max_suppression(
        boxes, scores, conf_thresh=0.25, iou_thresh=0.5
    )[0]
    assert kb.shape == (2, 4)
    assert set(kl.tolist()) == {0, 1}
    assert ka.tolist() == [0, 2]


def test_prepare_images():
    img = Image.new("RGB", (320, 160), (10, 20, 30))
    arr, orig, gain, left, top = prepare_image(img, size=640)
    assert arr.shape == (1, 640, 640, 3)
    assert orig.size == (320, 160)
    assert gain == 2.0 and left == 0.0 and top == 160.0

    carr, corig = prepare_cls_image(img, size=224, crop_pct=0.875)
    assert carr.shape == (1, 224, 224, 3)
    assert corig.size == (320, 160)
