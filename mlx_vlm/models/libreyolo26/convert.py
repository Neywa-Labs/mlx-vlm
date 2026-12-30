"""Convert an official LibreYOLO26 PyTorch checkpoint (.pt) to MLX safetensors.

Supports all sizes (n / s / m / l / xl / 2xl) and all 5 tasks
(det / seg / pose / obb / cls).

By default performs exact FP64 analytical Conv2d+BatchNorm2d fusion, fuses
DynamicCoordinateClassifier's BatchNorm1d into pose_to_kpts_fc, strips
training-only auxiliary heads (sem_aux, kpt_hm_aux, kpt_proxy_preds, sigma_fc),
and transposes 4-D conv weights from PyTorch (O, I, H, W) to MLX (O, H, W, I).

Requires torch ONLY at conversion time; inference is 100% pure MLX.

Usage:
    python -m mlx_vlm.models.libreyolo26.convert \
        --ckpt LibreYOLO26m.pt --output ./libreyolo26m-mlx
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np

from .config import LibreYOLO26Config, resolve_task


def _fuse_conv_bn_fp64(
    conv_w: np.ndarray,
    conv_b: np.ndarray | None,
    bn_w: np.ndarray,
    bn_b: np.ndarray,
    bn_mean: np.ndarray,
    bn_var: np.ndarray,
    eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    w = conv_w.astype(np.float64)
    gamma = bn_w.astype(np.float64)
    beta = bn_b.astype(np.float64)
    mean = bn_mean.astype(np.float64)
    var = bn_var.astype(np.float64)
    scale = gamma / np.sqrt(var + eps)
    w_fused = w * scale.reshape(-1, 1, 1, 1)
    b0 = (
        conv_b.astype(np.float64)
        if conv_b is not None
        else np.zeros((w.shape[0],), dtype=np.float64)
    )
    b_fused = (b0 - mean) * scale + beta
    return w_fused.astype(np.float32), b_fused.astype(np.float32)


def _fuse_linear_bn_fp64(
    lin_w: np.ndarray,
    lin_b: np.ndarray | None,
    bn_w: np.ndarray,
    bn_b: np.ndarray,
    bn_mean: np.ndarray,
    bn_var: np.ndarray,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    w = lin_w.astype(np.float64)
    b0 = (
        lin_b.astype(np.float64)
        if lin_b is not None
        else np.zeros((w.shape[0],), dtype=np.float64)
    )
    scale = bn_w.astype(np.float64) / np.sqrt(bn_var.astype(np.float64) + eps)
    w_fused = w * scale.reshape(-1, 1)
    b_fused = (b0 - bn_mean.astype(np.float64)) * scale + bn_b.astype(np.float64)
    return w_fused.astype(np.float32), b_fused.astype(np.float32)


def convert(
    ckpt_path: str, output_dir: str, fuse: bool = True, verify: bool = True
) -> Path:
    import mlx.core as mx
    import torch

    from .libreyolo26 import build_model, load_weights

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Expected dict checkpoint at {ckpt_path}")

    raw_state = ckpt.get("ema_model") or ckpt.get("model") or ckpt
    # Drop training-only heads and num_batches_tracked; normalize backbone.net.* -> backbone.*
    drop_substr = (
        "num_batches_tracked",
        ".sem_aux.",
        ".kpt_hm_aux.",
        ".kpt_proxy_preds.",
        ".sigma_fc.",
        ".x_base",
        ".y_base",
        ".inv_dim_t",
    )
    state: Dict[str, np.ndarray] = {}
    for k, v in raw_state.items():
        if not isinstance(v, torch.Tensor):
            continue
        if any(s in k for s in drop_substr):
            continue
        nk = (
            k.replace("backbone.net.", "backbone.", 1)
            if k.startswith("backbone.net.")
            else k
        )
        state[nk] = v.detach().float().cpu().numpy()

    arch = dict(ckpt.get("arch", {}))
    task = resolve_task(ckpt.get("task", arch.get("task", "det")))
    has_lab = any(".lab.scale" in k for k in state)
    cfg_dict = {
        **arch,
        "model_type": "libreyolo26",
        "task": task,
        "size": str(ckpt.get("size", arch.get("size", "m"))),
        "num_classes": int(
            ckpt.get("nc", arch.get("num_classes", 1000 if task == "cls" else 80))
        ),
        "imgsz": int(
            ckpt.get(
                "imgsz", 224 if task == "cls" else (1024 if task == "obb" else 640)
            )
        ),
        "nms_iou": (
            None
            if task == "cls"
            else float(ckpt.get("nms_iou", arch.get("eval_iou_thresh", 0.7)))
        ),
        "names": {int(k): str(v) for k, v in ckpt.get("names", {}).items()},
        "strip_lab": not has_lab,
        "fused": bool(fuse),
    }
    if task == "cls":
        cfg_dict["normalize_input"] = True
        cfg_dict["eval_crop_pct"] = float(arch.get("eval_crop_pct", 0.875))
    else:
        cfg_dict["normalize_input"] = bool(arch.get("normalize_input", False))

    mlx_raw: Dict[str, np.ndarray] = {}
    consumed = set()

    if fuse:
        # 1. Fuse Conv2d + BatchNorm2d pairs everywhere (backbone eps=1e-5 except FastStem eps=1e-3, neck/head eps=1e-3)
        for k in sorted(state.keys()):
            if k in consumed:
                continue
            if k.endswith(".conv.weight"):
                prefix = k[: -len(".conv.weight")]
                bn_prefix = f"{prefix}.bn"
                if f"{bn_prefix}.running_mean" in state:
                    is_hg_bb = prefix.startswith("backbone.") and not prefix.startswith(
                        "backbone.stem.c"
                    )
                    eps = 1e-5 if is_hg_bb else 1e-3
                    w_f, b_f = _fuse_conv_bn_fp64(
                        state[k],
                        state.get(f"{prefix}.conv.bias"),
                        state[f"{bn_prefix}.weight"],
                        state[f"{bn_prefix}.bias"],
                        state[f"{bn_prefix}.running_mean"],
                        state[f"{bn_prefix}.running_var"],
                        eps=eps,
                    )
                    mlx_raw[k] = w_f
                    mlx_raw[f"{prefix}.conv.bias"] = b_f
                    for suf in (
                        ".conv.weight",
                        ".conv.bias",
                        ".bn.weight",
                        ".bn.bias",
                        ".bn.running_mean",
                        ".bn.running_var",
                    ):
                        consumed.add(prefix + suf)
                    continue
            # 2. Fuse DCC pose_to_kpts_fc + pose_to_kpts_bn
            if (
                k == "head.dcc.pose_to_kpts_fc.weight"
                and "head.dcc.pose_to_kpts_bn.running_mean" in state
            ):
                w_f, b_f = _fuse_linear_bn_fp64(
                    state[k],
                    state.get("head.dcc.pose_to_kpts_fc.bias"),
                    state["head.dcc.pose_to_kpts_bn.weight"],
                    state["head.dcc.pose_to_kpts_bn.bias"],
                    state["head.dcc.pose_to_kpts_bn.running_mean"],
                    state["head.dcc.pose_to_kpts_bn.running_var"],
                    eps=1e-5,
                )
                mlx_raw[k] = w_f
                mlx_raw["head.dcc.pose_to_kpts_fc.bias"] = b_f
                for suf in (
                    "head.dcc.pose_to_kpts_fc.weight",
                    "head.dcc.pose_to_kpts_fc.bias",
                    "head.dcc.pose_to_kpts_bn.weight",
                    "head.dcc.pose_to_kpts_bn.bias",
                    "head.dcc.pose_to_kpts_bn.running_mean",
                    "head.dcc.pose_to_kpts_bn.running_var",
                ):
                    consumed.add(suf)
                continue
        for k, v in state.items():
            if k not in consumed:
                mlx_raw[k] = v
    else:
        mlx_raw = dict(state)

    mlx_weights: Dict[str, mx.array] = {}
    n_conv = 0
    for k, arr in mlx_raw.items():
        if arr.ndim == 4:
            arr = np.ascontiguousarray(np.transpose(arr, (0, 2, 3, 1)))
            n_conv += 1
        mlx_weights[k] = mx.array(arr)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    weights_path = out / "model.safetensors"
    mx.save_safetensors(str(weights_path), mlx_weights)

    config = LibreYOLO26Config.from_dict(cfg_dict)
    config_path = out / "config.json"
    config_path.write_text(json.dumps(config.to_dict(), indent=2) + "\n")

    print(
        f"Converted {Path(ckpt_path).name} -> {weights_path} "
        f"({len(mlx_weights)} tensors, {n_conv} conv transposed, fused={fuse}, "
        f"{weights_path.stat().st_size / 1e6:.2f} MB)"
    )

    if verify:
        model = build_model(config)
        load_weights(model, mx.load(str(weights_path)), strict=True)
        sz = config.imgsz
        x = mx.zeros((1, sz, sz, 3), dtype=mx.float32)
        out_t = model(x)
        if isinstance(out_t, tuple):
            mx.eval(*out_t)
            shapes = [tuple(t.shape) for t in out_t]
        else:
            mx.eval(out_t)
            shapes = [tuple(out_t.shape)]
        print(f"Forward OK ({config.task}, {config.size}): shapes={shapes}")

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ckpt", required=True, help="Path to LibreYOLO26*.pt checkpoint"
    )
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument(
        "--no-fuse", action="store_true", help="Keep Conv and BatchNorm unfused"
    )
    parser.add_argument(
        "--no-verify", action="store_true", help="Skip dummy forward verification"
    )
    args = parser.parse_args()
    convert(args.ckpt, args.output, fuse=not args.no_fuse, verify=not args.no_verify)


if __name__ == "__main__":
    main()
