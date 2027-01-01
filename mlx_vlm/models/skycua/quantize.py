"""Precision-preserving MLX quantization for SkyCUA-27B (4-bit / 8-bit).

Hard precision contract from Accio-Lab/SkyCUA-27B policy/config.json:
- backbone: bf16 or quantized (4-bit / 8-bit) linear weights ONLY on language_model
- gdn_A_log_norm: STRICTLY fp32 (both linear_attn.A_log AND linear_attn.norm.weight)
- heads_slots_lora: STRICTLY fp32 (latent_slots, action_slots, UnifiedHeads, LoRA A/B)
- vision_tower: kept BF16 by default for lossless GUI grounding & subpatch offsets
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict

import mlx.core as mx
import mlx.nn as nn

from .model import promote_gdn_fp32


def make_skycua_quant_predicate(*, quantize_vision: bool = False):
    """Return an nn.quantize class_predicate preserving GDN norms and optionally ViT."""

    def predicate(path: str, module: nn.Module) -> bool:
        if not isinstance(module, (nn.Linear, nn.Embedding)):
            return False
        if not quantize_vision and path.startswith("vision_tower"):
            return False
        # Never quantize GDN norm / A_log or any policy/LoRA/slot module.
        if any(
            token in path
            for token in (
                "A_log",
                "linear_attn.norm",
                "lora_A",
                "lora_B",
                "heads.",
                "latent_slots",
                "action_slots",
            )
        ):
            return False
        return True

    return predicate


def quantize_backbone_in_place(
    backbone: nn.Module,
    *,
    bits: int = 4,
    group_size: int = 64,
    quantize_vision: bool = False,
) -> None:
    """Quantize frozen qwen3_5 backbone linears in place while preserving FP32 GDN state."""
    if bits not in (4, 8):
        raise ValueError(f"Supported quant bits: (4, 8), got {bits}")
    nn.quantize(
        backbone,
        group_size=group_size,
        bits=bits,
        class_predicate=make_skycua_quant_predicate(quantize_vision=quantize_vision),
    )
    promote_gdn_fp32(backbone.language_model)


def verify_precision_contract(model) -> Dict[str, object]:
    """Audit live dtypes of GDN A_log/norm, LoRA A/B, slots, and heads."""
    lm = model.backbone.language_model
    bad_gdn: list[str] = []
    gdn_count = 0
    for i, layer in enumerate(lm.layers):
        gdn = getattr(layer, "linear_attn", None)
        if gdn is None:
            continue
        gdn_count += 1
        if gdn.A_log.dtype != mx.float32:
            bad_gdn.append(f"layers.{i}.linear_attn.A_log:{gdn.A_log.dtype}")
        if gdn.norm.weight.dtype != mx.float32:
            bad_gdn.append(f"layers.{i}.linear_attn.norm.weight:{gdn.norm.weight.dtype}")

    bad_lora = [
        f"adapter[{i}]:({m.lora_A.dtype},{m.lora_B.dtype})"
        for i, m in enumerate(model.adapters)
        if m.lora_A.dtype != mx.float32 or m.lora_B.dtype != mx.float32
    ]

    def _collect_floats(tree, prefix=""):
        bad = []
        if isinstance(tree, dict):
            for k, v in tree.items():
                bad.extend(_collect_floats(v, f"{prefix}.{k}" if prefix else str(k)))
        elif isinstance(tree, list):
            for idx, v in enumerate(tree):
                bad.extend(_collect_floats(v, f"{prefix}.{idx}"))
        elif isinstance(tree, mx.array) and tree.dtype != mx.float32:
            bad.append(f"{prefix}:{tree.dtype}")
        return bad

    bad_heads = _collect_floats(model.heads.parameters(), "heads")
    bad_slots = []
    if model.latent_slots.dtype != mx.float32:
        bad_slots.append(f"latent_slots:{model.latent_slots.dtype}")
    if model.action_slots.dtype != mx.float32:
        bad_slots.append(f"action_slots:{model.action_slots.dtype}")

    ok = not (bad_gdn or bad_lora or bad_heads or bad_slots)
    return {
        "ok": ok,
        "gdn_layers": gdn_count,
        "lora_adapters": len(model.adapters),
        "bad_gdn": bad_gdn,
        "bad_lora": bad_lora,
        "bad_heads": bad_heads,
        "bad_slots": bad_slots,
    }


def save_quantized_bundle(
    src_bundle: str | Path,
    dst_bundle: str | Path,
    *,
    bits: int = 4,
    group_size: int = 64,
    quantize_vision: bool = False,
    copy_policy: bool = True,
) -> Path:
    """Quantize SkyCUA-27B backbone to MLX 4-bit/8-bit while copying FP32 policy intact."""
    from mlx_vlm.utils import load_model, save_weights

    src = Path(src_bundle)
    dst = Path(dst_bundle)
    dst_bb = dst / "backbone"
    dst_pol = dst / "policy"
    dst_bb.mkdir(parents=True, exist_ok=True)
    dst_pol.mkdir(parents=True, exist_ok=True)

    backbone = load_model(src / "backbone", lazy=True)
    quantize_backbone_in_place(
        backbone, bits=bits, group_size=group_size, quantize_vision=quantize_vision
    )
    # Evaluate incrementally per layer so 8-bit/4-bit quantization never triggers Metal GPU timeout.
    for layer in backbone.language_model.layers:
        mx.eval(layer.parameters())
    mx.eval(
        backbone.language_model.model.embed_tokens.parameters(),
        backbone.language_model.lm_head.parameters(),
    )
    save_weights(str(dst_bb), backbone, donate_weights=True)

    # Copy tokenizer/processor/config files and annotate quantization config.
    for f in (src / "backbone").iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and not f.name.endswith(".aria2") and f.name != "model.safetensors.index.json":
            if f.name == "config.json":
                cfg = json.loads(f.read_text())
                cfg["quantization"] = {
                    "group_size": group_size,
                    "bits": bits,
                    "quantize_vision": quantize_vision,
                }
                (dst_bb / "config.json").write_text(json.dumps(cfg, indent=2))
            else:
                shutil.copy2(f, dst_bb / f.name)

    # Copy FP32 policy overlay untouched when requested.
    if copy_policy:
        for name in ("config.json", "model.safetensors"):
            p = src / "policy" / name
            if p.is_file():
                shutil.copy2(p, dst_pol / name)
    elif (src / "policy" / "config.json").is_file():
        shutil.copy2(src / "policy" / "config.json", dst_pol / "config.json")

    (dst / "config.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "model_type": "skycua",
                "quantization": {
                    "bits": bits,
                    "group_size": group_size,
                    "quantize_vision": quantize_vision,
                    "gdn_A_log_norm": "fp32",
                    "heads_slots_lora": "fp32",
                },
            },
            indent=2,
        )
    )
    return dst
