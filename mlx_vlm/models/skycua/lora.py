"""Non-destructive, toggleable FP32 LoRA overlay for MLX Linear / QuantizedLinear."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, Iterator, List, Tuple

import mlx.core as mx
import mlx.nn as nn


class ToggleableLoRALinear(nn.Module):
    """Wraps a frozen nn.Linear or nn.QuantizedLinear with FP32 LoRA (A, B).

    - When ``enabled`` is True (fast path): computes ``base(x) + scale * ((x_fp32 @ A.T) @ B.T)``
      in FP32 and casts the sum back to ``base(x).dtype``, matching PEFT
      ``autocast_adapter_dtype=True`` and SkyCUA's ``qwen35_projection._adapter``.
    - When ``enabled`` is False (slow path): calls ``base_layer(x)`` directly with
      zero adapter overhead and zero weight mutation.
    """

    def __init__(
        self,
        base_layer: nn.Module,
        r: int = 64,
        alpha: int = 128,
        lora_a: mx.array | None = None,
        lora_b: mx.array | None = None,
    ):
        super().__init__()
        self.base_layer = base_layer
        self.r = int(r)
        self.alpha = int(alpha)
        self.scaling = float(alpha) / float(r)
        self.enabled = True
        self._compute_dtype = mx.float32
        self._lora_a_bf16_t: mx.array | None = None
        self._lora_b_bf16_t: mx.array | None = None

        # Determine input/output dimensions cleanly for Linear or QuantizedLinear.
        if isinstance(base_layer, nn.QuantizedLinear):
            in_features = int(base_layer.weight.shape[1] * (32 // base_layer.bits))
            out_features = int(base_layer.weight.shape[0])
        else:
            out_features, in_features = map(int, base_layer.weight.shape)

        self.in_features = in_features
        self.out_features = out_features

        if lora_a is not None:
            if tuple(lora_a.shape) != (self.r, self.in_features):
                raise ValueError(
                    f"lora_A shape mismatch: expected {(self.r, self.in_features)}, got {lora_a.shape}"
                )
            self.lora_A = lora_a.astype(mx.float32)
        else:
            self.lora_A = mx.zeros((self.r, self.in_features), dtype=mx.float32)

        if lora_b is not None:
            if tuple(lora_b.shape) != (self.out_features, self.r):
                raise ValueError(
                    f"lora_B shape mismatch: expected {(self.out_features, self.r)}, got {lora_b.shape}"
                )
            self.lora_B = lora_b.astype(mx.float32)
        else:
            self.lora_B = mx.zeros((self.out_features, self.r), dtype=mx.float32)

    def set_compute_dtype(self, dtype: mx.Dtype) -> None:
        """Select FP32 (exact default) or BF16 cached LoRA compute for quantized bases."""
        if dtype not in (mx.float32, mx.bfloat16):
            raise ValueError(f"Unsupported LoRA compute dtype: {dtype}")
        self._compute_dtype = dtype
        if dtype == mx.bfloat16:
            self._lora_a_bf16_t = self.lora_A.astype(mx.bfloat16).T
            self._lora_b_bf16_t = self.lora_B.astype(mx.bfloat16).T
            mx.eval(self._lora_a_bf16_t, self._lora_b_bf16_t)
        else:
            self._lora_a_bf16_t = None
            self._lora_b_bf16_t = None

    def __call__(self, x: mx.array) -> mx.array:
        base_out = self.base_layer(x)
        if not self.enabled:
            return base_out
        if self._compute_dtype == mx.bfloat16 and self._lora_a_bf16_t is not None:
            xb = x if x.dtype == mx.bfloat16 else x.astype(mx.bfloat16)
            delta = (xb @ self._lora_a_bf16_t) @ self._lora_b_bf16_t
            if base_out.dtype == mx.bfloat16:
                return base_out + delta * self.scaling
            return (base_out.astype(mx.bfloat16) + delta * self.scaling).astype(base_out.dtype)
        # Exact FP32 LoRA accumulation matching SkyCUA qwen35_projection._adapter.
        x32 = x.astype(mx.float32)
        delta = (x32 @ self.lora_A.T) @ self.lora_B.T
        out32 = base_out.astype(mx.float32) + delta * self.scaling
        return out32.astype(base_out.dtype)


def hf_lora_target_to_mlx_path(target_name: str) -> Tuple[int, str, str]:
    """Parse 'model.language_model.layers.{i}.{sub}.{proj}' -> (i, sub, proj)."""
    prefix = "model.language_model.layers."
    if not target_name.startswith(prefix):
        raise ValueError(f"Unexpected LoRA target name: {target_name}")
    rest = target_name[len(prefix) :]
    parts = rest.split(".")
    if len(parts) != 3:
        raise ValueError(f"Unexpected LoRA target structure: {target_name}")
    return int(parts[0]), parts[1], parts[2]


def attach_lora_adapters(
    language_model: nn.Module,
    targets: Tuple[str, ...],
    r: int = 64,
    alpha: int = 128,
    weights: Dict[str, mx.array] | None = None,
) -> List[ToggleableLoRALinear]:
    """Wrap exact target modules in ``language_model.layers`` with ToggleableLoRALinear.

    Supports both ``nn.Linear`` (BF16) and ``nn.QuantizedLinear`` (4-bit / 8-bit)
    base layers without modifying base weights.
    """
    layers = language_model.layers
    wrapped: List[ToggleableLoRALinear] = []
    for target in targets:
        layer_idx, sub_name, proj_name = hf_lora_target_to_mlx_path(target)
        layer = layers[layer_idx]
        parent = getattr(layer, sub_name)
        base_mod = getattr(parent, proj_name)
        if isinstance(base_mod, ToggleableLoRALinear):
            base_mod = base_mod.base_layer

        lora_a = None
        lora_b = None
        if weights is not None:
            key_a = f"backbone.base_model.model.{target}.lora_A.default.weight"
            key_b = f"backbone.base_model.model.{target}.lora_B.default.weight"
            if key_a not in weights or key_b not in weights:
                raise KeyError(f"Missing LoRA weights for {target}: {key_a} / {key_b}")
            lora_a = weights[key_a]
            lora_b = weights[key_b]

        lora_mod = ToggleableLoRALinear(
            base_mod, r=r, alpha=alpha, lora_a=lora_a, lora_b=lora_b
        )
        setattr(parent, proj_name, lora_mod)
        wrapped.append(lora_mod)
    return wrapped


def set_lora_enabled(adapters: List[ToggleableLoRALinear], enabled: bool) -> None:
    for mod in adapters:
        mod.enabled = bool(enabled)


def set_lora_compute_dtype(adapters: List[ToggleableLoRALinear], dtype: mx.Dtype) -> None:
    """Switch all attached LoRA adapters to cached BF16 compute or exact FP32."""
    for mod in adapters:
        mod.set_compute_dtype(dtype)


def merge_lora_into_language_model(
    language_model: nn.Module,
    targets: Tuple[str, ...],
) -> int:
    """Fold FP32 LoRA deltas into BF16 dense base Linear weights (eval-only fast serve).

    Matches Accio-org/SkyCUA ``merge_lora_for_fast_serve()``. Eliminates all 298
    extra LoRA matmuls and residual additions during fast-path prefill.
    Raises TypeError if a target base layer is quantized (4-bit/8-bit).
    """
    layers = language_model.layers
    merged = 0
    for target in targets:
        layer_idx, sub_name, proj_name = hf_lora_target_to_mlx_path(target)
        parent = getattr(layers[layer_idx], sub_name)
        mod = getattr(parent, proj_name)
        if not isinstance(mod, ToggleableLoRALinear):
            continue
        base = mod.base_layer
        if isinstance(base, nn.QuantizedLinear):
            raise TypeError(
                f"Cannot merge FP32 LoRA into QuantizedLinear {target}; use unmerged toggleable LoRA."
            )
        w32 = base.weight.astype(mx.float32)
        delta = (mod.lora_B @ mod.lora_A) * mod.scaling
        base.weight = (w32 + delta).astype(base.weight.dtype)
        mx.eval(base.weight)
        setattr(parent, proj_name, base)
        merged += 1
    return merged


@contextmanager
def lora_disabled(adapters: List[ToggleableLoRALinear]) -> Iterator[None]:
    """Temporarily disable all fast-path LoRA adapters for slow-path CoT."""
    prev = [m.enabled for m in adapters]
    try:
        for m in adapters:
            m.enabled = False
        yield
    finally:
        for m, state in zip(adapters, prev):
            m.enabled = state
