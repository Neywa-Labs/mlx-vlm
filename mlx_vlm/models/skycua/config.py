"""Pure-MLX SkyCUA configuration and action/vocabulary constants."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

OP_NAMES_V3: Tuple[str, ...] = (
    "click",
    "double_click",
    "right_click",
    "long_press",
    "hover",
    "drag",
    "scroll",
    "type",
    "key",
    "hotkey",
    "navigate_back",
    "navigate_home",
    "open_app",
    "wait",
    "done",
)
OP_NAMES_V4: Tuple[str, ...] = (*OP_NAMES_V3, "fail", "triple_click")
SPATIAL_OPS = frozenset(
    {
        "click",
        "double_click",
        "right_click",
        "long_press",
        "hover",
        "drag",
        "scroll",
        "triple_click",
    }
)
NON_PRECISION = frozenset(
    {
        "scroll",
        "key",
        "hotkey",
        "wait",
        "done",
        "navigate_back",
        "navigate_home",
        "open_app",
    }
)

DIRECTIONS: Tuple[str, ...] = ("up", "down", "left", "right")
KEYS: Tuple[str, ...] = (
    "Enter",
    "Tab",
    "Escape",
    "Backspace",
    "Delete",
    "Meta",
    "Space",
    "ArrowUp",
    "ArrowDown",
    "ArrowLeft",
    "ArrowRight",
    "Home",
    "End",
    "PageUp",
    "PageDown",
    *"abcdefghijklmnopqrstuvwxyz0123456789",
    *(f"F{i}" for i in range(1, 13)),
)
HOTKEYS: Tuple[str, ...] = (
    *(f"Control+{k}" for k in "abcdefghijklmnopqrstuvwxyz"),
    "Control+Shift+t",
    "Control+Shift+s",
    "Alt+Tab",
    "Alt+F4",
    "Control+Enter",
    "Shift+Tab",
    "Meta+c",
    "Meta+v",
    "Meta+a",
)
PAYLOAD = {
    "key": "key",
    "hotkey": "combo",
    "open_app": "name",
    "type": "text",
    "scroll": "direction",
}
FLAGS: Tuple[str, ...] = ("clear", "enter", "select")
LATENT_COUNTS: Tuple[int, ...] = (0, 4, 8, 16, 32)
KEY_SOURCES: Tuple[str, ...] = ("final", "multilayer_23_27_31", "merger_final")
POINTER_MODES: Tuple[str, ...] = ("standard", "attn_fused", "attn_fused_v2")


def full_layers(layer_types: Tuple[str, ...]) -> Tuple[int, ...]:
    return tuple(i for i, kind in enumerate(layer_types) if kind == "full_attention")


def default_layer_types(num_layers: int = 64, interval: int = 4) -> Tuple[str, ...]:
    return tuple(
        "full_attention" if (i + 1) % interval == 0 else "linear_attention"
        for i in range(num_layers)
    )


def lora_target_names(
    start_layer: int,
    layer_types: Tuple[str, ...],
    lora_all_full_attn: bool = False,
) -> Tuple[str, ...]:
    """Return HF-style relative module names targeted by fast-path LoRA."""
    names = []
    for i, kind in enumerate(layer_types):
        if i < start_layer and not (lora_all_full_attn and kind == "full_attention"):
            continue
        prefix = f"model.language_model.layers.{i}."
        if kind == "full_attention":
            names.extend(prefix + f"self_attn.{p}_proj" for p in "qkvo")
        else:
            names.extend(prefix + "linear_attn." + p for p in ("in_proj_qkv", "out_proj"))
        if i >= start_layer:
            names.extend(prefix + f"mlp.{p}_proj" for p in ("gate", "up", "down"))
    return tuple(names)


@dataclass(frozen=True)
class VisualProfile:
    min_pixels: int = 65536
    max_pixels: int = 2073600
    history_max_pixels: int | None = 589824
    add_vision_id: bool = False
    max_images: int = 10
    color: str = "RGB"
    history_resize: str = "lanczos-grid32"
    far_history_max_pixels: int | None = 131072
    recent_history_frames: int = 1


GROUNDING_VISUAL_PROFILE = VisualProfile(
    min_pixels=3136,
    max_pixels=4194304,
    history_max_pixels=None,
    max_images=1,
    far_history_max_pixels=None,
    recent_history_frames=0,
)


@dataclass(frozen=True)
class SkyCUAPolicyConfig:
    hidden_size: int = 5120
    width: int = 512
    num_latent_slots: int = 8
    key_source: str = "final"
    order: str = "image_first"
    stage: str = "1b"
    seed: int = 20261215
    refusal_threshold: float = 0.5
    lora_rank: int = 64
    lora_alpha: int = 128
    lora_start_layer: int = 12
    pointer_mode: str = "attn_fused_v2"
    offset_vision_skip: bool = False
    offset_mode: str = "subpatch_local"
    offset_decode: str = "argmax"
    refusal_spatial_features: bool = False
    router_lr: float | None = None
    native_refusal_prior: bool = False
    layer_types: Tuple[str, ...] = default_layer_types(64, 4)
    backbone_type: str = "qwen3_5"
    prefix_bidir: bool = True
    lora_all_full_attn: bool = True
    format_version: str = "qwen38_tool_v1"
    fast_system_prompt_variant: str = "compact"
    native_system_prompt_variant: str = "full"
    action_version: int = 4
    max_images: int = 10
    drag_end_condition: str = "start_conditioned"
    variable_browser_scroll: bool = True
    fast_state_feedback: bool = True
    far_history_max_pixels: int | None = 131072
    recent_history_frames: int = 1
    fast_keep_last_think: bool = True
    fast_think_max_tokens: int = 384
    slow_plan_handoff: bool = True
    entropy_threshold: float = 0.8
    # Precision contract metadata
    precision_backbone: str = "bf16"
    precision_gdn_A_log_norm: str = "fp32"
    precision_heads_slots_lora: str = "fp32"

    def __post_init__(self) -> None:
        object.__setattr__(self, "layer_types", tuple(self.layer_types))
        if self.pointer_mode not in POINTER_MODES:
            raise ValueError(f"Unsupported pointer_mode: {self.pointer_mode}")
        if self.offset_mode not in ("legacy", "subpatch_local"):
            raise ValueError(f"Unsupported offset_mode: {self.offset_mode}")
        if self.offset_decode not in ("argmax", "expectation"):
            raise ValueError(f"Unsupported offset_decode: {self.offset_decode}")
        if self.num_latent_slots not in LATENT_COUNTS:
            raise ValueError(f"Unsupported num_latent_slots: {self.num_latent_slots}")
        if self.action_version not in (3, 4):
            raise ValueError(f"Unsupported action_version: {self.action_version}")

    def lora_targets(self) -> Tuple[str, ...]:
        return lora_target_names(
            self.lora_start_layer, self.layer_types, self.lora_all_full_attn
        )

    @property
    def op_names(self) -> Tuple[str, ...]:
        return OP_NAMES_V3 if self.action_version == 3 else OP_NAMES_V4

    @property
    def visual_profile(self) -> VisualProfile:
        return VisualProfile(
            max_images=self.max_images,
            far_history_max_pixels=self.far_history_max_pixels,
            recent_history_frames=self.recent_history_frames,
        )

    @classmethod
    def from_policy_json(cls, data: dict) -> "SkyCUAPolicyConfig":
        model_cfg = dict(data["model"])
        precision = data.get("precision") or {}
        if "layer_types" in model_cfg:
            model_cfg["layer_types"] = tuple(model_cfg["layer_types"])
        model_cfg["precision_backbone"] = precision.get("backbone", "bf16")
        model_cfg["precision_gdn_A_log_norm"] = precision.get("gdn_A_log_norm", "fp32")
        model_cfg["precision_heads_slots_lora"] = precision.get(
            "heads_slots_lora", "fp32"
        )
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in model_cfg.items() if k in known})
