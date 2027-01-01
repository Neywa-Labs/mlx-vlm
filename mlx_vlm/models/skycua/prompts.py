"""Pure-Python SkyCUA qwen38_tool_v1 prompt assembly & fast_keep_last_think truncation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from .protocol import (
    FINISH_VERIFICATION,
    IMAGE_PAD_ID,
    PLAN_HANDOFF,
    QWEN38_TOOL,
    _safe,
    apply_history_profile,
    insert_latent_and_action_slots,
)

_DEFAULT_SYSTEM = (
    "**You are a GUI Agent.** Your role is to analyze the user's task and execute "
    "precise actions using the provided tools.\n\n### User Task\n{user_task}"
)
_DOMAIN_CONTROLS = {
    "grounding": "Click(point) or CallUser if absent.",
    "desktop": "Pointer, keyboard, Type(content), Swipe, Wait, Finished, CallUser.",
    "browser": "Pointer, keyboard, Type(content), Swipe, Wait, Finished, CallUser.",
    "mobile": "Touch, Swipe, Type(content), LaunchApp(app), PressBack, PressHome, Wait, Finished.",
}


def load_venus_assets(assets_dir: Optional[Path] = None) -> Tuple[str, List[Dict[str, Any]]]:
    """Load verbatim Agent-Venus system.txt and tools.json when available."""
    candidates = [assets_dir] if assets_dir else []
    candidates.append(
        Path(__file__).resolve().parents[1]
        / "SkyCUA"
        / "src"
        / "skycua"
        / "agent_venus_assets"
    )
    for d in candidates:
        if d and (d / "system.txt").is_file() and (d / "tools.json").is_file():
            return (d / "system.txt").read_text(), json.loads((d / "tools.json").read_text())
    return _DEFAULT_SYSTEM, []


def xml_system_prompt(
    domain: str,
    task: str,
    route: str = "fast",
    *,
    format_version: str = QWEN38_TOOL,
    slow_plan_handoff: bool = False,
    assets_dir: Optional[Path] = None,
) -> str:
    template, _ = load_venus_assets(assets_dir)
    text = template.format(
        user_task=_safe(task),
        sudo_password="password" if domain == "desktop" else "unavailable",
    )
    if route == "native" and slow_plan_handoff:
        text += PLAN_HANDOFF
    if route == "fast" and format_version == QWEN38_TOOL:
        text += f"\n\n{domain} controls: {_DOMAIN_CONTROLS[domain]}"
    return text


def xml_tools(domain: str, assets_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    _, tools = load_venus_assets(assets_dir)
    if not tools or domain != "mobile":
        return tools
    out = list(tools)
    for name, props in (
        ("LaunchApp", {"app": {"type": "string"}}),
        ("PressBack", {}),
        ("PressHome", {}),
        (
            "LongPress",
            {
                "point": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 2,
                    "maxItems": 2,
                }
            },
        ),
    ):
        out.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "parameters": {
                        "type": "object",
                        "properties": props,
                        "required": list(props),
                        "additionalProperties": False,
                    },
                },
            }
        )
    return out


def truncate_thought(
    tokenizer: Any, text: str, max_tokens: int = 384, head_tokens: int = 96
) -> str:
    """Budget separator and re-tokenization while preserving structured checklist/plan tail."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return text
    checklist = re.search(
        r"(?m)^Remaining:[^\n]*\nSubgoal:[^\n]*\nNext:[^\n]*\nFinish only when:[^\n]*\s*\Z",
        text,
    )
    if checklist and len(tokenizer.encode(checklist.group(), add_special_tokens=False)) <= max_tokens:
        return checklist.group()
    head = head_tokens if head_tokens < max_tokens else max_tokens // 4
    tail = max_tokens - head
    while tail:
        end = tokenizer.decode(
            ids[-tail:], skip_special_tokens=False, clean_up_tokenization_spaces=False
        ).lstrip("\ufffd")
        if head:
            start = tokenizer.decode(
                ids[:head], skip_special_tokens=False, clean_up_tokenization_spaces=False
            ).rstrip("\ufffd")
            candidate = start + "\n...\n" + end
        else:
            candidate = end
        over = len(tokenizer.encode(candidate, add_special_tokens=False)) - max_tokens
        if over <= 0:
            return candidate
        if head:
            head = max(0, head - over)
        else:
            tail = max(0, tail - over)
    return ""


def compile_prompt_mlx(
    processor: Any,
    images: Sequence[Image.Image],
    task: str,
    *,
    domain: str = "desktop",
    mode: str = "fast",
    cfg: Any = None,
    slow_plan_handoff: bool = False,
    verify_finish: bool = False,
    history_messages: Sequence[Dict[str, Any]] = (),
    assets_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compile a pure-MLX prompt dict using Qwen3VLProcessor (no PyTorch dependency)."""
    import mlx.core as mx

    min_px = 65536 if cfg is None else cfg.visual_profile.min_pixels
    max_px = 2073600 if cfg is None else cfg.visual_profile.max_pixels
    hist_px = 589824 if cfg is None else cfg.visual_profile.history_max_pixels
    far_px = 131072 if cfg is None else cfg.visual_profile.far_history_max_pixels
    recent = 1 if cfg is None else cfg.visual_profile.recent_history_frames
    max_imgs = 10 if cfg is None else cfg.visual_profile.max_images
    n_slots = 8 if cfg is None else cfg.num_latent_slots

    imgs = apply_history_profile(
        images,
        max_images=max_imgs,
        min_pixels=min_px,
        max_pixels=max_px,
        history_max_pixels=hist_px,
        far_history_max_pixels=far_px,
        recent_history_frames=recent,
    )
    eff_task = task + (FINISH_VERIFICATION if (verify_finish and mode != "fast") else "")
    sys_text = xml_system_prompt(
        domain,
        eff_task,
        route="fast" if mode == "fast" else "native",
        slow_plan_handoff=slow_plan_handoff and mode == "native_think",
        assets_dir=assets_dir,
    )

    messages: List[Dict[str, Any]] = [{"role": "system", "content": sys_text}]
    messages.extend(history_messages)
    for im in imgs[:-1]:
        messages.append(
            {"role": "user", "content": [{"type": "text", "text": "Current Screenshot:\n"}, {"type": "image"}]}
        )
        _ = im
    messages.append(
        {"role": "user", "content": [{"type": "text", "text": "Current Screenshot:\n"}, {"type": "image"}]}
    )

    tools = xml_tools(domain, assets_dir=assets_dir) if mode != "fast" else None
    try:
        rendered = processor.apply_chat_template(
            messages,
            tokenize=False,
            tools=tools or None,
            add_generation_prompt=True,
            enable_thinking=(mode == "native_think"),
            add_vision_id=False,
        )
    except ImportError:
        # Minimal exact Qwen3.5/3.8 fallback when jinja2 is absent (e.g. minimal MLX venvs).
        parts: List[str] = []
        for m in messages:
            role = m["role"]
            body = m["content"]
            if isinstance(body, list):
                text_bits = []
                for item in body:
                    if item["type"] == "text":
                        text_bits.append(item["text"])
                    elif item["type"] == "image":
                        text_bits.append("<|vision_start|><|image_pad|><|vision_end|>")
                body_str = "".join(text_bits)
            else:
                body_str = str(body)
            parts.append(f"<|im_start|>{role}\n{body_str}<|im_end|>\n")
        if mode == "native_think":
            parts.append("<|im_start|>assistant\n<think>\n")
        else:
            parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        rendered = "".join(parts)
    batch = processor(
        text=[rendered],
        images=imgs,
        size={"shortest_edge": min_px, "longest_edge": max_px},
        add_special_tokens=False,
        return_tensors="np",
    )
    tokens = batch["input_ids"][0].tolist()
    grid = batch["image_grid_thw"]
    _, gh, gw = map(int, grid[-1].tolist())
    grid_hw = (gh // 2, gw // 2)
    current_n = grid_hw[0] * grid_hw[1]

    if mode == "fast":
        tokens, slots, close_pos, action_pos = insert_latent_and_action_slots(
            tokens, num_latent_slots=n_slots, mode="fast"
        )
    else:
        slots, close_pos, action_pos = [], None, None

    all_img_pos = [i for i, tok in enumerate(tokens) if tok == IMAGE_PAD_ID]
    return {
        "input_ids": mx.array([tokens], dtype=mx.int32),
        "pixel_values": mx.array(batch["pixel_values"]),
        "image_grid_thw": mx.array(grid, dtype=mx.int32),
        "slot_positions": slots,
        "image_positions": all_img_pos[-current_n:],
        "grid_hw": grid_hw,
        "closing_think_pos": close_pos,
        "action_pos": action_pos,
    }
