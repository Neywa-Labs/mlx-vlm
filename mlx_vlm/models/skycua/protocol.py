"""Pure-Python SkyCUA protocol: 17 actions, XML writer, history resizing, prompts."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from .config import (
    DIRECTIONS,
    FLAGS,
    OP_NAMES_V3,
    OP_NAMES_V4,
    PAYLOAD,
    SPATIAL_OPS,
)
from .geometry import decode_point, encode_point

QWEN38_TOOL = "qwen38_tool_v1"
AGENT_VENUS = "agent_venus_v1"
XML_FORMATS = (AGENT_VENUS, QWEN38_TOOL)
XML_PREFIXES = {
    "type": "<tool_call>\n<function=Type>\n<parameter=content>\n",
    "open_app": "<tool_call>\n<function=LaunchApp>\n<parameter=app>\n",
}
XML_STOP = "\n</parameter>"
RESERVED_CONTROL = (
    "<|",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
)

PLAN_HANDOFF = (
    "\n\nInside <think>, diagnose current progress or the blocker and outline a concise, "
    "actionable 3–6 step plan. End with explicit next steps for the fast executor. "
    "Execute only Step 1 now using the required action or tool call."
)
FINISH_VERIFICATION = (
    "\n\nVerify the proposed completion or infeasibility against the visible evidence for every "
    "requirement. Finish only if verified. Otherwise perform a concrete corrective action."
)

# Special token IDs for Qwen3.5 / Qwen3.8 tokenizer
IM_START_ID = 248045
IM_END_ID = 248046
ENDOFTEXT_ID = 248044
VISION_START_ID = 248053
VISION_END_ID = 248054
IMAGE_PAD_ID = 248056
TOOL_CALL_OPEN_ID = 248058
TOOL_CALL_CLOSE_ID = 248059
THINK_OPEN_ID = 248068
THINK_CLOSE_ID = 248069
NEWLINE_ID = 198
DOUBLE_NEWLINE_ID = 271

THINK_SUFFIX = (IM_START_ID, 74455, NEWLINE_ID, THINK_OPEN_ID, NEWLINE_ID)
NATIVE_SUFFIX = (IM_START_ID, 74455, NEWLINE_ID, THINK_OPEN_ID, DOUBLE_NEWLINE_ID, THINK_CLOSE_ID, DOUBLE_NEWLINE_ID)

_SUPPORT = {
    "desktop": "click double_click triple_click right_click hover drag scroll type key hotkey wait done fail",
    "browser": "click double_click long_press hover drag scroll type key hotkey navigate_back navigate_home wait done fail",
    "mobile": "click double_click long_press drag scroll type key navigate_back navigate_home open_app wait done fail",
    "grounding": "click done",
}

FAST_EXECUTOR_CAPABILITIES = {
    "web": tuple(sorted("click double_click right_click scroll key hotkey navigate_back type done".split())),
    "game": ("click", "double_click", "hover", "long_press", "drag", "scroll", "wait", "done"),
    "mobile": tuple(sorted(set(_SUPPORT["mobile"].split()) - {"open_app"})),
    "desktop": tuple(_SUPPORT["desktop"].split()),
}


def _safe(text: str) -> str:
    if not isinstance(text, str) or re.search(
        r"<\||<\s*(?:/\s*)?(?:think|action|tool_call|tool_response)\b|</?(?:image|video|vision)(?:\s|>)",
        text,
        re.I,
    ):
        raise ValueError("Reserved control or invalid text")
    text.encode("utf-8")
    return text


def action_support(
    domain: str,
    action_version: int = 4,
    observable_state: Optional[Dict[str, Any]] = None,
    executor_capabilities: Optional[Sequence[str] | Dict[str, bool]] = None,
) -> frozenset[str]:
    if domain not in _SUPPORT or action_version not in (3, 4):
        raise ValueError(f"Invalid domain={domain!r} or action_version={action_version!r}")
    allowed = set(_SUPPORT[domain].split()).intersection(
        OP_NAMES_V3 if action_version == 3 else OP_NAMES_V4
    )
    if executor_capabilities is None and observable_state:
        executor_capabilities = FAST_EXECUTOR_CAPABILITIES.get(observable_state.get("platform"))
    if executor_capabilities is not None:
        caps = executor_capabilities
        allowed.intersection_update([k for k in caps if caps[k]] if isinstance(caps, dict) else caps)
    state = observable_state or {}
    if state.get("terminal"):
        return frozenset()
    if state.get("can_go_back") is False:
        allowed.discard("navigate_back")
    if state.get("can_type") is False:
        allowed.discard("type")
    return frozenset(allowed)


def fixed_argument(
    domain: str, name: str, *, variable_browser_scroll: bool = False
) -> Any:
    if name == "select" or (domain != "desktop" and name in ("clear", "enter", "grounded")):
        return False
    if name == "key" and domain == "mobile":
        return "Enter"
    if name == "amount" and (domain == "mobile" or (domain == "browser" and not variable_browser_scroll)):
        return 3
    return None


@dataclass(frozen=True)
class UnifiedAction:
    kind: str
    x: float | None = None
    y: float | None = None
    x2: float | None = None
    y2: float | None = None
    direction: str | None = None
    text: str | None = None
    key: str | None = None
    combo: str | None = None
    name: str | None = None
    clear: bool = False
    enter: bool = False
    select: bool = False
    amount: int = 3

    def __post_init__(self) -> None:
        if self.kind not in OP_NAMES_V4:
            raise ValueError(f"Unknown action {self.kind!r}")
        spatial = (
            self.kind in SPATIAL_OPS and not (self.kind == "scroll" and self.x is None)
        ) or (self.kind == "type" and self.x is not None)
        for coord, required in (
            (self.x, spatial),
            (self.y, spatial),
            (self.x2, self.kind == "drag"),
            (self.y2, self.kind == "drag"),
        ):
            if required != (coord is not None) or (
                required and (type(coord) not in (float, int) or not 0 <= coord <= 999)
            ):
                raise ValueError(f"Invalid coordinate for {self.kind}: {coord!r}")
        for kind, field_name in PAYLOAD.items():
            value = getattr(self, field_name)
            if self.kind == kind:
                if not isinstance(value, str) or (kind in ("key", "hotkey") and not value.strip()):
                    raise ValueError(f"Missing {field_name} for {self.kind}")
            elif value is not None:
                raise ValueError(f"Unexpected {field_name} for {self.kind}")
        if self.kind == "scroll" and self.direction not in DIRECTIONS:
            raise ValueError(f"Invalid scroll direction: {self.direction!r}")
        if type(self.amount) is not int or not 1 <= self.amount <= 8 or (
            self.kind != "scroll" and self.amount != 3
        ):
            raise ValueError(f"Invalid scroll amount: {self.amount!r}")
        for k in FLAGS:
            flag = getattr(self, k)
            if type(flag) is not bool or (flag and self.kind != "type"):
                raise ValueError(f"Invalid typing flag {k}={flag!r}")

    @property
    def points(self) -> Tuple[Tuple[float, float], ...]:
        if self.x is None:
            return ()
        first = ((self.x / 999.0, self.y / 999.0),)
        return first if self.x2 is None else first + ((self.x2 / 999.0, self.y2 / 999.0),)

    def cells(self, grid_hw: Tuple[int, int]) -> Tuple[Tuple[int, int], ...]:
        return tuple(encode_point(*pt, grid_hw) for pt in self.points)

    @classmethod
    def from_cells(
        cls,
        kind: str,
        cells: Sequence[Tuple[int, int]],
        grid_hw: Tuple[int, int],
        **kwargs: Any,
    ) -> "UnifiedAction":
        coords = [v * 999.0 for j, u in cells for v in decode_point(j, u, grid_hw)]
        return cls(kind, *coords, **kwargs)

    def to_dict(self) -> Dict[str, Any]:
        return {
            k: v
            for k, v in asdict(self).items()
            if v is not None and (k != "amount" or v != 3) and (k not in FLAGS or v)
        }

    def __str__(self) -> str:
        args = [v for v in (self.x, self.y, self.x2, self.y2) if v is not None]
        if self.kind in PAYLOAD:
            args.append(getattr(self, PAYLOAD[self.kind]))
        if self.amount != 3:
            args.append(self.amount)
        encoded = [json.dumps(v, ensure_ascii=False) for v in args]
        encoded.extend(f"{k}=true" for k in FLAGS if getattr(self, k))
        return f"{self.kind}({', '.join(encoded)})"


def parse_action(raw: str | Dict[str, Any]) -> UnifiedAction:
    if isinstance(raw, dict):
        return UnifiedAction(**raw)
    text = raw.strip()
    if text.startswith("{"):
        return parse_action(json.loads(text))
    node = ast.parse(text, mode="eval").body
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
        raise ValueError("Expected an action call")
    kind = {"go_back": "navigate_back", "select": "type"}.get(node.func.id, node.func.id)
    args = [ast.literal_eval(a) for a in node.args]
    fields_list: List[str] = []
    if (kind in SPATIAL_OPS and not (kind == "scroll" and len(args) == 1)) or (
        kind == "type" and len(args) >= 3
    ):
        fields_list.extend(("x", "y"))
    if kind == "drag":
        fields_list.extend(("x2", "y2"))
    if kind in PAYLOAD:
        fields_list.append(PAYLOAD[kind])
    if kind == "scroll" and len(args) == 4:
        fields_list.append("amount")
    kwargs = dict(zip(fields_list, args, strict=True))
    if node.func.id == "select":
        kwargs["select"] = True
    for kw in node.keywords:
        if kw.arg not in FLAGS or kw.arg in kwargs or kind != "type":
            raise ValueError("Invalid action keyword")
        kwargs[kw.arg] = (
            kw.value.id == "true"
            if isinstance(kw.value, ast.Name) and kw.value.id in ("true", "false")
            else ast.literal_eval(kw.value)
        )
    return UnifiedAction(kind, **kwargs)


# ---------------------------------------------------------------------------
# Short XML writer (<function=Type>, <function=LaunchApp>)
# ---------------------------------------------------------------------------

class WriterResult:
    def __init__(self, text: Optional[str], finish_reason: str):
        self.text = text
        self.finish_reason = finish_reason

    def __iter__(self):
        return iter((self.text, self.finish_reason))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, WriterResult):
            return (self.text, self.finish_reason) == (other.text, other.finish_reason)
        if isinstance(other, tuple):
            return (self.text, self.finish_reason) == other
        return NotImplemented

    def __repr__(self) -> str:
        return f"WriterResult(text={self.text!r}, finish_reason={self.finish_reason!r})"


def writer_prefix_ids(tokenizer: Any, kind: str, format_version: str = QWEN38_TOOL) -> List[int]:
    if format_version not in XML_FORMATS:
        raise ValueError(f"Unsupported XML writer format: {format_version}")
    if kind not in XML_PREFIXES:
        raise ValueError(f"Unsupported writer action kind: {kind}")
    text = XML_PREFIXES[kind]
    prefix = list(tokenizer.encode(text, add_special_tokens=False))
    if prefix[0] != TOOL_CALL_OPEN_ID or tokenizer.decode(prefix) != text:
        raise ValueError(f"Expected native <tool_call> opener token {TOOL_CALL_OPEN_ID}, got {prefix}")
    return prefix


def encode_writer_target(
    tokenizer: Any, kind: str, text: str, *, format_version: str = QWEN38_TOOL
) -> Tuple[List[int], List[int]]:
    prefix = writer_prefix_ids(tokenizer, kind, format_version)
    value = _safe(text)
    if re.search(r"</?(?:parameter|function)\b", value, re.I):
        raise ValueError("Reserved XML writer delimiter in value")
    target = list(tokenizer.encode(value + XML_STOP, add_special_tokens=False))
    if len(target) > 96:
        raise ValueError("Writer target exceeds 96 tokens")
    res = decode_writer_result(tokenizer, target, format_version=format_version)
    if res.text != value:
        raise ValueError("Non-reversible XML writer value")
    return prefix, target


def decode_writer_result(
    tokenizer: Any,
    token_ids: Sequence[int],
    *,
    eos_ids: Sequence[int] = (),
    format_version: str = QWEN38_TOOL,
) -> WriterResult:
    if format_version not in XML_FORMATS:
        raise ValueError(f"Unsupported XML format: {format_version}")
    tokens = [int(t) for t in token_ids]
    eos = {tokenizer.eos_token_id, *eos_ids}
    if tokens and tokens[-1] in eos:
        return WriterResult(None, "eos_unclosed")
    specials = set(getattr(tokenizer, "all_special_ids", ()) or ())
    if set(tokens).intersection(eos.union(specials)):
        return WriterResult(None, "reserved_control")
    if len(tokens) > 96:
        return WriterResult(None, "unclosed_at_96")
    raw = tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if XML_STOP not in raw:
        return WriterResult(None, "unclosed_at_96" if len(tokens) >= 96 else "unclosed_at_32")
    value, _, tail = raw.partition(XML_STOP)
    if tail or re.search(r"</?(?:parameter|function)\b", value, re.I):
        return WriterResult(None, "invalid_escape")
    try:
        return WriterResult(_safe(value), "closed")
    except ValueError:
        return WriterResult(None, "reserved_control")


def format_xml_tool_call(action: UnifiedAction) -> str:
    """Format a type or open_app UnifiedAction as complete XML tool call."""
    if action.kind == "type":
        return f"{XML_PREFIXES['type']}{action.text}{XML_STOP}\n</function>\n</tool_call>"
    if action.kind == "open_app":
        return f"{XML_PREFIXES['open_app']}{action.name}{XML_STOP}\n</function>\n</tool_call>"
    raise ValueError(f"XML writer supports only type/open_app, got {action.kind}")


# ---------------------------------------------------------------------------
# Multi-image history resizing (lanczos-grid32)
# ---------------------------------------------------------------------------

def cap_history(
    images: Sequence[Image.Image],
    cap: Optional[int],
    max_pixels: int,
    min_pixels: int,
) -> List[Image.Image]:
    """Fit history screenshots to Qwen merged 32x32 patch grid; leaves last frame intact."""
    if not images:
        return []
    if cap is None:
        return list(images)
    if cap < max(1024, min_pixels):
        raise ValueError("History pixel cap below processor minimum")
    limit = min(cap, max_pixels)
    result: List[Image.Image] = []
    for image in images[:-1]:
        w, h = image.size
        scale = min(1.0, (limit / (w * h)) ** 0.5)
        width = max(1, int(w * scale / 32))
        height = max(1, int(h * scale / 32))
        width = min(width, limit // 1024)
        height = min(height, limit // 1024 // width)
        if w * h > limit or round(w / 32) * round(h / 32) * 1024 > limit:
            image = image.resize((width * 32, height * 32), Image.Resampling.LANCZOS)
        result.append(image)
    result.append(images[-1])
    return result


def apply_history_profile(
    images: Sequence[Image.Image],
    *,
    max_images: int = 10,
    min_pixels: int = 65536,
    max_pixels: int = 2073600,
    history_max_pixels: Optional[int] = 589824,
    far_history_max_pixels: Optional[int] = 131072,
    recent_history_frames: int = 1,
) -> List[Image.Image]:
    """Apply SkyCUA-27B multi-image history window and lanczos-grid32 resizing."""
    imgs = [im if im.mode == "RGB" else im.convert("RGB") for im in images[-max_images:]]
    if not imgs:
        raise ValueError("Expected at least one screenshot")
    if far_history_max_pixels is not None:
        count = max(0, len(imgs) - 1 - recent_history_frames)
        if count > 0:
            older = cap_history([*imgs[:count], imgs[-1]], far_history_max_pixels, max_pixels, min_pixels)[:-1]
            near = cap_history(imgs[count:], history_max_pixels, max_pixels, min_pixels)
            return older + near
    return cap_history(imgs, history_max_pixels, max_pixels, min_pixels)


# ---------------------------------------------------------------------------
# Fast / slow prompt slot assembly (zero PyTorch)
# ---------------------------------------------------------------------------

def insert_latent_and_action_slots(
    tokens: List[int],
    *,
    num_latent_slots: int = 8,
    mode: str = "fast",
) -> Tuple[List[int], List[int], Optional[int], Optional[int]]:
    """Transform rendered Qwen3.5/3.8 prompt tokens into fast latent-slot layout.

    Returns (new_tokens, slot_positions, closing_think_pos, action_pos).
    """
    expected = THINK_SUFFIX if mode == "native_think" else NATIVE_SUFFIX
    if tuple(tokens[-len(expected) :]) != expected:
        raise ValueError(f"Unexpected assistant suffix for mode={mode}: {tokens[-len(expected):]}")
    out = list(tokens)
    slots: List[int] = []
    action_pos: Optional[int] = None
    if mode == "fast":
        if num_latent_slots:
            prefix = out[:-3] + [NEWLINE_ID]
            slots = list(range(len(prefix), len(prefix) + num_latent_slots))
            out = prefix + [NEWLINE_ID] * num_latent_slots + [NEWLINE_ID, THINK_CLOSE_ID, DOUBLE_NEWLINE_ID]
        action_pos = len(out)
        slots.append(action_pos)
        out.append(NEWLINE_ID)
    close_pos = None if mode == "native_think" else len(out) - 2 - int(mode == "fast")
    if close_pos is not None and out[close_pos] != THINK_CLOSE_ID:
        raise ValueError(f"Invalid think close boundary at index {close_pos}")
    return out, slots, close_pos, action_pos
