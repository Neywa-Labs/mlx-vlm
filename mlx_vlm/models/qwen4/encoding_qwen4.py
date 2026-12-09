"""Segment-based Qwen4 chat encoding.

Adapted from Qwen4 (Apache-2.0), checkpoint revision 1818a053.
https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import groupby
from typing import Any

# canonical control-token strings
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
TOOL_CALL_O, TOOL_CALL_C = "<tool_call>", "</tool_call>"
THINK_O, THINK_C = "<think>", "</think>"
# vision / audio delimiters
VISION_START, VISION_END, IMAGE_PAD, VIDEO_PAD = (
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
)
AUDIO_START, AUDIO_END, AUDIO_PAD = "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>"


@dataclass
class EncodeSegment:
    text: str
    allow_special: bool


class Qwen4ChatEncoder:
    @staticmethod
    def normalize_thinking_controls(enable_thinking, reasoning_effort):
        if enable_thinking is not None and not isinstance(enable_thinking, bool):
            raise ValueError(f"Invalid enable_thinking: {enable_thinking!r}")
        if reasoning_effort not in (None, "off", "low", "high", "xhigh"):
            raise ValueError(f"Invalid reasoning_effort: {reasoning_effort!r}")
        if reasoning_effort is None:
            return "off" if enable_thinking is False else "high"
        if enable_thinking is not None and enable_thinking == (
            reasoning_effort == "off"
        ):
            raise ValueError(
                "Conflicting enable_thinking and reasoning_effort settings."
            )
        return reasoning_effort

    def normalize_messages(
        self,
        messages: list[dict],
        *,
        preserve_thinking: bool | None = True,
    ) -> list[dict]:
        """Return the message view shared by rendering and media extraction.

        Apply reasoning/role normalization, then align tool results. The input
        is not mutated; nested content may be shared. Prompt-only system instructions
        and generation prefixes are not added.
        """
        if preserve_thinking is not None and not isinstance(preserve_thinking, bool):
            raise ValueError(
                f"unsupported preserve_thinking value: {preserve_thinking!r}, expected True, False, or None"
            )

        if preserve_thinking is None:
            preserve_thinking = True

        msgs = [dict(message) for message in messages]

        for m in msgs:
            # `developer` role is rendered as a system turn
            if m.get("role") == "developer":
                m["role"] = "system"

            if m["role"] not in ("system", "user", "assistant", "tool"):
                raise ValueError(f"Unsupported Qwen4 chat role: {m['role']!r}")

            # reasoning content could be passed as `reasoning`
            if "reasoning_content" not in m and "reasoning" in m:
                m["reasoning_content"] = m["reasoning"]
                del m["reasoning"]

        if not preserve_thinking:
            # A tool or system message does not begin a new user task. With no user turn,
            # retain all reasoning rather than guessing a history boundary.
            last_user = next(
                (
                    i
                    for i in range(len(msgs) - 1, -1, -1)
                    if msgs[i].get("role") == "user"
                ),
                -1,
            )
            for i, m in enumerate(msgs):
                if i < last_user and m.get("role") == "assistant":
                    m["reasoning_content"] = []

        return self._reorder_tool_results(msgs)

    def encode(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        *,
        add_generation_prompt: bool = False,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        preserve_thinking: bool | None = True,
    ) -> list[EncodeSegment]:
        """Build the segment list for a whole conversation."""

        reasoning_effort = self.normalize_thinking_controls(
            enable_thinking, reasoning_effort
        )
        msgs = self.normalize_messages(messages, preserve_thinking=preserve_thinking)

        segs: list[EncodeSegment] = []
        tools_norm = self._normalize_tools(tools)

        msgs.insert(
            0,
            {
                "role": "system",
                "content": f"Reasoning effort is set to {reasoning_effort}.",
            },
        )

        for i, m in enumerate(msgs):
            role = m.get("role")
            if role == "system":
                self._render_system(
                    segs,
                    m,
                    tools_norm if i == 0 else None,
                )
            elif role == "user":
                self._render_user(segs, m)
            elif role == "assistant":
                self._render_assistant(segs, m)
            elif role == "tool":
                self._render_tool(segs, m)

        if add_generation_prompt:
            self._control(segs, f"{IM_START}assistant\n")
            # Adaptive mode: the next token may be </think> (no reasoning) or
            # ordinary reasoning content. With thinking off (reasoning_effort ==
            # "off"), pre-fill the empty think block. There is deliberately no
            # padding newline.
            self._control(segs, THINK_O)
            if reasoning_effort == "off":
                self._control(segs, THINK_C)
        return segs

    @staticmethod
    def _control(segs, text):
        if text:
            segs.append(EncodeSegment(text, True))

    @staticmethod
    def _data(segs, text):
        if text:
            segs.append(EncodeSegment(text, False))

    def _render_system(self, segs, m, tools_norm):
        self._control(segs, f"{IM_START}system\n")
        content = m.get("content")
        content_segs: list[EncodeSegment] = []
        self._render_content(content_segs, content)
        segs.extend(content_segs)
        if tools_norm:
            # Zero-text cache anchors must not introduce a separator.
            if any(s.text for s in content_segs):
                self._control(segs, "\n\n")
            self._render_tools_block(segs, tools_norm)
        self._control(segs, f"{IM_END}\n")

    def _render_user(self, segs, m):
        self._control(segs, f"{IM_START}user\n")
        self._render_content(segs, m.get("content"))
        self._control(segs, f"{IM_END}\n")

    def _render_tool(self, segs, m):
        self._control(segs, f"{IM_START}tool\n")
        self._render_content(segs, m.get("content"))
        # Association IDs and legacy <tool_response> wrappers are not rendered.
        self._control(segs, f"\n{IM_END}\n")

    def _render_assistant(self, segs, m):
        self._control(segs, f"{IM_START}assistant\n")
        content = m.get("content")
        reasoning = m.get("reasoning_content")
        tool_calls = m.get("tool_calls") or []

        # render the content block (text and/or images) into its own segment list
        content_block: list[EncodeSegment] = []
        self._render_content(content_block, content)

        # Canonicalize only the outer data-text boundaries of the content field,
        # stopping at the first media/control segment. Generation-time trailing
        # or leading whitespace on a historical turn would otherwise re-encode to
        # a different token run and drift the prefix the cache keyed on.
        # Internal whitespace, media and tool arguments are untouched. Emptied
        # segments are kept: there may be cache boundary/breakpoint flags which still
        # describe real content-part boundaries at the trimmed offsets.
        for segment in content_block:
            if not segment.text:
                continue
            if segment.allow_special:
                break
            segment.text = segment.text.lstrip()
            if segment.text:
                break
        for segment in reversed(content_block):
            if not segment.text:
                continue
            if segment.allow_special:
                break
            segment.text = segment.text.rstrip()
            if segment.text:
                break

        # Every historical assistant turn has exactly one tight think block.
        # Empty reasoning is ``<think></think>``. Normalize the reasoning's outer
        # whitespace just as for content, so the think block is stable across
        # re-encodes of the same history.
        reasoning_text = self._reasoning_to_text(reasoning).strip()
        self._control(segs, THINK_O)
        self._data(segs, reasoning_text)
        self._control(segs, THINK_C)

        # Append calls directly after the normalized content. Internal content
        # whitespace and tool-argument values remain unchanged.
        if content_block:
            segs.extend(content_block)
        for tc in tool_calls:
            segs.extend(self._tool_call_segments(tc))

        self._control(segs, IM_END)
        self._control(segs, "\n")

    def _tool_call_segments(self, tc: dict) -> list[EncodeSegment]:
        name, arguments = self._tc_fields(tc)
        pairs = self._normalize_arguments(arguments)
        # TOOL_CALL_O / TOOL_CALL_C are real control tokens and therefore hard
        # tokenizer boundaries. Everything between them is ordinary XML-ish text.
        # Keep that whole body in one data segment so its token IDs are exactly
        # those obtained by continuously tokenizing the rendered text. Splitting
        # ``<function=``, ``name`` and ``>`` into separate data segments creates
        # impossible-to-reproduce BPE boundaries, e.g. ``=`` + ``bash`` instead
        # of ``=b`` + ``ash`` for ``<function=bash>``.
        # Tool call content is ordinary data without protocol-level anti-injection.
        body = ["<function=", name, ">\n"]
        for k, v in pairs:
            body.extend(
                (
                    "<parameter=",
                    self._as_text(k),
                    ">\n",
                    self._as_text(v),
                    "\n</parameter>\n",
                )
            )
        body.append("</function>\n")
        return [
            EncodeSegment(f"{TOOL_CALL_O}\n", True),
            EncodeSegment("".join(body), False),
            EncodeSegment(TOOL_CALL_C, True),
        ]

    @staticmethod
    def _reorder_tool_results(messages):
        """Order fully matched runs of tool results by the preceding assistant's call order."""
        ordered = []
        call_order = {}
        for role, group in groupby(messages, key=lambda msg: msg["role"]):
            run = list(group)
            if role == "assistant":
                call_order = {}
                for position, call in enumerate(run[-1].get("tool_calls") or []):
                    if isinstance(call, dict) and call.get("id") is not None:
                        function = call.get("function")
                        name = (function if isinstance(function, dict) else call).get(
                            "name"
                        )
                        call_order.setdefault(str(call["id"]), (position, name))
            elif role == "tool":
                keys = [msg.get("tool_call_id", msg.get("id")) for msg in run]
                if all(key is not None and str(key) in call_order for key in keys):
                    matched = [
                        (call_order[str(key)], msg) for key, msg in zip(keys, run)
                    ]
                    run = []
                    for (_, name), msg in sorted(matched, key=lambda pair: pair[0][0]):
                        if name is not None:
                            msg["tool"] = name
                            if "name" in msg:
                                msg["name"] = name
                        run.append(msg)
            ordered.extend(run)
        return ordered

    @staticmethod
    def _tc_fields(tc: dict) -> tuple[str, Any]:
        if "function" in tc and isinstance(tc["function"], dict):
            fn = tc["function"]
            return fn.get("name", ""), fn.get("arguments")
        return tc.get("name", ""), tc.get("arguments")

    def _normalize_arguments(self, arguments: Any) -> list[tuple[str, Any]]:
        """Normalize arguments -> ordered list of (key, value).

        Accepts:
        - JSON string: OpenAI-compatibile
        - dict: Hugging Face transformers
        - list-of-dict (each dict's items expanded in order; duplicate / ordered keys preserved).
        """
        if arguments is None:
            return []
        if isinstance(arguments, str):
            s = arguments.strip()
            if s == "":
                return []
            try:
                arguments = json.loads(s)
            except json.JSONDecodeError:
                raise ValueError(f"tool arguments not valid JSON: {arguments!r}")
        if isinstance(arguments, dict):
            return list(arguments.items())
        if isinstance(arguments, list):
            pairs: list[tuple[str, Any]] = []
            for item in arguments:
                if isinstance(item, dict):
                    pairs.extend(item.items())
                else:
                    raise ValueError(
                        f"list argument element must be dict, got {item!r}"
                    )
            return pairs
        raise ValueError(f"unsupported arguments type: {type(arguments)}")

    @staticmethod
    def _as_text(v: Any) -> str:
        if isinstance(v, str):
            return v
        return json.dumps(v, ensure_ascii=False)

    @classmethod
    def _reasoning_to_text(cls, reasoning: Any) -> str:
        """Collapse ``reasoning_content`` to the inner text of the think block.

        Accepts a str (used verbatim) or a list of parts. The think block is
        plain text, so only text parts carry meaning; a text part's ``text`` is
        concatenated, and any other part is stringified defensively as data
        (same fallback as ``_render_content``). ``None`` -> "" (empty think).
        Both ``"foo"`` and ``[{"type": "text", "text": "foo"}]`` yield ``"foo"``,
        so str and parts forms render to identical tokens.
        """
        if reasoning is None:
            return ""
        if isinstance(reasoning, str):
            return reasoning
        if isinstance(reasoning, list):
            out: list[str] = []
            for part in reasoning:
                if isinstance(part, str):
                    out.append(part)
                elif isinstance(part, dict) and part.get("type") in (None, "text"):
                    out.append(part.get("text", ""))
                else:
                    out.append(cls._as_text(part))
            return "".join(out)
        return cls._as_text(reasoning)

    def _render_tools_block(self, segs, tools_norm: list[dict]):
        self._control(
            segs,
            "# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            "<tools>\n",
        )
        for t in tools_norm:
            self._data(segs, json.dumps(t, ensure_ascii=False))
            self._control(segs, "\n")
        self._control(
            segs,
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
        )
        # Only <tool_call> has dedicated boundary tokens. Dynamic function and
        # parameter names intentionally follow Qwen's plaintext XML-ish form.
        self._control(segs, f"{TOOL_CALL_O}\n")
        self._data(
            segs,
            "<function={function-name}>\n"
            "<parameter={parameter-name}>\n"
            "{parameter-value}\n"
            "</parameter>\n"
            "</function>\n",
        )
        self._control(segs, TOOL_CALL_C)

    @staticmethod
    def _normalize_tools(tools) -> list[dict]:
        if not tools:
            return []
        out = []
        for t in tools:
            if isinstance(t, dict) and t.get("type") == "function" and "function" in t:
                out.append(t)
            elif isinstance(t, dict) and "function" in t:
                out.append({"type": "function", "function": t["function"]})
            elif isinstance(t, dict):  # bare function schema
                out.append({"type": "function", "function": t})
            else:
                raise ValueError(f"unsupported tool spec: {t!r}")
        return out

    # ---- content (text + multimodal passthrough) -------------------------
    def _render_content(self, segs, content):
        if content is None:
            return
        if isinstance(content, str):
            self._data(segs, content)
            return
        if isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    self._data(segs, part)
                    continue
                ptype = part.get("type")
                if ptype == "text":
                    self._data(segs, part.get("text", ""))
                elif ptype in ("image", "image_url"):
                    self._control(segs, f"{VISION_START}{IMAGE_PAD}{VISION_END}")
                elif ptype in ("video", "video_url"):
                    self._control(segs, f"{VISION_START}{VIDEO_PAD}{VISION_END}")
                elif ptype in ("audio", "audio_url"):
                    self._control(segs, f"{AUDIO_START}{AUDIO_PAD}{AUDIO_END}")
                else:
                    raise ValueError(f"unsupported content part type: {ptype!r}")
            return
        self._data(segs, self._as_text(content))
