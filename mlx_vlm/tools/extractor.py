"""Extract structured tool calls from a model's text output.

Format-agnostic: given the parser module selected for the model (see
:mod:`mlx_vlm.tools.registry`), it slices the text between the parser's markers,
delegates per-format decoding to ``parse_tool_call``, and emits OpenAI-shaped
calls.
"""

import json
import logging
import re
import uuid
from typing import List, Optional

from .base import ToolParser
from .types import ParseResult

logger = logging.getLogger("mlx_vlm.server")


def _emit_calls(
    parsed_calls: List[dict], called_tools: List[dict], errors: List[str]
) -> None:
    """Turn ``parse_tool_call`` output into OpenAI-shaped calls, reporting bad entries."""
    for tool_call in parsed_calls:
        try:
            args = tool_call["arguments"]
            called_tools.append(
                {
                    "type": "function",
                    "index": len(called_tools),
                    "id": str(uuid.uuid4()),
                    "function": {
                        "name": tool_call["name"].strip(),
                        "arguments": (
                            args
                            if isinstance(args, str)
                            else json.dumps(args, ensure_ascii=False)
                        ),
                    },
                },
            )
        except Exception as exc:
            logger.warning("Invalid tool call %r: %s", tool_call, exc)
            errors.append(str(exc))


def _whole_arguments(tool_call: dict) -> bool:
    """True when a call's arguments are a decoded value or a complete JSON string."""
    args = tool_call.get("arguments")
    if isinstance(args, str) and args.strip():
        try:
            json.loads(args)
        except ValueError:
            return False
    return args is not None


def _ended_by_stop_token(
    tool_module: ToolParser, calls: List[dict], finish_reason: Optional[str]
) -> bool:
    """A call that arrives without its end marker is finished when the marker is
    one of the model's stop tokens, the arguments are whole JSON, and the token
    limit did not cut the generation."""
    return (
        getattr(tool_module, "tool_call_end_is_stop", False)
        and finish_reason != "length"
        and all(_whole_arguments(call) for call in calls)
    )


def process_tool_calls(
    model_output: str,
    tool_module: ToolParser,
    tools,
    *,
    finish_reason: Optional[str] = None,
) -> ParseResult:
    """Parse tool calls from model output using the given tool parser module.

    ``finish_reason`` is the generation's own (``"stop"`` or ``"length"``). It
    only matters for a call that arrives without its end marker; see
    ``tool_call_end_is_stop`` in :mod:`mlx_vlm.tools.base`.
    """
    called_tools = []
    errors = []
    remaining = model_output

    if tool_module.tool_call_start in model_output:
        if tool_module.tool_call_end == "":
            pattern = re.compile(
                f"{re.escape(tool_module.tool_call_start)}.*?(?:\n|$)", re.DOTALL
            )
        else:
            pattern = re.compile(
                f"{re.escape(tool_module.tool_call_start)}.*?{re.escape(tool_module.tool_call_end)}",
                re.DOTALL,
            )

        matches = re.findall(pattern, model_output)
        if matches:
            remaining = re.sub(pattern, " ", model_output).strip()
            for match in matches:
                call = (
                    match.strip()
                    .removeprefix(tool_module.tool_call_start)
                    .removesuffix(tool_module.tool_call_end)
                )
                try:
                    parsed = tool_module.parse_tool_call(call, tools)
                    parsed_calls = parsed if isinstance(parsed, list) else [parsed]
                except Exception as exc:
                    logger.warning("Invalid tool call %r: %s", call, exc)
                    errors.append(str(exc))
                    continue
                _emit_calls(parsed_calls, called_tools, errors)

        # An unterminated region never becomes an executable call. Ask the
        # parser to distinguish tool regions from other messages that share
        # their delimiters (for example Inkling text and reasoning messages).
        # The one exception is a format whose end marker is a stop token: the
        # model finishes the call by generating that token, and stop tokens
        # are not part of the decoded text.
        if tool_module.tool_call_end and tool_module.tool_call_start in remaining:
            head, _, tail = remaining.rpartition(tool_module.tool_call_start)
            try:
                parsed = tool_module.parse_tool_call(tail, tools)
            except Exception as exc:
                errors.append(str(exc))
            else:
                calls = (
                    (parsed if isinstance(parsed, list) else [parsed]) if parsed else []
                )
                if calls and _ended_by_stop_token(tool_module, calls, finish_reason):
                    _emit_calls(calls, called_tools, errors)
                    remaining = head.strip()
                elif calls:
                    errors.append("Unterminated tool call.")
    return ParseResult(calls=called_tools, remaining_text=remaining, errors=errors)
