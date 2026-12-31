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

from .base import ToolParser
from .types import ParseResult

logger = logging.getLogger("mlx_vlm.server")

_JSON_BODY = re.compile(r"\s*(?:\[\s*)?\{")
_JSON_STRING = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"', re.DOTALL)
_AFTER_STRING = re.compile(r"\s*(?:[:,}\]]|\Z)")


def find_tool_call_end(text: str, marker: str, start: int = 0) -> int:
    """Find an end marker outside strings in a JSON object or array of calls."""
    pos = text.find(marker, start)
    if pos < 0 or marker == "\n" or not _JSON_BODY.match(text, start):
        return pos

    # Scan only when a marker has arrived. Quoted arguments can contain
    # escaped quotes, backslashes and any number of literal end markers.
    while pos >= 0:
        quote = text.find('"', start, pos)
        if quote < 0:
            break
        string = _JSON_STRING.match(text, quote)
        if string is None:
            return -1  # Still inside the argument.
        start = string.end()
        if start > pos:
            # A missing quote must not consume a subsequent valid call.
            # Its opening key quote cannot end the preceding JSON string.
            if not _AFTER_STRING.match(text, start):
                break
            pos = text.find(marker, start)
    return pos


def _split_tool_calls(text: str, start: str, end: str):
    """Collect closed calls and the intervening text in one pass."""
    marker = end or "\n"
    matches, parts = [], []
    offset = 0
    while (begin := text.find(start, offset)) >= 0:
        close = find_tool_call_end(text, marker, begin + len(start))
        if close < 0 and end:
            break
        parts.append(text[offset:begin])
        offset = len(text) if close < 0 else close + len(marker)
        matches.append(text[begin:offset])
    parts.append(text[offset:])
    return matches, parts


def process_tool_calls(
    model_output: str, tool_module: ToolParser, tools
) -> ParseResult:
    """Parse tool calls from model output using the given tool parser module."""
    called_tools = []
    errors = []
    remaining = model_output

    if tool_module.tool_call_start and tool_module.tool_call_start in model_output:
        matches, parts = _split_tool_calls(
            model_output, tool_module.tool_call_start, tool_module.tool_call_end
        )
        if matches:
            remaining = " ".join(parts).strip()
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

        # An unterminated region never becomes an executable call. Ask the
        # parser to distinguish tool regions from other messages that share
        # their delimiters (for example Inkling text and reasoning messages).
        if tool_module.tool_call_end and tool_module.tool_call_start in remaining:
            tail = remaining.rsplit(tool_module.tool_call_start, 1)[1]
            try:
                if tool_module.parse_tool_call(tail, tools):
                    errors.append("Unterminated tool call.")
            except Exception as exc:
                errors.append(str(exc))
    return ParseResult(calls=called_tools, remaining_text=remaining, errors=errors)
