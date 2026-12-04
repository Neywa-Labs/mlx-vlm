"""Extract structured tool calls from a model's text output.

Format-agnostic: given the parser module selected for the model (see
:mod:`mlx_vlm.tools.registry`), it slices the text between the parser's markers,
delegates per-format decoding to ``parse_tool_call``, and emits OpenAI-shaped
calls.
"""

import json
import logging
import re

from .base import ToolParser
from .parsers import minicpm5
from .types import ParseResult, format_tool_call

logger = logging.getLogger("mlx_vlm.server")


def process_tool_calls(
    model_output: str, tool_module: ToolParser, tools
) -> ParseResult:
    """Parse tool calls from model output using the given tool parser module."""
    if tool_module is minicpm5:
        delta = minicpm5.MiniCPM5Stream(tools).feed(model_output, last=True)
        remaining = (
            delta.content.strip() if tools is None and delta.calls else delta.content
        )
        return ParseResult(delta.calls, remaining)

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
                for tool_call in parsed_calls:
                    try:
                        args = tool_call["arguments"]
                        called_tools.append(
                            format_tool_call(
                                tool_call["name"].strip(),
                                (
                                    args
                                    if isinstance(args, str)
                                    else json.dumps(args, ensure_ascii=False)
                                ),
                                len(called_tools),
                            )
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
