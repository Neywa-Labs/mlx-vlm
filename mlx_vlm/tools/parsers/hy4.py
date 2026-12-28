"""Parse HunYuan 4 / HY4.1-Flash tool calls.

HY4.1-Flash emits tool calls wrapped in ``<tool_calls:opensource>``::

    <tool_calls:opensource>
    <tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource><arg_key:opensource>days</arg_key:opensource><arg_value:opensource>3</arg_value:opensource></tool_call:opensource>
    </tool_calls:opensource>
"""

import ast
import json
import math
from typing import Any, List, Optional, Union

import regex as re

tool_call_start = "<tool_calls:opensource>"
tool_call_end = "</tool_calls:opensource>"

_TOOL_CALL_RE = re.compile(
    r"<tool_call:opensource>(.*?)</tool_call:opensource>",
    re.DOTALL,
)
_ANY_TAG_RE = re.compile(r"</?(?:tool_calls|tool_call|arg_key|arg_value):opensource>")
_FUNC_NAME_RE = re.compile(r"^(.*?)<arg_key:opensource>", re.DOTALL)
_ARG_RE = re.compile(
    r"<arg_key:opensource>(.*?)</arg_key:opensource>"
    r"(?:\\n|\s)*"
    r"<arg_value:opensource>(.*?)</arg_value:opensource>",
    re.DOTALL,
)
_SEP_RE = re.compile(r"^(?:\\n|\s)*$")


def _get_string_arg_names(tool_name: str, tools: Optional[List[Any]]) -> set[str]:
    if not tools:
        return set()
    for tool in tools:
        func = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(func, dict) or func.get("name") != tool_name:
            continue
        params = func.get("parameters") or {}
        properties = params.get("properties") or {}
        return {
            name
            for name, schema in properties.items()
            if isinstance(schema, dict) and schema.get("type") == "string"
        }
    return set()


class _NonFiniteNumberError(ValueError):
    pass


def _reject_json_constant(token: str) -> Any:
    raise _NonFiniteNumberError(
        f"Non-finite JSON numeric constant is not allowed: {token!r}."
    )


def _assert_finite_numbers(value: Any) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise _NonFiniteNumberError(
                f"Non-finite numeric value is not allowed: {value!r}."
            )
        return
    if isinstance(value, list):
        for item in value:
            _assert_finite_numbers(item)
    elif isinstance(value, dict):
        for v in value.values():
            _assert_finite_numbers(v)


def _is_json_compatible(value: Any) -> bool:
    if value is None or isinstance(value, (bool, int, float, str)):
        return True
    if isinstance(value, list):
        return all(_is_json_compatible(item) for item in value)
    if isinstance(value, dict):
        return all(
            isinstance(k, str) and _is_json_compatible(v) for k, v in value.items()
        )
    return False


def _deserialize(value: str) -> Any:
    try:
        parsed = json.loads(value, parse_constant=_reject_json_constant)
    except _NonFiniteNumberError:
        raise
    except Exception:
        parsed = None
        json_ok = False
    else:
        json_ok = True

    if json_ok:
        _assert_finite_numbers(parsed)
        return parsed

    try:
        parsed = ast.literal_eval(value)
    except Exception:
        return value
    if not _is_json_compatible(parsed):
        return value
    _assert_finite_numbers(parsed)
    return parsed


def _parse_single_call(body: str, tools: Optional[List[Any]]) -> dict:
    match = _FUNC_NAME_RE.search(body)
    if match:
        func_name = match.group(1).strip()
        args_text = body[match.end() - len("<arg_key:opensource>") :]
    else:
        func_name = body.strip()
        args_text = ""

    if not func_name or _ANY_TAG_RE.search(func_name):
        raise ValueError("Invalid or empty HY4 tool call name.")

    string_args = _get_string_arg_names(func_name, tools)
    arguments = {}
    if args_text:
        pos = 0
        for arg_match in _ARG_RE.finditer(args_text):
            gap = args_text[pos : arg_match.start()]
            if not _SEP_RE.match(gap):
                raise ValueError(f"Malformed HY4 tool call arguments near {gap!r}.")
            arg_key = arg_match.group(1).strip()
            arg_val = arg_match.group(2)
            if not arg_key or _ANY_TAG_RE.search(arg_key):
                raise ValueError(f"Invalid HY4 tool call argument key: {arg_key!r}.")
            if _ANY_TAG_RE.search(arg_val):
                raise ValueError(
                    f"Malformed HY4 tool call argument value for {arg_key!r}."
                )
            if arg_key in arguments:
                raise ValueError(f"Duplicate HY4 tool call argument key: {arg_key!r}.")
            if arg_key not in string_args:
                stripped = arg_val.strip()
                parsed = _deserialize(stripped)
                if parsed is not stripped:
                    arg_val = parsed
            arguments[arg_key] = arg_val
            pos = arg_match.end()
        trailing = args_text[pos:]
        if pos == 0 or not _SEP_RE.match(trailing):
            raise ValueError(
                f"Malformed or truncated HY4 tool call arguments: {trailing!r}."
            )

    return {"name": func_name, "arguments": arguments}


def parse_tool_call(
    text: str, tools: Optional[List[Any]] = None
) -> Union[dict, List[dict]]:
    """Parse one or more HY4.1-Flash ``<tool_call:opensource>`` blocks."""
    has_call_tag = "<tool_call:opensource>" in text or "</tool_call:opensource>" in text
    if has_call_tag:
        calls = []
        pos = 0
        for match in _TOOL_CALL_RE.finditer(text):
            gap = text[pos : match.start()]
            if gap.strip():
                raise ValueError(f"Unexpected text outside HY4 tool call: {gap!r}.")
            body = match.group(1)
            if "<tool_call:opensource>" in body or "</tool_call:opensource>" in body:
                raise ValueError("Nested or unmatched HY4 tool call tag.")
            calls.append(_parse_single_call(body, tools))
            pos = match.end()
        trailing = text[pos:]
        if not calls or trailing.strip():
            raise ValueError(
                f"Malformed or unmatched HY4 tool call tags: {trailing!r}."
            )
        return calls[0] if len(calls) == 1 else calls

    if "<arg_key:opensource>" in text or text.strip():
        return _parse_single_call(text, tools)

    raise ValueError("No HY4 tool call found.")
