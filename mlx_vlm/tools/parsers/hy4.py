"""Parse HunYuan 4 / HY4.1-Flash tool calls.

HY4.1-Flash emits tool calls wrapped in ``<tool_calls:opensource>``::

    <tool_calls:opensource>
    <tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource><arg_key:opensource>days</arg_key:opensource><arg_value:opensource>3</arg_value:opensource></tool_call:opensource>
    </tool_calls:opensource>
"""

import ast
import json
from typing import Any, List, Optional, Union

import regex as re

tool_call_start = "<tool_calls:opensource>"
tool_call_end = "</tool_calls:opensource>"

_TOOL_CALL_RE = re.compile(
    r"<tool_call:opensource>(.*?)</tool_call:opensource>",
    re.DOTALL,
)
_FUNC_NAME_RE = re.compile(r"^(.*?)<arg_key:opensource>", re.DOTALL)
_ARG_RE = re.compile(
    r"<arg_key:opensource>(.*?)</arg_key:opensource>"
    r"(?:\\n|\s)*"
    r"<arg_value:opensource>(.*?)</arg_value:opensource>",
    re.DOTALL,
)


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


def _deserialize(value: str) -> Any:
    try:
        return json.loads(value)
    except Exception:
        pass
    try:
        return ast.literal_eval(value)
    except Exception:
        pass
    return value


def _parse_single_call(body: str, tools: Optional[List[Any]]) -> dict:
    match = _FUNC_NAME_RE.search(body)
    if match:
        func_name = match.group(1).strip()
    else:
        func_name = body.strip()

    if not func_name:
        raise ValueError("Empty HY4 tool call name.")

    string_args = _get_string_arg_names(func_name, tools)
    arguments = {}
    for arg_match in _ARG_RE.finditer(body):
        arg_key = arg_match.group(1).strip()
        arg_val = arg_match.group(2)
        if arg_key not in string_args:
            stripped = arg_val.strip()
            parsed = _deserialize(stripped)
            if parsed is not stripped:
                arg_val = parsed
        arguments[arg_key] = arg_val

    return {"name": func_name, "arguments": arguments}


def parse_tool_call(
    text: str, tools: Optional[List[Any]] = None
) -> Union[dict, List[dict]]:
    """Parse one or more HY4.1-Flash ``<tool_call:opensource>`` blocks."""
    matches = _TOOL_CALL_RE.findall(text)
    if matches:
        calls = [_parse_single_call(body, tools) for body in matches]
        return calls[0] if len(calls) == 1 else calls

    if "<arg_key:opensource>" in text or text.strip():
        return _parse_single_call(text, tools)

    raise ValueError("No HY4 tool call found.")
