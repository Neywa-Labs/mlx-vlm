"""Parse ATEM tool calls emitted by Muse models."""

import json
import re

# Match the invocation envelope, not the preceding reasoning turn. Server
# reasoning isolation must be able to remove that turn before parsing calls.
tool_call_start = "<atem:function_calls>"
tool_call_end = "</atem:function_calls>"

_INVOKE_PATTERN = re.compile(
    r'<atem:invoke\b[^>]*?\bname="(?P<name>[^"]+)">(?P<body>.*?)' r"</atem:invoke>",
    re.DOTALL,
)
_PARAMETER_PATTERN = re.compile(
    r'<atem:parameter\b[^>]*?\bname="(?P<name>[^"]+)"[^>]*?>'
    r"(?P<value>.*?)</atem:parameter>",
    re.DOTALL,
)


_JSON_TYPES = {
    bool: "boolean",
    int: "integer",
    float: "number",
    dict: "object",
    list: "array",
    type(None): "null",
}


def _argument_properties(name, tools):
    for tool in tools or []:
        function = tool.get("function") or {}
        if function.get("name") == name:
            return (function.get("parameters") or {}).get("properties") or {}
    return {}


def _schema_types(schema):
    """Collect the JSON types a parameter schema declares, if any."""
    if not isinstance(schema, dict):
        return set()
    declared = schema.get("type") or []
    types = {declared} if isinstance(declared, str) else set(declared)
    for key in ("anyOf", "oneOf"):
        for option in schema.get(key) or []:
            types |= _schema_types(option)
    if "number" in types:
        types.add("integer")
    return types


def _parse_value(value: str, schema=None):
    """Parse JSON values while preserving ATEM's unquoted string form.

    Strings are written as is, so text such as ``94107`` or ``{"a": 1}`` stays
    a string unless the schema also declares the type it decodes to.
    """
    try:
        parsed = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return value
    types = _schema_types(schema)
    if "string" in types and _JSON_TYPES.get(type(parsed)) not in types:
        return value
    return parsed


def parse_tool_call(text: str, tools=None):
    """Return one or more ATEM invocations in the common parser shape."""
    calls = []
    for invoke in _INVOKE_PATTERN.finditer(text):
        name = invoke.group("name")
        properties = _argument_properties(name, tools)
        arguments = {
            parameter.group("name"): _parse_value(
                parameter.group("value"), properties.get(parameter.group("name"))
            )
            for parameter in _PARAMETER_PATTERN.finditer(invoke.group("body"))
        }
        calls.append({"name": name, "arguments": arguments})

    if not calls:
        raise ValueError("No ATEM function invocation found.")
    return calls[0] if len(calls) == 1 else calls
