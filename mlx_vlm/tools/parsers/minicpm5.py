# Copyright © 2026 Apple Inc.
# Copyright © 2026 MLX Contributors

"""Tool call parser for OpenBMB MiniCPM5."""

import ast
import json
from dataclasses import dataclass
from xml.etree import ElementTree

import regex as re

from ..types import format_tool_call
from .minimax_m2 import _convert_param_value_with_types, _extract_types_from_schema

_START = "<function"
tool_call_start = "<function"
tool_call_end = "</function>"
_CDATA = "<![CDATA["
_CDATA_END = "]]>"
_PARAM_END = "</param>"
_FUNCTION = re.compile(r"""<function\s+name\s*=\s*(['"])([^'"<>]+)\1[^<>]*>""")
_PARAM = re.compile(r"""<param\s+name=['"]([^'"]+)['"][^>]*>""")
_PARAM_BOUNDARY = re.compile(r"<!\[CDATA\[|</param>|<param")
_CDATA_SECTION = re.compile(r"<!\[CDATA\[(.*?)\]\]>", re.DOTALL)
_WHITESPACE = re.compile(r"\s*")


def _schema_properties(schema):
    properties = schema.get("properties")
    if isinstance(properties, dict):
        return properties
    properties = {}
    for keyword in ("anyOf", "oneOf", "allOf"):
        branches = schema.get(keyword)
        if not isinstance(branches, list):
            continue
        for branch in branches:
            if isinstance(branch, dict):
                for name, spec in _schema_properties(branch).items():
                    properties.setdefault(name, spec)
    return properties


def _function_end(text, start, *, final):
    while (close := text.find(tool_call_end, start)) != -1:
        cdata = text.find(_CDATA, start, close)
        if cdata == -1:
            return close
        cdata_end = text.find(_CDATA_END, cdata + len(_CDATA))
        if cdata_end == -1:
            # A later chunk may still close CDATA around this tag.
            return close if final else -1

        start = cdata_end + len(_CDATA_END)
    return -1


def _param_value(body, start):
    """Read plain text and CDATA sections up to the next real parameter tag."""
    pos = start
    while boundary := _PARAM_BOUNDARY.search(body, pos):
        if boundary[0] != _CDATA:
            break
        end = body.find(_CDATA_END, boundary.end())
        if end < 0:
            # Keep the source parser's recovery at end of generation.
            if not body[start : boundary.start()].strip():
                start = boundary.end()
            pos = boundary.end()
        else:
            pos = end + len(_CDATA_END)
    end = boundary.start() if boundary else len(body)
    stop = boundary.end() if boundary and boundary[0] == _PARAM_END else end
    raw = body[start:end].strip()
    if _CDATA in raw or "&" in raw:
        # Decode XML entities only outside CDATA. Tolerate unescaped model text.
        try:
            element = ElementTree.fromstring(f"<v>{raw}</v>")
            if not len(element):
                return element.text or "", stop
        except ElementTree.ParseError:
            raw = _CDATA_SECTION.sub(r"\1", raw)
    return raw, stop


def _convert_value(value, schema):
    if not isinstance(schema, dict) or schema.get("type") == "string":
        return value
    if not isinstance(schema.get("type"), str):
        types = _extract_types_from_schema(schema, infer_containers=True)
        if types == ["string"]:
            return value
        return _convert_param_value_with_types(value, types)
    return _parse_literal(value)


def _parse_literal(value):
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(value)
        except (SyntaxError, ValueError):
            return value


def _parse_arguments(body, properties):
    arguments = {}
    pos = 0
    while pos < len(body):
        pos = _WHITESPACE.match(body, pos).end()
        match = _PARAM.match(body, pos)
        if match is None:
            if not body.startswith("<param", pos):
                break
            end = body.find(_PARAM_END, pos)
            if end == -1:
                break
            pos = end + len(_PARAM_END)
            continue
        name = match[1].strip()
        value, pos = _param_value(body, match.end())
        if name not in arguments and (name in properties or not properties):
            arguments[name] = _convert_value(value, properties.get(name))
    return arguments


@dataclass
class MiniCPM5Delta:
    content: str
    reasoning: str
    calls: list
    thinking_closed: bool


class MiniCPM5Stream:
    """Read XML only outside reasoning, and reasoning delimiters only outside XML."""

    def __init__(self, tools, *, thinking_markers=(), starts_in_thinking=False):
        self.standalone = tools is None
        self.schemas = {}
        for tool in tools or ():
            function = tool.get("function") or {}
            if name := function.get("name"):
                schema = function.get("parameters")
                self.schemas[name] = schema if isinstance(schema, dict) else {}
        self.pending = ""
        self.call_count = 0
        self.in_thinking = starts_in_thinking
        self.open_markers = {start for start, _ in thinking_markers}
        self.close_markers = {end for _, end in thinking_markers}
        self.markers = {}
        for thinking, markers in (
            (False, [*self.open_markers, _START]),
            (True, [*self.close_markers, *self.open_markers]),
        ):
            self.markers[thinking] = re.compile(
                "|".join(map(re.escape, sorted(markers, key=len, reverse=True)))
                or r"(?!)"
            )

    def _call(self, name, body):
        try:
            if self.standalone:
                # The registry also supports decoding a complete XML element
                # without a request schema. Keep its strict standalone contract.
                arguments = {}
                for param in ElementTree.fromstring(f"<args>{body}</args>"):
                    key = param.get("name")
                    if (
                        param.tag != "param"
                        or not key
                        or key in arguments
                        or len(param)
                    ):
                        return None
                    arguments[key] = _parse_literal(param.text or "")
            else:
                schema = self.schemas.get(name)
                if schema is None:
                    return None
                arguments = _parse_arguments(body, _schema_properties(schema))
                if not set(schema.get("required") or ()).issubset(arguments):
                    return None
            call = format_tool_call(
                name,
                json.dumps(arguments, ensure_ascii=False, allow_nan=False),
                self.call_count,
            )
        except (ElementTree.ParseError, TypeError, ValueError, OverflowError):
            return None
        self.call_count += 1
        return call

    def feed(self, text, last=False, *, content_limit=None):
        text = self.pending + (text or "")
        self.pending = ""
        content, reasoning, calls = [], [], []
        closed = False
        pos = 0
        while pos < len(text):
            output = reasoning if self.in_thinking else content
            match = self.markers[self.in_thinking].search(text, pos, partial=not last)
            if match is None:
                output.append(text[pos:])
                break
            output.append(text[pos : match.start()])
            if match.partial:
                self.pending = text[match.start() :]
                break
            pos = match.end()
            marker = match[0]
            if marker in self.close_markers:
                self.in_thinking = False
                closed = True
                continue
            if marker in self.open_markers:
                self.in_thinking = True
                continue
            opening = _FUNCTION.match(text, match.start(), partial=not last)
            if opening is None:
                content.append(marker)
                continue
            close = (
                -1
                if opening.partial
                else _function_end(text, opening.end(), final=last)
            )
            if close == -1:
                if last:
                    content.append(text[match.start() :])
                else:
                    self.pending = text[match.start() :]
                break
            pos = close + len(tool_call_end)
            if content_limit is not None and sum(map(len, content)) > content_limit:
                # Final replay after an API stop matched in visible text.
                break
            call = self._call(opening[2].strip(), text[opening.end() : close])
            if call is None:
                content.append(text[match.start() : pos])
            else:
                calls.append(call)
                if self.standalone:
                    content.append(" ")
        return MiniCPM5Delta("".join(content), "".join(reasoning), calls, closed)


def parse_tool_call(text: str, tools=None):
    """Decode a single element or the stripped body accepted by the registry."""
    text = text.strip()
    if not text.startswith(tool_call_start):
        text = f"{tool_call_start} {text}{tool_call_end}"
    delta = MiniCPM5Stream(tools).feed(text, last=True)
    if len(delta.calls) != 1 or delta.content.strip():
        raise ValueError("Invalid MiniCPM5 function call.")
    function = delta.calls[0]["function"]
    return {"name": function["name"], "arguments": json.loads(function["arguments"])}
