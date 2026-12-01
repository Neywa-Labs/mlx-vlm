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
_PARAM = re.compile(r"""<param\s+name\s*=\s*(['"])([^'"]+)\1[^>]*>""")
_PARAM_BOUNDARY = re.compile(r"<!\[CDATA\[|</param>|<param")
_CDATA_SECTION = re.compile(r"<!\[CDATA\[(.*?)\]\]>", re.DOTALL)
_WHITESPACE = re.compile(r"\s*")


def _schema_properties(schema):
    properties = dict(schema.get("properties") or {})
    for keyword in ("anyOf", "oneOf", "allOf"):
        branches = schema.get(keyword)
        if not isinstance(branches, list):
            continue
        for branch in branches:
            if isinstance(branch, dict):
                for name, spec in _schema_properties(branch).items():
                    properties.setdefault(name, spec)
    return properties


def _has_required_arguments(schema, arguments):
    return set(schema.get("required") or ()).issubset(arguments) and all(
        _has_required_arguments(branch, arguments)
        for branch in schema.get("allOf", ())
        if isinstance(branch, dict)
    )


def _function_end(text, start):
    while (close := text.find(tool_call_end, start)) != -1:
        cdata = text.find(_CDATA, start, close)
        if cdata == -1:
            return close
        cdata_end = text.find(_CDATA_END, cdata + len(_CDATA))
        if cdata_end == -1:
            return -1

        start = cdata_end + len(_CDATA_END)
    return -1


def _param_value(body, start):
    """Read plain text and CDATA sections up to the next real parameter tag."""
    pos = start
    while boundary := _PARAM_BOUNDARY.search(body, pos):
        if boundary[0] != _CDATA:
            break
        pos = body.index(_CDATA_END, boundary.end()) + len(_CDATA_END)
    end = boundary.start() if boundary else len(body)
    stop = boundary.end() if boundary and boundary[0] == _PARAM_END else end
    raw = body[start:end]
    if _CDATA in raw:
        # Models sometimes put a formatting newline outside the CDATA section.
        raw = raw.strip()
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
        if "object" in types or "array" in types:
            literal = _parse_literal(value)
            if ("object" in types and isinstance(literal, dict)) or (
                "array" in types and isinstance(literal, list)
            ):
                return literal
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


def _parse_arguments(body, schema):
    properties = _schema_properties(schema)
    additional = schema.get("additionalProperties", True)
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
        name = match[2].strip()
        value, pos = _param_value(body, match.end())
        spec = properties.get(name, additional)
        if name not in arguments and spec is not False:
            arguments[name] = (
                _parse_literal(value) if spec is True else _convert_value(value, spec)
            )
    return arguments


@dataclass
class MiniCPM5Delta:
    parts: list[tuple[str, str | dict]]
    thinking_closed: bool

    @property
    def content(self):
        return "".join(value for kind, value in self.parts if kind == "content")

    @property
    def reasoning(self):
        return "".join(value for kind, value in self.parts if kind == "reasoning")

    @property
    def calls(self):
        return [value for kind, value in self.parts if kind == "call"]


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
                arguments = _parse_arguments(body, schema)
                if not _has_required_arguments(schema, arguments):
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
        parts = []
        visible_length = 0

        def append_text(kind, value):
            nonlocal visible_length
            if value:
                parts.append((kind, value))
                if kind == "content":
                    visible_length += len(value)

        closed = False
        pos = 0
        while pos < len(text):
            kind = "reasoning" if self.in_thinking else "content"
            match = self.markers[self.in_thinking].search(text, pos, partial=not last)
            if match is None:
                append_text(kind, text[pos:])
                break
            append_text(kind, text[pos : match.start()])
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
                append_text("content", marker)
                continue
            close = -1 if opening.partial else _function_end(text, opening.end())
            if close == -1:
                if last:
                    append_text("content", text[match.start() :])
                else:
                    self.pending = text[match.start() :]
                break
            pos = close + len(tool_call_end)
            if content_limit is not None and visible_length > content_limit:
                # Final replay after an API stop matched in visible text.
                break
            call = self._call(opening[2].strip(), text[opening.end() : close])
            if call is None:
                append_text("content", text[match.start() : pos])
            else:
                parts.append(("call", call))
                if self.standalone:
                    append_text("content", " ")
        return MiniCPM5Delta(parts, closed)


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
