"""The contract every tool parser satisfies.

Parsers live as modules in :mod:`mlx_vlm.tools.parsers`; each exposes two marker
strings and a ``parse_tool_call`` callable. ``tool_call_end`` is the empty
string for formats whose call ends at a newline rather than a closing marker.
A parser whose end marker is also one of the model's stop tokens (gpt-oss ends
a call with ``<|call|>``) may set ``tool_call_end_is_stop = True``: the server
drops stop tokens from the decoded text, so the extractor then accepts the last
region without its end marker as a finished call when the arguments are whole
JSON and the generation was not cut by the token limit.
The extractor (:mod:`mlx_vlm.tools.extractor`) drives any module shaped like
this; the :class:`ParserSpec` in :mod:`mlx_vlm.tools.registry` maps a chat
template to the module that owns it.
"""

from __future__ import annotations

from typing import Any, List, Optional, Protocol, Union, runtime_checkable


@runtime_checkable
class ToolParser(Protocol):
    tool_call_start: str
    tool_call_end: str

    def parse_tool_call(
        self, text: str, tools: Optional[Any] = None
    ) -> Union[dict, List[dict]]: ...
