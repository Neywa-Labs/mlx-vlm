"""Harmony tool calls (gpt-oss) that end on the <|call|> stop token.

The model finishes a call by generating ``<|call|>``, one of its stop tokens, so
the decoded text ends right after the JSON arguments and never carries the
parser's end marker.
"""

import json
from types import SimpleNamespace

from mlx_vlm.tools.extractor import process_tool_calls
from mlx_vlm.tools.parsers import harmony

_CALL = (
    "<|channel|>analysis<|message|>The user asks for the weather.<|end|>"
    "<|start|>assistant"
    "<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>"
)
_ARGUMENTS = '{\n  "city": "Warsaw"\n}'
_REASONING_ONLY = (
    "<|channel|>analysis<|message|>Just thinking.<|end|>"
    "<|start|>assistant<|channel|>final<|message|>Hello!"
)


def _names(result):
    return [call["function"]["name"] for call in result.calls]


def test_call_ended_by_stop_token_is_executed():
    result = process_tool_calls(_CALL + _ARGUMENTS, harmony, None, finish_reason="stop")

    assert _names(result) == ["get_weather"]
    assert json.loads(result.calls[0]["function"]["arguments"]) == {"city": "Warsaw"}
    assert result.errors == []
    # Only the call is removed; what came before it (here the analysis channel,
    # which the server splits out earlier) is left in place.
    assert result.remaining_text == _CALL.rpartition(harmony.tool_call_start)[0]


def test_call_that_carries_its_end_marker_is_unchanged():
    result = process_tool_calls(
        _CALL + _ARGUMENTS + "<|call|>", harmony, None, finish_reason="stop"
    )

    assert _names(result) == ["get_weather"] and result.errors == []


def test_call_cut_by_the_token_limit_is_rejected_even_with_whole_json():
    result = process_tool_calls(
        _CALL + _ARGUMENTS, harmony, None, finish_reason="length"
    )

    assert result.calls == [] and result.errors == ["Unterminated tool call."]


def test_call_cut_inside_the_json_is_rejected():
    result = process_tool_calls(
        _CALL + _ARGUMENTS[:-4], harmony, None, finish_reason="stop"
    )

    assert result.calls == [] and result.errors == ["Unterminated tool call."]


def test_reasoning_only_has_no_call():
    result = process_tool_calls(_REASONING_ONLY, harmony, None, finish_reason="stop")

    assert result.calls == [] and result.errors == []
    assert result.remaining_text == _REASONING_ONLY


def test_parsers_without_the_flag_keep_rejecting_unterminated_calls():
    parser = SimpleNamespace(
        tool_call_start="<tool_call>",
        tool_call_end="</tool_call>",
        parse_tool_call=lambda call, tools: json.loads(call),
    )

    result = process_tool_calls(
        '<tool_call>{"name": "get_weather", "arguments": {"city": "Warsaw"}}',
        parser,
        None,
        finish_reason="stop",
    )

    assert result.calls == [] and result.errors == ["Unterminated tool call."]
