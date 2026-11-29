import copy
import json
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast
from transformers.processing_utils import ProcessorMixin

from mlx_vlm.response_parsing import configure_response_parsing
from mlx_vlm.utils import load_processor


def make_template(separator):
    return {
        "start_anchor": "<assistant>",
        "fields": {
            name: {
                "open": opening,
                "close": "</part>",
                "content": "text",
                "content_args": {"strip": False},
                "repeats": True,
                "join": separator,
            }
            for name, opening in (
                ("reasoning_content", "<thought>"),
                ("content", "<answer>"),
            )
        },
    }


@pytest.fixture
def tokenizer():
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    )


@pytest.mark.parametrize("separator", ["", "\n", " / "])
@pytest.mark.parametrize("chunk_size", [1, 7, 4096])
@pytest.mark.parametrize("prefilled", [False, True])
def test_direct_processor_and_tokenizer_parsing(
    tokenizer, monkeypatch, separator, chunk_size, prefilled
):
    template = make_template(separator)
    original = copy.deepcopy(template)
    tokenizer.response_template = template
    processor = SimpleNamespace(tokenizer=tokenizer)
    monkeypatch.setattr(
        "mlx_vlm.utils.AutoProcessor.from_pretrained", lambda *a, **kw: processor
    )
    assert load_processor("unused", add_detokenizer=False) is processor
    wrapped = tokenizer.parse_response
    configure_response_parsing(tokenizer)
    assert tokenizer.parse_response is wrapped

    text = (
        "<thought>First.</part><thought>Second.</part>"
        "<answer>Hello.</part><answer></part><answer>Again.</part>"
    )
    prefix = "<assistant><thought>" if prefilled else ""
    if prefilled:
        text = text.removeprefix("<thought>")
    expected = {
        "reasoning_content": separator.join(["First.", "Second."]),
        "content": separator.join(["Hello.", "", "Again."]),
    }
    parsed = tokenizer.parse_response(text, prefix=prefix)
    assert all(parsed[key] == value for key, value in expected.items())
    assert ProcessorMixin.parse_response(processor, text, prefix=prefix) == parsed
    assert tokenizer.parse_response([text, text], prefix=[prefix, prefix]) == [
        parsed,
        parsed,
    ]

    parser = tokenizer.get_response_parser(prefix=prefix)
    events = []
    for offset in range(0, len(text), chunk_size):
        events.extend(parser.feed(text[offset : offset + chunk_size]))
    finalized, final_events = parser.finalize()
    events.extend(final_events)
    assert finalized == parsed
    for field, expected_text in expected.items():
        assert (
            "".join(
                event["text"]
                for event in events
                if event["type"] == "region_chunk" and event["field"] == field
            )
            == expected_text
        )
    assert tokenizer.response_template is template
    assert template == original


@pytest.mark.parametrize("legacy", [False, True])
def test_explicit_schema_preserves_tools_and_unjoined_fields(tokenizer, legacy):
    template = make_template(" / ")
    if not legacy:
        for field in template["fields"].values():
            field.pop("join")
    template["fields"]["tool_calls"] = {
        "open": "<tool>",
        "close": "</tool>",
        "content": "json",
        "repeats": True,
    }
    original = copy.deepcopy(template)
    tokenizer.response_template = make_template("WRONG")
    configure_response_parsing(tokenizer)
    tool = {"type": "function", "function": {"name": "count", "arguments": {"n": "7"}}}
    text = "<answer>A</part><answer>B</part><tool>" + json.dumps(tool) + "</tool>"
    tools = [
        {
            "type": "function",
            "function": {
                "name": "count",
                "parameters": {
                    "type": "object",
                    "properties": {"n": {"type": "integer"}},
                },
            },
        }
    ]
    parsed = tokenizer.parse_response(text, template, prefix="", tools=tools)
    assert parsed["content"] == ("A / B" if legacy else ["A", "B"])
    assert parsed["tool_calls"][0]["function"]["arguments"] == {"n": 7}
    parser = tokenizer.get_response_parser(template, prefix="", tools=tools)
    parser.feed(text)
    assert parser.finalize()[0] == parsed
    assert template == original


def test_tokenizer_loader_configures_parsing(tokenizer, monkeypatch, tmp_path):
    from mlx_vlm.tokenizer_utils import load_tokenizer

    tokenizer.response_template = make_template("\n")
    monkeypatch.setattr(
        "mlx_vlm.tokenizer_utils.AutoTokenizer.from_pretrained",
        lambda *a, **kw: tokenizer,
    )
    loaded = load_tokenizer(tmp_path)
    assert (
        loaded.parse_response("<answer>A</part><answer>B</part>", prefix="")["content"]
        == "A\nB"
    )


def test_native_parser_without_template_keeps_its_call_signature():
    tokenizer = SimpleNamespace(
        parse_response=lambda text, *, prefix: {"content": prefix + text},
        get_response_parser=lambda *, prefix: prefix,
    )
    configure_response_parsing(tokenizer)
    assert tokenizer.parse_response("answer", prefix="prefix") == {
        "content": "prefixanswer"
    }
    assert tokenizer.get_response_parser(prefix="prefix") == "prefix"
