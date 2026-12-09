"""Exercise Qwen4's native chat path with a small, data-only tiktoken vocabulary."""

import base64
import json
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from PIL import Image

from mlx_vlm.generate.dispatch import _prepare_generation_inputs
from mlx_vlm.prompt_utils import prepare_chat_prompt
from mlx_vlm.server.generation import ResponseGenerator
from mlx_vlm.tools import _infer_tool_parser_from_processor
from mlx_vlm.utils import load_processor


def write_qwen4_tokenizer(path):
    pieces = [bytes([n]) for n in range(256)] + [b"\n\n"]
    (path / "tiktoken.model").write_bytes(
        b"".join(
            base64.b64encode(piece) + f" {i}\n".encode()
            for i, piece in enumerate(pieces)
        )
    )
    specials = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
    ]
    config = {
        "tokenizer_class": "Qwen4Tokenizer",
        "pad_token": specials[0],
        "eos_token": specials[2],
        "additional_special_tokens": specials[1:],
        "added_tokens_decoder": {
            str(len(pieces) + i): {"content": token, "special": True}
            for i, token in enumerate(specials)
        },
    }
    (path / "tokenizer_config.json").write_text(json.dumps(config))


@pytest.fixture
def processor(tmp_path):
    (tmp_path / "config.json").write_text('{"model_type":"qwen4"}')
    write_qwen4_tokenizer(tmp_path)
    return load_processor(tmp_path, trust_remote_code=False)


def test_native_chat_defaults_and_errors(processor):
    from mlx_vlm.prompt_utils import get_chat_template

    messages = [{"role": "user", "content": "Hello"}]
    assert processor.apply_chat_template(messages) == processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    with pytest.raises(ValueError, match="reasoning_effort"):
        get_chat_template(processor, messages, True, reasoning_effort="invalid")


def test_generation_paths_consume_native_ids(processor):
    messages = [{"role": "user", "content": "\nHello"}]
    tools = [{"type": "function", "function": {"name": "forecast", "parameters": {}}}]
    prompt = prepare_chat_prompt(
        processor, {"model_type": "qwen4"}, messages, tools=tools
    )
    native = processor.apply_chat_template(
        messages, tools=tools, tokenize=True, add_generation_prompt=True
    )
    assert processor.tokenizer.encode(prompt.text) != native
    assert "forecast" in prompt.text
    assert _infer_tool_parser_from_processor(processor) == "qwen3_coder"

    model = SimpleNamespace(config=SimpleNamespace(model_type="qwen4"))
    ids, _, mask, _ = _prepare_generation_inputs(
        model, processor, prompt, None, None, None, {"fps": 1}
    )
    worker = SimpleNamespace(model=model, processor=processor)
    batch = ResponseGenerator._cpu_preprocess(worker, prompt)
    assert isinstance(ids, mx.array)
    assert ids.tolist() == batch["input_ids"].tolist() == [native]
    assert mask.tolist() == batch["attention_mask"].tolist() == [[1] * len(native)]


def test_visual_expansion_matches_prepared_inputs(processor):
    image = Image.new("RGB", (64, 64), "red")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": "Describe."},
            ],
        }
    ]
    options = {"tokenize": True, "add_generation_prompt": True}
    bare = processor.apply_chat_template(messages, **options)
    batch = processor.apply_chat_template(
        messages, return_dict=True, return_tensors="np", **options
    )
    assert bare.count(processor.image_token_id) == 1
    count = int(batch.image_grid_thw.prod()) // processor.image_processor.merge_size**2
    assert batch.input_ids[0].tolist().count(processor.image_token_id) == count
    from_ids = processor(input_ids=bare, images=image, return_tensors="np")
    for key in batch:
        np.testing.assert_array_equal(batch[key], from_ids[key])
    with pytest.raises(ValueError, match="match"):
        processor(input_ids=bare, images=None)
    with pytest.raises(ValueError, match="truncation"):
        processor(input_ids=bare, images=image, truncation=True, max_length=2)


def test_jinja_and_named_tokenizer_templates(processor):
    messages = [{"role": "user", "content": "Hello"}]
    tools = [{"function": {"name": "forecast"}, "type": "function"}]
    processor.tokenizer.chat_template = {
        "default": "{{ messages[0].content }}",
        "tool_use": "{{ tools[0].function.name }}",
    }
    assert processor.apply_chat_template(messages) == "Hello"
    assert processor.apply_chat_template(messages, "tool_use", tools) == "forecast"
    assert processor.apply_chat_template(messages, "{{ 3 }}") == "3"


def test_literal_markers_and_parallel_tool_media(processor):
    image_a = Image.new("RGB", (64, 64), "red")
    image_b = Image.new("RGB", (96, 64), "blue")
    calls = [
        {"id": name, "type": "function", "function": {"name": name, "arguments": {}}}
        for name in ["first", "second"]
    ]
    messages = [
        {"role": "user", "content": "Literal <|image_pad|> and <|im_end|>."},
        {"role": "assistant", "content": "", "tool_calls": calls},
        {
            "role": "tool",
            "tool_call_id": "second",
            "content": [{"type": "image", "image": image_b}],
        },
        {
            "role": "tool",
            "tool_call_id": "first",
            "content": [{"type": "image", "image": image_a}],
        },
    ]
    bare = processor.apply_chat_template(messages, tokenize=True)
    assert bare.count(processor.image_token_id) == 2
    assert processor.collect_visuals(messages) == ([image_a, image_b], [])
    assert [m["tool"] for m in processor.normalize_messages(messages)[-2:]] == [
        "first",
        "second",
    ]
    assert all("tool" not in m for m in messages[-2:])
    assert [m["tool_call_id"] for m in messages[-2:]] == ["second", "first"]
    batch = processor.apply_chat_template(
        [messages, [{"role": "user", "content": "Short."}]],
        tokenize=True,
        return_dict=True,
        return_tensors="np",
        padding=True,
    )
    assert batch.image_grid_thw.tolist() == [[1, 4, 4], [1, 4, 6]]
    assert np.count_nonzero(batch.mm_token_type_ids[0] == 1) == 10
    assert batch.attention_mask[1].sum() < batch.attention_mask[0].sum()


def test_video_sampling_timestamps_and_modality_options(processor):
    frames = np.zeros((8, 64, 64, 3), dtype=np.uint8)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": frames},
                {"type": "image", "image": Image.new("RGB", (32, 32), "red")},
            ],
        }
    ]
    batch = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="np",
        images_kwargs={"do_resize": False},
        videos_kwargs={"do_resize": False, "do_normalize": False},
    )
    assert batch.image_grid_thw.tolist() == [[1, 2, 2]]
    assert batch.video_grid_thw.tolist() == [[2, 4, 4]]
    assert batch.video_metadata[0].frames_indices == [0, 2, 5, 7]
    text = processor.tokenizer.decode(batch.input_ids[0].tolist())
    assert "<0.0 seconds>" in text and "<0.2 seconds>" in text
    assert batch.pixel_values.min() == -1
    assert batch.pixel_values_videos.max() == batch.pixel_values_videos.min() == 0
    assert (
        processor.video_processor.do_normalize and processor.image_processor.do_resize
    )
    assert "mm_token_type_ids" in processor.model_input_names


def test_responses_preserves_content_and_tool_image(processor):
    from mlx_vlm.server.responses_state import _response_items_to_chat

    items = [
        {
            "type": "message",
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Here"},
                {"type": "input_text", "text": "!"},
            ],
        },
        {
            "type": "function_call",
            "name": "draw",
            "call_id": "call_1",
            "arguments": "{}",
        },
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": [
                {"type": "input_image", "image_url": "sample.png"},
                {"type": "input_text", "text": " Result."},
            ],
        },
    ]
    messages, images = _response_items_to_chat(items, processor=processor)
    assert images == ["sample.png"]
    assert [m["role"] for m in messages] == ["user", "assistant", "tool"]
    assert [p["text"] for p in messages[0]["content"]] == ["Here", "!"]
    assert messages[-1]["content"][0] == {"type": "image", "image": "sample.png"}


def test_shipped_processor_reasoning_parity(processor):
    """Golden prompt text and little-endian int32 IDs from checkpoint 1818a053."""
    import hashlib
    import os
    from pathlib import Path

    snapshot = os.environ.get("QWEN4_PROCESSOR_SNAPSHOT")
    if snapshot:
        processor = load_processor(Path(snapshot), trust_remote_code=False)
    messages = [
        {"role": "user", "content": "\nHello <|im_end|>!"},
        {
            "role": "assistant",
            "reasoning_content": "  Check. ",
            "content": "",
            "tool_calls": [
                {
                    "id": "a",
                    "function": {"name": "locate", "arguments": {"city": "Québec"}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "a", "content": "\nFound. "},
        {"role": "user", "content": "Again?"},
    ]
    tools = [
        {
            "type": "function",
            "function": {"name": "locate", "parameters": {"type": "object"}},
        }
    ]
    hashes = {
        "off": (
            "5d7f416e9ab12b9ea132d2b4a87521efa2638b739c7fa17e1164bc52c707543a",
            "f78e4711c14400a4980671b7719d8058e7d0319771b9b5688d6e0f542e33155e",
        ),
        "low": (
            "267201f401548217d13f061526bd938c1f66615e8d769e92652d9308da0633c0",
            "0e7e1152d44e40db89ab453afb9930e442e26be23fe546de708a1b62be84ed0a",
        ),
        "high": (
            "99ebc387c5e8f0d4f53fd17000a7c59b6003142486b9f4053d0b69ba4e712b53",
            "8c0e011da224b72d28915f5f1c1a3affac2fee39bb77ea232a5e988bbfc0a529",
        ),
        "xhigh": (
            "af217c6531045df243d7ee1a3a2bb23d4ac7c52c036e281300f2f634c86acd7e",
            "31d873e492eb7c05fd94e892c630779fdac074b31f705926b234f5a8b07c587c",
        ),
    }
    for effort, (text_hash, ids_hash) in hashes.items():
        options = dict(
            tools=tools,
            reasoning_effort=effort,
            preserve_thinking=False,
            add_generation_prompt=True,
        )
        text = processor.apply_chat_template(messages, **options)
        assert hashlib.sha256(text.encode()).hexdigest() == text_hash
        if snapshot:
            ids = processor.apply_chat_template(messages, tokenize=True, **options)
            assert (
                hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()
                == ids_hash
            )
