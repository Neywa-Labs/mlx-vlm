"""Videos and sounds stay on the turn of a chat they came with."""

import pytest

from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.server.request_normalization import _chat_message_to_prompt
from mlx_vlm.tools.policy import _with_tool_choice_instruction


def parts(message):
    content = message["content"]
    if isinstance(content, str):
        return content
    return [part.get("video") or part["type"] for part in content]


CLIP = {"type": "video_url", "video_url": {"url": "a.mp4"}}
SECOND_CLIP = {"type": "input_video", "video_url": "b.mp4"}
VOICE = {"type": "input_audio", "input_audio": {"data": "x", "format": "wav"}}
TEXT = {"type": "text", "text": "hi"}


def render(model_type, *contents, **media):
    roles = ("user", "assistant")
    messages = [{"role": "system", "content": "s"}] + [
        {"role": roles[i % 2], "content": content} for i, content in enumerate(contents)
    ]
    config = {"model_type": model_type}
    return [
        parts(message)
        for message in apply_chat_template(
            None, config, messages, return_messages=True, **media
        )
    ]


@pytest.mark.parametrize("model_type", ["qwen3_5", "qwen3_5_moe", "muse_glimmer"])
def test_a_clip_stays_on_the_turn_it_came_with(model_type):
    """Every message got every clip, so a second turn had too many placeholders."""
    turns = [CLIP, TEXT], "red", "more", "ok", [SECOND_CLIP, TEXT]
    assert render(model_type, *turns, video=["a.mp4", "b.mp4"], fps=[1, 2]) == [
        ["text"],
        ["a.mp4", "text"],
        ["text"],
        ["text"],
        ["text"],
        ["b.mp4", "text"],
    ]


def test_a_clip_without_a_marker_goes_to_the_last_user_turn():
    assert render("qwen3_5", "one", "ok", "two", video="a.mp4") == [
        ["text"],
        ["text"],
        ["text"],
        ["a.mp4", "text"],
    ]


def test_a_sound_stays_on_the_turn_it_came_with():
    """It moved to the newest turn, and the cached chat could not be reused."""
    turns = [VOICE, TEXT], "ok", "more", "ok", [VOICE, TEXT]
    kinds = [["audio" in content for content in render("gemma4", *turns, num_audios=2)]]
    assert kinds == [[False, True, False, False, False, True]]
    # This format numbers its sounds across the chat.
    assert render("phi4mm", *turns, num_audios=2) == [
        "s",
        "<|audio_1|>hi",
        "ok",
        "more",
        "ok",
        "<|audio_2|>hi",
    ]


def test_a_marker_without_its_sound_or_clip_adds_nothing():
    turns = [VOICE, VOICE, CLIP, TEXT], "ok", [VOICE, TEXT]
    assert render("gemma4", *turns, num_audios=1)[1].count("audio") == 1
    assert "audio" not in render("gemma4", *turns, num_audios=1)[3]
    assert render("gemma4", *turns)[1] == ["text"]


def test_the_server_keeps_the_turn_of_every_clip_and_sound():
    """The endpoint takes the payloads out of the messages and leaves markers."""
    unusable = {"type": "video_url", "video_url": {"url": ""}}
    turns = [[CLIP, TEXT], [VOICE, TEXT], [unusable, TEXT], [SECOND_CLIP, TEXT]]
    messages = [
        _chat_message_to_prompt({"role": "user", "content": content})
        for content in turns
    ]
    assert messages[2]["content"] == "hi"
    rendered = apply_chat_template(
        None,
        {"model_type": "gemma4"},
        messages,
        return_messages=True,
        num_audios=1,
        video=["a.mp4", "b.mp4"],
    )
    assert [sorted(parts(message)) for message in rendered] == [
        ["a.mp4", "text"],
        ["audio", "text"],
        ["text"],
        ["b.mp4", "text"],
    ]


def test_a_forced_tool_call_is_asked_for_on_the_newest_turn():
    """With a clip that turn is a list, and the text went to an older turn."""
    turns = [{"role": "user", "content": "old"}, {"role": "user", "content": [CLIP]}]
    messages = [_chat_message_to_prompt(turn) for turn in turns]
    old, new = _with_tool_choice_instruction(messages, "Call it.")
    assert old["content"] == "old"
    assert new["content"] == [{"type": "video"}, {"type": "text", "text": "Call it."}]
    assert messages[1]["content"] == [{"type": "video"}]


def test_frame_rates_must_match_the_videos():
    with pytest.raises(ValueError, match="2 fps values for 1 videos"):
        render("qwen3_5", [CLIP, TEXT], video=["a.mp4"], fps=[1, 2])
