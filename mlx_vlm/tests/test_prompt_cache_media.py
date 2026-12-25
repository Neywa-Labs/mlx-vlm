"""A cached chat is reused only while its images, audio and video are the same.

Two images of one size give the same placeholder ids, so token ids cannot tell them apart.
"""

import contextlib

import mlx.core as mx
import numpy as np
import pytest

from mlx_vlm.generate import PromptCacheState
from mlx_vlm.generate import dispatch as dispatch_module
from mlx_vlm.tests.test_generate import mock_processor  # noqa: F401
from mlx_vlm.tests.test_models import build_config, model_case

START, IMAGE, TEXT = 27, 29, 5


@pytest.fixture(autouse=True)
def _no_wired_limit(monkeypatch):
    monkeypatch.setattr(
        dispatch_module, "wired_limit", lambda *args: contextlib.nullcontext()
    )


def generate(model, processor, ids, state=None, **media):
    return list(
        dispatch_module.stream_generate(
            model,
            processor,
            prompt="",
            max_tokens=1,
            temperature=0,
            input_ids=mx.array([ids]),
            prompt_cache_state=state,
            **media,
        )
    )[-1]


@pytest.fixture(scope="module")
def vision():
    from mlx_vlm.models import qwen2_5_vl

    case = model_case("TestGetInputEmbeddings.qwen2_5_vl_input_embeddings")
    config = build_config(qwen2_5_vl, case["config"])
    config.vision_start_token_id, config.image_token_id = START, IMAGE
    config.vision_config.window_size = 56
    return qwen2_5_vl.Model(config)


def picture(seed):
    return dict(
        pixel_values=mx.random.normal((4, 1176), key=mx.random.key(seed)),
        image_grid_thw=mx.array([[1, 2, 2]]),
    )


def chat(last):
    """One picture, then text; only the last id differs between two turns."""
    return [START, IMAGE] + [TEXT] * 17 + [last]


def test_an_image_of_the_same_size_is_not_taken_from_the_cache(vision, mock_processor):
    state = PromptCacheState()
    generate(vision, mock_processor, chat(6), state, **picture(1))
    swapped = generate(vision, mock_processor, chat(7), state, **picture(2))
    fresh = generate(vision, mock_processor, chat(7), **picture(2))
    assert swapped.cached_tokens == 0
    assert mx.array_equal(swapped.logprobs, fresh.logprobs)

    # The cache now describes the second picture: it serves that one, not the first.
    assert (
        generate(vision, mock_processor, chat(8), state, **picture(2)).cached_tokens
        == 19
    )
    back = generate(vision, mock_processor, chat(9), state, **picture(1))
    assert back.cached_tokens == 0
    assert mx.array_equal(
        back.logprobs, generate(vision, mock_processor, chat(9), **picture(1)).logprobs
    )


def test_the_same_image_is_still_reused(vision, mock_processor):
    state = PromptCacheState()
    generate(vision, mock_processor, chat(6), state, **picture(1))
    again = generate(vision, mock_processor, chat(7), state, **picture(1))
    assert again.cached_tokens == 19


def test_text_before_and_after_a_picture_chat(vision, mock_processor):
    state = PromptCacheState()
    text = [TEXT] * 12
    generate(vision, mock_processor, text + [6], state)
    assert generate(vision, mock_processor, text + [7], state).cached_tokens == 12
    generate(vision, mock_processor, chat(6), state, **picture(1))
    # A text chat does not inherit the picture, and has its own reuse again.
    assert generate(vision, mock_processor, text + [8], state).cached_tokens == 0
    assert generate(vision, mock_processor, text + [9], state).cached_tokens == 12


def test_audio_of_the_same_length_is_not_taken_from_the_cache(mock_processor):
    from mlx_vlm.models import inkling

    config = build_config(inkling, model_case("inkling")["config"])
    config.audio_token_id = 51
    model = inkling.Model(config)

    def sound(value):
        shape = (1, 3, config.audio_config.n_mel_bins)
        return dict(
            audio_input_ids=mx.full(shape, value, mx.int32),
            audio_input_ids_mask=mx.array([[True, True, False]]),
        )

    def follow_up(value):
        state = PromptCacheState()
        generate(model, mock_processor, [1, 51, 51, 2, 3], state, **sound(0))
        ids = state.token_ids + [12]
        turn = generate(model, mock_processor, ids, state, **sound(value))
        fresh = generate(model, mock_processor, ids, **sound(value))
        return turn, fresh, len(ids) - 1

    same, _, prefix = follow_up(0)
    assert same.cached_tokens == prefix
    swapped, fresh, _ = follow_up(1)
    assert swapped.cached_tokens == 0
    assert mx.array_equal(swapped.logprobs, fresh.logprobs)


@pytest.mark.parametrize(
    "name, sizes",
    [
        ("input_audio_embeds", {"audio_embed_sizes": mx.array([2])}),
        ("cached_image_features", {}),  # some models take features without pixels
        ("cached_image_features", {"image_grid_thw": mx.array([[1, 2, 2]])}),
        ("pixel_values_videos", {"video_grid_thw": mx.array([[1, 2, 2]])}),
        ("audio_codes", {}),
    ],
)
def test_every_payload_name_gives_its_content(name, sizes):
    def key(value):
        inputs = {name: mx.full((1, 2, 4), value), **sizes}
        return dispatch_module._media_hash(None, inputs, {})

    assert key(1.0) == key(1.0)
    assert None is not key(1.0) != key(2.0)


def test_features_of_the_vision_cache_do_not_change_a_pictures_identity(
    vision, mock_processor
):
    from mlx_vlm.vision_cache import VisionFeatureCache

    # The cache adds the features of a picture it knows, so to some turns only.
    first = picture(1)
    state, seen = PromptCacheState(), VisionFeatureCache()
    generate(vision, mock_processor, chat(6), state, **first)
    seen.put(dispatch_module.processed_image_key(**first), mx.ones((1, 8)))
    turn = generate(
        vision, mock_processor, chat(7), state, image="a", vision_cache=seen, **first
    )
    assert turn.cached_tokens == 19


def test_features_a_caller_supplies_count_beside_other_media():
    def key(value):
        features = {"cached_image_features": mx.full((1, 16), value)}
        video = {"pixel_values_videos": mx.ones((4, 8))}
        return dispatch_module._media_hash(None, {**features, **video}, {})

    assert key(1.0) != key(2.0)


def test_the_mask_of_a_payload_counts_and_metadata_alone_does_not():
    key = dispatch_module._media_hash
    features = {"input_features": mx.ones((1, 8, 4))}
    masks = [{"feature_attention_mask": mx.arange(8)[None] < n} for n in (7, 8)]
    assert key(None, {**features, **masks[0]}, {}) != key(
        None, {**features, **masks[1]}, {}
    )
    # Some follow-ups keep the positions of a cached picture.
    alone = {"image_position_ids": mx.zeros((1, 4, 2)), **masks[0]}
    assert key(None, alone, {}) is None


@pytest.mark.parametrize(
    "name",
    ["spatial_shapes", "tgt_sizes", "grid_thw", "crop_layouts", "tile_fine_mask"],
)
def test_an_array_beside_the_pixels_counts_under_any_name(name):
    # The same patches in another layout are another picture.
    def key(layout):
        inputs = {name: mx.array([layout])}
        return dispatch_module._media_hash(mx.ones((8, 4)), inputs, {})

    assert key([2, 4]) == key([2, 4]) != key([4, 2])


def test_decoded_sound_counts_not_the_name_of_its_file():
    def key(value):  # a recording overwritten in place
        clips = {"sound_clips": [mx.full((16,), value)]}
        return dispatch_module._media_hash(None, clips, {"audio": ["a.wav"]})

    assert key(1.0) == key(1.0) != key(2.0)


def test_an_image_given_as_an_array_is_a_reference():
    key = dispatch_module._media_hash
    image = np.ones((4, 4, 3))
    assert key(None, {}, {"image": image}) != key(None, {}, {"image": 2 * image})
    assert key(None, {}, {"image": [], "audio": None}) is None


def test_inputs_that_grow_with_the_text_do_not_count():
    names = ("images_seq_mask", "token_type_ids", "mm_token_type_ids")

    def key(length):
        text = {name: mx.zeros((1, length), mx.int32) for name in names}
        return dispatch_module._media_hash(mx.ones((8, 4)), text, {})

    assert key(10) == key(12)
    text = {name: mx.zeros((1, 10), mx.int32) for name in names}
    assert dispatch_module._media_hash(None, text, {}) is None


def test_positions_of_a_cached_picture_alone_are_not_media():
    # Both are read only together with pixels.
    names = ("image_masks", "image_input_idx")
    alone = {name: mx.zeros((1, 4), mx.int32) for name in names}
    assert dispatch_module._media_hash(None, alone, {}) is None


def test_features_a_caller_supplies_count_with_a_vision_cache(vision, mock_processor):
    from mlx_vlm.vision_cache import VisionFeatureCache

    def turn(last, value, state):
        features = {"cached_image_features": mx.full((1, 16), value)}
        media = {**picture(1), **features, "vision_cache": VisionFeatureCache()}
        return generate(vision, mock_processor, chat(last), state, **media)

    state = PromptCacheState()
    turn(6, 1.0, state)
    assert turn(7, 1.0, state).cached_tokens == 19
    assert turn(8, 2.0, state).cached_tokens == 0


def test_placeholders_read_without_pixels_do_not_serve_a_picture(
    vision, mock_processor
):
    state = PromptCacheState()
    generate(vision, mock_processor, chat(6), state)
    turn = generate(vision, mock_processor, chat(7), state, **picture(1))
    fresh = generate(vision, mock_processor, chat(7), **picture(1))
    assert turn.cached_tokens == 0
    assert mx.array_equal(turn.logprobs, fresh.logprobs)


def test_a_follow_up_with_only_the_sizes_keeps_the_chat(vision, mock_processor):
    # The sizes set the positions of the cached prefix; the pixels are not needed.
    first = picture(1)
    sizes = {"image_grid_thw": first["image_grid_thw"]}
    state = PromptCacheState()
    generate(vision, mock_processor, chat(6), state, **first)
    turn = generate(vision, mock_processor, chat(7), state, **sizes)
    assert turn.cached_tokens == 19
    swapped = generate(vision, mock_processor, chat(8), state, **picture(2))
    assert swapped.cached_tokens == 0
