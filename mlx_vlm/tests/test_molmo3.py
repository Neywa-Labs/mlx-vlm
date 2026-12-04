from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from mlx_vlm.models.molmo3 import Model, ModelConfig
from mlx_vlm.models.molmo3.grounding import diffuse_mask
from mlx_vlm.models.molmo3.molmo3 import bidirectional_mask
from mlx_vlm.models.molmo3.processing_molmo3 import (
    Molmo3Processor,
    mask_to_rle,
    preprocess_video,
    resize,
    rle_to_mask,
)


def tiny_config():
    config = dict(
        text_config=dict(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=256,
            eos_token_id=2,
            pad_token_id=0,
        ),
        vision_config=dict(
            hidden_size=12,
            intermediate_size=24,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=6,
            image_size=[28, 28],
            patch_size=14,
        ),
        adapter_config=dict(
            hidden_size=12,
            intermediate_size=128,
            text_hidden_size=64,
            num_attention_heads=2,
            head_dim=6,
            vision_feature_layer=[0, 1],
        ),
        point_query_dims=[16, 16, 4],
        subpatch_hidden_size=16,
    )
    names = [
        "image_start_token_id",
        "image_end_token_id",
        "image_patch_id",
        "image_col_id",
        "low_res_image_start_token_id",
        "image_low_res_id",
        "frame_start_token_id",
        "frame_end_token_id",
        "point_patch_id",
        "point_subpatch_id",
        "point_loc_id",
        "seg_mask_id",
        "center_patch_id",
        "corresponding_patch_id",
    ]
    config.update({name: 130 + i for i, name in enumerate(names)})
    return ModelConfig.from_dict(config)


def visual_inputs(c):
    return dict(
        input_ids=mx.array(
            [
                [
                    1,
                    c.low_res_image_start_token_id,
                    c.image_low_res_id,
                    c.image_start_token_id,
                    c.image_patch_id,
                    c.image_end_token_id,
                    2,
                ]
            ]
        ),
        pixel_values=mx.full((1, 1, 4, 588), 128, dtype=mx.uint8),
        token_pooling=mx.array([[[0, 1, 2, 3], [0, 1, 2, 3]]]),
        patch_pos_ids=mx.array(np.stack(np.indices((1, 2, 2)), -1).reshape(1, 1, 4, 3)),
    )


def test_image_attention_does_not_cross_text_or_frame_boundaries():
    c = tiny_config()
    ids = mx.array(
        [
            [
                1,
                c.image_start_token_id,
                c.image_patch_id,
                c.image_end_token_id,
                2,
                c.frame_start_token_id,
                c.image_patch_id,
                c.frame_start_token_id,
                c.image_patch_id,
                3,
            ]
        ]
    )
    mask = np.array(bidirectional_mask(ids, c))[0, 0]
    assert mask[1, 3] and mask[2, 3]
    assert not mask[0, 1] and not mask[1, 6]
    assert mask[5, 6] and not mask[6, 8]
    assert mask[7, 8] and not mask[8, 9]


def test_cached_decode_and_left_padding():
    mx.random.seed(7)
    model = Model(tiny_config())
    model.eval()
    ids = mx.array([[1, 5, 6, 7]])
    full = model(ids).logits
    cache = model.make_cache()
    model(ids[:, :3], cache=cache)
    decoded = model(ids[:, 3:], cache=cache).logits
    np.testing.assert_allclose(
        np.array(decoded[:, -1]), np.array(full[:, -1]), atol=2e-5, rtol=2e-5
    )
    padded = mx.array([[0, 0, 1, 5, 6]])
    cache = model.make_cache()
    model(padded, mask=mx.array([[0, 0, 1, 1, 1]]), cache=cache)
    decoded = model(mx.array([[7]]), cache=cache).logits
    np.testing.assert_allclose(
        np.array(decoded[:, -1]), np.array(full[:, -1]), atol=2e-5, rtol=2e-5
    )


def test_grounding_is_per_cache_and_reset_for_text():
    c = tiny_config()
    model = Model(c)
    a, b = model.make_cache(), model.make_cache()
    first = model(**visual_inputs(c), cache=a)
    assert np.isfinite(np.array(first.logits)).all()
    assert len(model.grounding(a)) == 1 and model.grounding(b) == []
    state = a[0]._molmo3_grounding
    state.patch_resolved[0] = True
    state.prev_token[0] = c.point_patch_id
    model(mx.array([[c.point_subpatch_id]]), cache=a)
    model(mx.array([[c.point_loc_id]]), cache=a)
    assert len(model.grounding(a)[0].point_ids) == 1
    assert model.grounding(b) == []
    model(mx.array([[1, 2, 3]]), cache=b)
    assert model.grounding(b) == []


def test_grounding_requires_image_and_matching_ids():
    c = tiny_config()
    model = Model(c)
    with pytest.raises(ValueError, match="requires images"):
        model(mx.array([[1, c.point_patch_id, c.point_subpatch_id, c.point_loc_id]]))
    inputs = visual_inputs(c)
    inputs["input_ids"] = mx.concatenate(
        [
            inputs["input_ids"],
            mx.array([[c.point_patch_id, c.point_subpatch_id, c.point_loc_id, 1]]),
        ],
        -1,
    )
    with pytest.raises(ValueError, match="matching input_point_ids"):
        model(**inputs)
    inputs["input_point_ids"] = mx.array([[[1, 0, 0]]])
    assert np.isfinite(np.array(model(**inputs).logits)).all()


def test_source_convolution_layout_is_idempotent():
    weights = {
        "model.subpatch_conv.proj.weight": mx.arange(16 * 24)
        .reshape(16, 24, 1, 1)
        .astype(mx.float32),
        "model.vit.transformer.resblocks.0.attention.wq.weight": mx.ones((12, 12)),
    }
    mapped = Model.sanitize(weights)
    assert mapped["model.subpatch_conv.proj.weight"].shape == (16, 1, 1, 24)
    assert "model.vit.resblocks.0.attention.wq.weight" in mapped
    for k, v in Model.sanitize(mapped).items():
        np.testing.assert_array_equal(np.array(v), np.array(mapped[k]))


@pytest.mark.parametrize(
    "bits,group,mode",
    [
        (4, 64, "affine"),
        (5, 64, "affine"),
        (6, 64, "affine"),
        (8, 64, "affine"),
        (4, 32, "mxfp4"),
        (4, 16, "nvfp4"),
        (8, 32, "mxfp8"),
    ],
)
def test_quantization_preserves_spatial_heads_and_reloads(bits, group, mode):
    model = Model(tiny_config())
    predicate = lambda path, module: hasattr(
        module, "to_quantized"
    ) and model.quant_predicate(path, module)
    nn.quantize(
        model, group_size=group, bits=bits, mode=mode, class_predicate=predicate
    )
    assert isinstance(model.lm_head, nn.QuantizedLinear)
    assert isinstance(model.model.transformer.blocks[0].att_proj, nn.QuantizedLinear)
    assert isinstance(model.model.patch_q, nn.Linear)
    assert isinstance(model.model.vit.patch_embedding, nn.Linear)
    assert model.model.transformer.wte.embedding.dtype == mx.float32
    restored = Model(tiny_config())
    nn.quantize(
        restored, group_size=group, bits=bits, mode=mode, class_predicate=predicate
    )
    restored.load_weights(tree_flatten(model.parameters()), strict=True)
    output = model(mx.array([[1, 2, 3]])).logits
    np.testing.assert_array_equal(
        np.array(restored(mx.array([[1, 2, 3]])).logits), np.array(output)
    )
    assert output.shape == (1, 3, 256) and np.isfinite(np.array(output)).all()


def test_mask_diffusion_preserves_constant_field():
    mask = mx.full((2, 1, 5, 6), 0.25)
    weights = mx.random.normal((2, 8, 5, 6))
    np.testing.assert_array_equal(
        np.array(diffuse_mask(mask, weights, 3)), np.array(mask)
    )


@pytest.mark.parametrize("value", [False, True])
def test_mask_rle_round_trip(value):
    mask = np.full((13, 19), value)
    mask[2:7, 4:9] = not value
    np.testing.assert_array_equal(rle_to_mask(mask_to_rle(mask)), mask)


def test_uint8_resize_uses_bilinear_rounding():
    pixels = np.array(
        [[[0, 20, 40], [100, 120, 140]], [[200, 220, 240], [240, 250, 254]]], np.uint8
    )
    out = resize(pixels, (1, 1))
    np.testing.assert_array_equal(
        out, np.round(pixels.astype(float).mean((0, 1))).astype(np.uint8)[None, None]
    )
    np.testing.assert_array_equal(
        resize(np.stack([pixels, pixels]), (1, 1)), np.repeat(out[None], 2, 0)
    )


def test_video_uses_independent_patch_indices_and_timestamps():
    video = {"frames": np.zeros((2, 28, 42, 3), np.uint8), "timestamps": [0.25, 1.25]}
    result = preprocess_video(video)
    assert result["pixels"].shape == (2, 729, 588)
    assert "0.2 " in result["tokens"] and "1.2 " in result["tokens"]
    pool = result["token_pooling"]
    assert pool.shape == (162, 9)
    np.testing.assert_array_equal(pool[81:], pool[:81] + 729)
    assert np.all(result["patch_pos_ids"][1, :, 0] == 1)


def test_native_processor_save_reload_and_metadata(tmp_path):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(models.WordLevel({"<unk>": 0, "<pad>": 1}, unk_token="<unk>"))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="<unk>", pad_token="<pad>"
    )
    processor = Molmo3Processor(tokenizer, max_crops=2, max_frames=4, max_fps=1)
    processor.save_pretrained(tmp_path)
    loaded = Molmo3Processor.from_pretrained(tmp_path, trust_remote_code=False)
    assert (loaded.max_crops, loaded.max_frames, loaded.max_fps) == (2, 4, 1)
    video = np.zeros((2, 3, 28, 42), np.uint8)
    meta = SimpleNamespace(timestamps=[0.0, 0.5])
    data = loaded("<|video|> describe", videos=[video], video_metadata=[meta])
    assert data["pixel_values"].shape == (1, 2, 729, 588)
    assert isinstance(data["input_ids"], mx.array)


def test_reused_prefix_cache_is_rejected():
    model = Model(tiny_config())
    cache = model.make_cache()
    model(mx.array([[1, 2]]), cache=cache)
    embeddings = model.get_input_embeddings(mx.array([[3, 4]]))
    with pytest.raises(ValueError, match="prefix-cache reuse"):
        model(mx.array([[3, 4]]), inputs_embeds=embeddings.inputs_embeds, cache=cache)
