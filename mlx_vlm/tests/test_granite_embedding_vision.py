import json
from dataclasses import asdict

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

from mlx_vlm.embedding_loader import load_embedding_model
from mlx_vlm.models.granite_embedding_vision import (
    Model,
    ModelConfig,
    score_multi_vector,
)
from mlx_vlm.models.granite_embedding_vision.processing_granite_embedding_vision import (
    GraniteEmbeddingVisionImageProcessor,
    GraniteEmbeddingVisionProcessor,
    patch_grid,
)
from mlx_vlm.utils import load, load_model


@pytest.fixture
def config():
    return ModelConfig.from_dict(
        {
            "text_config": {
                "vocab_size": 64,
                "hidden_size": 32,
                "intermediate_size": 48,
                "num_hidden_layers": 3,
                "num_attention_heads": 4,
                "local_attention": 4,
            },
            "vision_config": {
                "hidden_size": 32,
                "intermediate_size": 48,
                "num_attention_heads": 4,
                "num_hidden_layers": 2,
                "patch_size": 2,
                "num_patches": 16,
            },
            "qformer_config": {
                "hidden_size": 32,
                "intermediate_size": 48,
                "num_attention_heads": 4,
                "encoder_hidden_size": 32,
                "num_hidden_layers": 1,
                "layer_norm_eps": 1e-12,
            },
            "additional_vocab_size": 8,
            "image_token_id": 71,
            "embedding_dim": 16,
            "projector_pos_embed_grid_size": 4,
        }
    )


@pytest.fixture
def processor():
    vocab = {
        "<pad>": 0,
        "<eos>": 1,
        "<bos>": 2,
        "<unk>": 3,
        "Mars": 4,
        "pages": 5,
        "about": 6,
        "revenue": 7,
        "<image>": 71,
    }
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.post_processor = TemplateProcessing(
        single="<bos> $A <eos>", special_tokens=[("<bos>", 2), ("<eos>", 1)]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
        additional_special_tokens=["<image>"],
    )
    image_processor = GraniteEmbeddingVisionImageProcessor(
        patch_size=2, min_num_patches=16, max_num_patches=64
    )
    return GraniteEmbeddingVisionProcessor(tokenizer, image_processor)


@pytest.mark.parametrize("left", [False, True])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_padding_preserves_both_embedding_heads(config, left, dtype):
    model = Model(config)
    model.set_dtype(dtype)
    model.eval()
    ids = mx.array([[2, 4, 5, 1]])
    single = model(ids)
    short = [0, 0, 2, 4, 5, 1] if left else [2, 4, 5, 1, 0, 0]
    mask = [0, 0, 1, 1, 1, 1] if left else [1, 1, 1, 1, 0, 0]
    batch = model(
        mx.array([short, [2, 9, 8, 7, 6, 1]]), attention_mask=mx.array([mask, [1] * 6])
    )
    valid = slice(2, 6) if left else slice(0, 4)
    tolerance = 0.02 if dtype == mx.bfloat16 else 1e-5
    np.testing.assert_allclose(
        batch.text_embeds[0], single.text_embeds[0], atol=tolerance
    )
    np.testing.assert_allclose(
        batch.token_embeddings[0, valid], single.token_embeddings[0], atol=tolerance
    )
    assert (
        float(mx.max(mx.abs(batch.token_embeddings[0] * (1 - mx.array(mask))[:, None])))
        == 0
    )
    np.testing.assert_allclose(mx.linalg.norm(batch.text_embeds, axis=-1), 1, atol=1e-6)


def test_rectangular_image_batch_matches_individual(config, processor):
    model = Model(config)
    model.eval()
    images = [Image.new("RGB", (8, 8), "red"), Image.new("RGB", (16, 8), "blue")]
    batch = model(**processor(images=images))
    for i, image in enumerate(images):
        inputs = processor(images=image)
        single = model(**inputs)
        n = inputs["input_ids"].shape[1]
        np.testing.assert_allclose(
            batch.text_embeds[i], single.text_embeds[0], atol=2e-5
        )
        np.testing.assert_allclose(
            batch.token_embeddings[i, :n], single.token_embeddings[0], atol=2e-5
        )
    # The patch grid and separator tokens are part of the text sequence.
    inputs = processor(images=images)
    assert inputs["spatial_shapes"].tolist() == [[4, 4], [4, 8]]
    assert inputs["attention_mask"].sum(axis=1).tolist() == [8, 12]
    assert batch.image_embeds.shape == (2, 32)


@pytest.mark.parametrize("loader", [load_model, load_embedding_model])
def test_original_and_converted_checkpoint_roundtrip(
    config, processor, tmp_path, loader
):
    model = Model(config)
    model.eval()
    original = {}
    for key, value in tree_flatten(model.parameters()):
        if key.startswith("projection."):
            continue
        key = key.replace(
            "additional_embedding.",
            "text_model.embeddings.tok_embeddings.additional_embedding.",
        )
        original[key] = value
    mx.save_safetensors(str(tmp_path / "model.safetensors"), original)
    dense = tmp_path / "2_Dense"
    dense.mkdir()
    mx.save_safetensors(
        str(dense / "model.safetensors"), {"linear.weight": model.projection.weight}
    )
    (tmp_path / "config.json").write_text(json.dumps(asdict(config)))
    processor.save_pretrained(tmp_path)
    loaded = loader(tmp_path)
    image_inputs = processor(images=Image.new("RGB", (8, 16), "green"))
    np.testing.assert_allclose(
        loaded(**image_inputs).token_embeddings,
        model(**image_inputs).token_embeddings,
        atol=1e-6,
    )
    sanitized = model.sanitize(
        {**original, "2_Dense.linear.weight": model.projection.weight}
    )
    assert set(sanitized) == set(model.sanitize(sanitized))
    # A copied ST sidecar must not overwrite an already converted projection.
    mx.save_safetensors(
        str(dense / "model.safetensors"),
        {"linear.weight": mx.zeros_like(model.projection.weight)},
    )
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"), dict(tree_flatten(loaded.parameters()))
    )
    converted, loaded_processor = load(str(tmp_path))
    np.testing.assert_allclose(
        converted(
            **loaded_processor(images=Image.new("RGB", (8, 16), "green"))
        ).text_embeds,
        model(**image_inputs).text_embeds,
        atol=1e-6,
    )
    np.testing.assert_array_equal(
        loader(tmp_path).projection.weight, model.projection.weight
    )


@pytest.mark.parametrize("bits", [4, 8])
def test_quantized_roundtrip(config, tmp_path, bits):
    model = Model(config)
    nn.quantize(
        model,
        bits=bits,
        group_size=32,
        class_predicate=lambda p, m: hasattr(m, "to_quantized")
        and m.weight.shape[-1] % 32 == 0
        and model.quant_predicate(p, m),
    )
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"), dict(tree_flatten(model.parameters()))
    )
    cfg = asdict(config)
    cfg["quantization"] = {"bits": bits, "group_size": 32}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    reloaded = load_embedding_model(tmp_path)
    ids = mx.array([[2, 4, 1]])
    np.testing.assert_array_equal(
        reloaded(ids).token_embeddings, model(ids).token_embeddings
    )


def test_query_expansion_and_image_validation(processor, config):
    np.testing.assert_array_equal(
        processor(text="Mars", task="query")["input_ids"],
        processor(text="pages about Mars")["input_ids"],
    )
    assert processor(text="Mars")["input_ids"].shape[1] == 3
    images = [Image.new("RGBA", (8, 8), "white")]
    with pytest.raises(ValueError, match="More images"):
        processor(text="revenue", images=images)
    with pytest.raises(ValueError, match="More image placeholders"):
        processor(text="<image><image>", images=images)
    with pytest.raises(ValueError, match="truncated"):
        processor(images=images, truncation=True, max_length=4)
    inputs = processor(images=images)
    with pytest.raises(ValueError, match="does not match"):
        Model(config)(
            **{
                **inputs,
                "input_ids": inputs["input_ids"][:, :4],
                "attention_mask": inputs["attention_mask"][:, :4],
            }
        )
    with pytest.raises(ValueError, match="spatial_shapes is required"):
        Model(config)(inputs["input_ids"], pixel_values=inputs["pixel_values"])


def test_maxsim_masks_padding_even_for_negative_matches():
    queries = mx.array([[[1.0, 0.0], [0.0, 0.0]]])
    documents = mx.array([[[-1.0, 0.0], [0.0, 0.0]], [[0.0, 1.0], [0.0, 0.0]]])
    np.testing.assert_array_equal(score_multi_vector(queries, documents), [[-1.0, 0.0]])
    with pytest.raises(ValueError, match="at least one"):
        score_multi_vector(queries, mx.zeros((1, 2, 2)))


@pytest.mark.parametrize(
    "shape,expected",
    [((768, 512), (48, 32)), ((512, 768), (32, 48)), ((160, 256), (20, 32))],
)
def test_patch_budget_preserves_aspect(shape, expected):
    assert patch_grid(*shape, 16, 4, 576, 2880) == expected


def test_explicit_positions_and_bidirectional_attention(config):
    model = Model(config)
    model.eval()
    ids = mx.array([[2, 4, 5, 1]])
    original = model(ids)
    explicit = model(ids, position_ids=mx.array([[0, 1, 2, 3]]))
    np.testing.assert_allclose(
        original.token_embeddings, explicit.token_embeddings, atol=1e-5
    )
    changed_positions = model(ids, position_ids=mx.array([[0, 1, 10, 11]]))
    assert (
        float(
            mx.max(
                mx.abs(original.token_embeddings - changed_positions.token_embeddings)
            )
        )
        > 1e-4
    )
    changed_suffix = model(mx.array([[2, 4, 9, 1]]))
    assert (
        float(mx.max(mx.abs(original.text_embeds - changed_suffix.text_embeds))) > 1e-4
    )
