"""Qwen4 checkpoint and reference parity, including active QSA and MoE PLE."""

import importlib
import json
from dataclasses import asdict

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from mlx_vlm.tests.test_models import model_case
from mlx_vlm.utils import get_model_and_args, load_model

FAMILIES = ("qwen4", "qwen4_moe", "qwen4_text", "qwen4_moe_text")


def tiny_config(family, *, ple=True):
    values = model_case(family)["config"]
    text = values.get("text_config", values)
    # Multiple heads avoid all-zero ReLU score ties in this random fixture.
    text["indexer_n_heads"] = 4
    if "moe" in family and ple:
        text["ple_layer_ids"] = [1]
    return values


@pytest.mark.parametrize("family", FAMILIES)
def test_qwen4_load_and_generate(tmp_path, family):
    from PIL import Image
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    from mlx_vlm import generate, load

    mx.random.seed(7)
    values = tiny_config(family)
    module, _ = get_model_and_args(values)
    model = module.Model(module.ModelConfig.from_dict(values))
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"),
        dict(tree_flatten(model.parameters())),
        metadata={"format": "mlx"},
    )
    (tmp_path / "config.json").write_text(json.dumps(values))
    vocab = {f"t{i}": i for i in range(64)}
    special = {
        "<|vision_end|>": 58,
        "<|vision_start|>": 59,
        "<|image_pad|>": 60,
        "<|video_pad|>": 61,
    }
    for token, index in special.items():
        del vocab[f"t{index}"]
        vocab[token] = index
    backend = Tokenizer(WordLevel(vocab, unk_token="t1"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="t1",
        eos_token="t2",
        pad_token="t0",
        additional_special_tokens=list(special),
    )
    tokenizer.save_pretrained(tmp_path)
    (tmp_path / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "patch_size": 2,
                "temporal_patch_size": 2,
                "merge_size": 2,
                "size": {"shortest_edge": 16, "longest_edge": 64},
            }
        )
    )
    model, processor = load(tmp_path)
    text_only = family.endswith("_text")
    kwargs = {} if text_only else {"image": [Image.new("RGB", (4, 4), "red")]}
    prompt = (
        "t3 t5" if text_only else "<|vision_start|><|image_pad|><|vision_end|> t3 t5"
    )
    result = generate(
        model,
        processor,
        prompt=prompt,
        max_tokens=4,
        temperature=0,
        verbose=False,
        **kwargs,
    )
    assert 0 < result.generation_tokens <= 4
    assert result.text


@pytest.mark.parametrize("family", FAMILIES)
def test_qwen4_config_and_loader(family):
    values = tiny_config(family)
    module, kind = get_model_and_args(values)
    config = module.ModelConfig.from_dict(values)
    assert kind == family
    assert asdict(module.ModelConfig.from_dict(asdict(config))) == asdict(config)
    model = module.Model(config)
    text = getattr(config, "text_config", config)
    assert text.output_gate_type == "silu"
    assert model.language_model.layers[1].self_attn.indexer.head_dim == 16
    if "moe" not in family:
        assert all(
            "ple" not in layer and "switch_mlp" not in layer.mlp
            for layer in model.language_model.layers
        )
        assert "num_experts" not in asdict(text)
    weights = dict(tree_flatten(model.parameters()))
    sanitized = model.sanitize(weights)
    assert sanitized.keys() == weights.keys()
    for key in weights:
        assert mx.array_equal(sanitized[key], weights[key])


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("tied", [False, True])
def test_qwen4_quantized_roundtrip(tmp_path, family, tied):
    mx.random.seed(7)
    values = tiny_config(family)
    values.get("text_config", values)["tie_word_embeddings"] = tied
    module, _ = get_model_and_args(values)
    model = module.Model(module.ModelConfig.from_dict(values))
    # Small matrices need group 32; PLE rows and narrower indexer projections
    # remain floating point. The loader must infer this from saved tensors.
    nn.quantize(
        model,
        group_size=32,
        bits=4,
        class_predicate=lambda _, m: (
            isinstance(m, (nn.Linear, nn.Embedding))
            and m.weight.shape[-1] % 32 == 0
            and m.weight.size % 64 == 0
        ),
    )
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"),
        dict(tree_flatten(model.parameters())),
        metadata={"format": "mlx"},
    )
    values["quantization"] = {"group_size": 32, "bits": 4}
    (tmp_path / "config.json").write_text(json.dumps(values))
    loaded = load_model(tmp_path)
    ids = mx.array([[3, 5, 7, 9, 11]])
    expected = model.language_model(ids).logits
    actual = loaded.language_model(ids).logits
    assert mx.allclose(actual, expected, atol=1e-5)
    cache = loaded.language_model.make_cache()
    loaded.language_model(ids[:, :-1], cache=cache)
    decoded = loaded.language_model(ids[:, -1:], cache=cache).logits
    assert mx.allclose(decoded, actual[:, -1:], atol=2e-3)


@pytest.mark.parametrize("family", FAMILIES)
def test_qwen4_rope_and_gate_defaults(family):
    module = importlib.import_module("mlx_vlm.models." + family)
    values = tiny_config(family)
    text_values = values.get("text_config", values)
    text_values["rope_parameters"] = {"rope_type": "default"}
    config = module.ModelConfig.from_dict(values)
    text = getattr(config, "text_config", config)
    assert text.rope_parameters["rope_theta"] == 10000.0
    assert text.rope_parameters["partial_rotary_factor"] == 1.0
    assert text.output_gate_type == "silu"
    text_values["output_gate_type"] = "sigmoid"
    config = module.ModelConfig.from_dict(values)
    assert getattr(config, "text_config", config).output_gate_type == "sigmoid"


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("original_format", [False, True])
def test_qwen4_transformers_parity(tmp_path, family, original_format):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen4Config"):
        pytest.skip("Requires Transformers with Qwen4 support")
    prefix = "Qwen4Moe" if "moe" in family else "Qwen4"
    text_only = family.endswith("_text")
    config_cls = getattr(
        transformers, prefix + ("TextConfig" if text_only else "Config")
    )
    model_cls = getattr(
        transformers,
        prefix + ("ForCausalLM" if text_only else "ForConditionalGeneration"),
    )
    values = tiny_config(family)
    values.get("text_config", values)["tie_word_embeddings"] = not original_format
    if "moe" in family:
        values.get("text_config", values)["norm_topk_prob"] = original_format
    if not text_only:
        values["tie_word_embeddings"] = not original_format
    config = config_cls(**values)
    torch.manual_seed(7)
    reference = model_cls(config).eval()
    with torch.no_grad():
        for name, parameter in reference.named_parameters():
            if ".ple." in name and "conv" in name and parameter.ndim > 1:
                parameter.normal_(std=0.02)
    reference.save_pretrained(tmp_path, save_original_format=original_format)

    # CPU float32 is the strict mathematical comparator. Metal float32 matmul
    # can use reduced-precision multiplication on some Apple GPUs.
    previous_device = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        model = load_model(tmp_path)
        ids = np.array([[3 + (i * 7) % 50 for i in range(48)]])
        with torch.no_grad():
            expected = reference(torch.tensor(ids), use_cache=False).logits.numpy()
        actual = np.array(model.language_model(mx.array(ids)).logits)
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-5)
        cache = model.language_model.make_cache()
        chunks = [
            np.array(
                model.language_model(mx.array(ids[:, start:end]), cache=cache).logits
            )
            for start, end in [(0, 3), (3, 13), (13, 29), (29, 47), (47, 48)]
        ]
        np.testing.assert_allclose(
            np.concatenate(chunks, axis=1), expected, atol=2e-6, rtol=2e-5
        )

        # Compare actual autoregressive token selection, not just one forward.
        reference_ids = torch.tensor(ids)
        mlx_logits = mx.array(actual[:, -1:])
        for _ in range(16):
            with torch.no_grad():
                next_id = (
                    reference(reference_ids, use_cache=False)
                    .logits[:, -1]
                    .argmax(-1, keepdim=True)
                )
            np.testing.assert_array_equal(
                np.array(mx.argmax(mlx_logits[:, -1], -1, keepdims=True)),
                next_id.numpy(),
            )
            reference_ids = torch.cat([reference_ids, next_id], dim=1)
            mlx_logits = model.language_model(
                mx.array(next_id.numpy()), cache=cache
            ).logits

        if not text_only:
            for modality, token in (("image", 60), ("video", 61)):
                image_ids = np.array([[3, 59, token, 4, 5]])
                pixels = (
                    np.random.default_rng(42).normal(size=(4, 24)).astype(np.float32)
                )
                grid = np.array([[1, 2, 2]])
                torch_kwargs = {
                    (
                        "pixel_values" if modality == "image" else "pixel_values_videos"
                    ): torch.tensor(pixels),
                    f"{modality}_grid_thw": torch.tensor(grid),
                    "mm_token_type_ids": torch.tensor(
                        [[0, 0, 1 if modality == "image" else 2, 0, 0]]
                    ),
                }
                with torch.no_grad():
                    expected = reference(
                        torch.tensor(image_ids), use_cache=False, **torch_kwargs
                    ).logits.numpy()
                mlx_kwargs = {
                    key: mx.array(value.numpy()) for key, value in torch_kwargs.items()
                }
                actual = np.array(model(mx.array(image_ids), **mlx_kwargs).logits)
                np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-4)
    finally:
        mx.set_default_device(previous_device)
