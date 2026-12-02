import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from mlx_vlm.models.ergo import Model, ModelConfig
from mlx_vlm.models.ergo.language import sanitize


def config():
    return ModelConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        first_dense_intermediate_size=128,
        moe_intermediate_size=64,
        shared_intermediate_size=128,
        num_experts=4,
        num_experts_per_tok=2,
        local_attention_window=8,
    )


def test_amazon_layout_preserves_mxfp4():
    packed = mx.array(np.arange(128, dtype=np.uint8).reshape(2, 8, 8))
    scale = mx.full((2, 8, 1), 127, dtype=mx.uint8)
    shared = mx.arange(48).reshape(6, 8).astype(mx.bfloat16)
    weights = sanitize(
        {
            "layers.1.feed_forward.up_proj": packed,
            "layers.1.feed_forward.up_proj_scale": scale,
            "layers.1.feed_forward.shared_up_proj": shared,
            "layers.1.feed_forward.router_bias": mx.ones(2),
        }
    )
    stem = "language_model.model.layers.1.mlp."
    np.testing.assert_array_equal(
        np.array(weights[stem + "experts.up_proj.weight"].view(mx.uint8)),
        np.array(packed),
    )
    assert weights[stem + "experts.up_proj.weight"].shape == (2, 8, 2)
    assert weights[stem + "experts.up_proj.scales"].dtype == mx.uint8
    np.testing.assert_array_equal(
        np.array(weights[stem + "shared_experts.up_proj.weight"].astype(mx.float32)),
        np.array(shared.T.astype(mx.float32)),
    )
    assert set(sanitize(weights)) == set(weights)


def test_native_mxfp4_nibbles_and_e8m0_scales():
    # Amazon stores adjacent E2M1 values in low/high nibbles, with E8M0
    # exponents for groups of 32. Check the numerical values after repacking.
    packed = mx.array(
        [0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE] * 2, dtype=mx.uint8
    ).reshape(1, 1, 16)
    scale = mx.array([[[126]]], dtype=mx.uint8)
    converted = sanitize(
        {
            "layers.1.feed_forward.up_proj": packed,
            "layers.1.feed_forward.up_proj_scale": scale,
        }
    )
    stem = "language_model.model.layers.1.mlp.experts.up_proj."
    actual = mx.dequantize(
        converted[stem + "weight"],
        converted[stem + "scales"],
        group_size=32,
        bits=4,
        mode="mxfp4",
    )
    codebook = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
    expected = np.tile(codebook, 2).reshape(1, 1, 32) * 0.5
    np.testing.assert_array_equal(np.array(actual.astype(mx.float32)), expected)


def test_cached_decode_matches_prefill():
    mx.random.seed(19)
    model = Model(config())
    ids = mx.array([[1, 5, 6, 4, 3, 8, 7, 9, 2, 3, 5]])
    full = model(ids).logits
    cache = model.make_cache()
    prefix = model(ids[:, :5], cache=cache).logits
    pieces = [prefix]
    for i in range(5, ids.shape[1]):
        pieces.append(model(ids[:, i : i + 1], cache=cache).logits)
    incremental = mx.concatenate(pieces, axis=1)
    np.testing.assert_allclose(
        np.array(full), np.array(incremental), rtol=3e-4, atol=3e-5
    )


@pytest.mark.parametrize("branch_dtype", ["float32", "bfloat16"])
def test_matches_transformers_reference(branch_dtype):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers.models.ergo.modeling_ergo")
    from transformers import ErgoConfig, ErgoForCausalLM

    torch.set_num_threads(2)
    torch.manual_seed(7)
    args = config()
    cfg = ErgoConfig(
        **vars(args),
        sliding_window=args.local_attention_window,
        rope_parameters={"rope_type": "default", "rope_theta": args.rope_theta},
    )
    cfg._attn_implementation = "eager"
    reference = ErgoForCausalLM(cfg).eval()
    if branch_dtype == "bfloat16":
        for name, parameter in reference.named_parameters():
            if not any(
                part in name for part in ("norm", "residual_gate", "embed_tokens")
            ):
                parameter.data = parameter.data.to(torch.bfloat16)
    model = Model(args)
    weights = {}
    for name, value in reference.state_dict().items():
        if "rotary_emb" in name:
            continue
        dtype = mx.bfloat16 if value.dtype == torch.bfloat16 else mx.float32
        value = value.detach().float().numpy()
        if name.endswith((".mlp.experts.up_proj", ".mlp.experts.down_proj")):
            name += ".weight"
            value = value.swapaxes(-1, -2).copy()
        weights["language_model." + name] = mx.array(value, dtype=dtype)
    model.load_weights(list(weights.items()), strict=True)
    ids = [[2, 5, 7, 9, 13, 16, 19, 21, 24, 27, 30]]
    with torch.no_grad():
        expected = reference(torch.tensor(ids), use_cache=False).logits.float().numpy()
    actual = np.array(model(mx.array(ids)).logits)
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=3e-4 if branch_dtype == "float32" else 0.02,
        atol=3e-5 if branch_dtype == "float32" else 0.005,
    )


@pytest.mark.parametrize("ranks", [2, 3])
def test_expert_parallel_keeps_per_expert_normalization(monkeypatch, ranks):
    args = config()
    mx.random.seed(4)
    model = Model(args)
    x = mx.random.normal((1, 3, args.hidden_size))
    source = model.language_model.layers[1].mlp
    expected = source(x)

    class Group:
        def __init__(self, rank):
            self.r = rank

        def rank(self):
            return self.r

        def size(self):
            return ranks

    monkeypatch.setattr(mx.distributed, "all_sum", lambda x, group: x)
    pieces = []
    for rank in range(ranks):
        sharded = Model(args)
        sharded.load_weights(tree_flatten(model.parameters()))
        sharded.language_model.shard(Group(rank))
        moe = sharded.language_model.layers[1].mlp
        # Shared branch is replicated; combine only the routed contributions.
        indices, weights = moe.gate(x)
        local = indices - moe.expert_start
        owned = (local >= 0) & (local < moe.expert_count)
        indices = mx.clip(local, 0, moe.expert_count - 1)
        routed = moe.experts(x, indices)
        pieces.append(mx.sum(routed * mx.where(owned, weights, 0)[..., None], axis=-2))
    actual = sum(pieces) + source.shared_experts(x)
    np.testing.assert_allclose(
        np.array(actual), np.array(expected), rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize("chunk_size", [1, 7, None])
def test_processor_response_channels_and_stop_tokens(tmp_path, chunk_size):
    from tokenizers import Tokenizer, models
    from transformers.tokenization_utils_tokenizers import TokenizersBackend

    from mlx_vlm.models.ergo.processing_ergo import ErgoProcessor

    special = [
        "<unk>",
        "<bos>",
        "<eos>",
        "<ctrl0>",
        "<ctrl1>",
        "<ctrl2>",
        "<ctrl3>",
        "<ctrl4>",
        "<ctrl100>",
    ]
    backend = Tokenizer(
        models.WordLevel(
            {token: i for i, token in enumerate(special)}, unk_token="<unk>"
        )
    )
    tokenizer = TokenizersBackend(
        tokenizer_object=backend,
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<ctrl100>",
        additional_special_tokens=special[2:],
    )
    tokenizer.response_template = {
        "defaults": {"role": "assistant"},
        "start_anchor": "Assistant<ctrl0>",
        "fields": {
            "reasoning_content": {
                "open": "<ctrl1>",
                "close": "<ctrl2>",
                "content": "text",
                "content_args": {"strip": False},
            },
            "tool_calls": {
                "open": "<ctrl3>",
                "close": "<ctrl4>",
                "repeats": True,
                "content": "json",
                "transform": {"type": "function", "function": "{content}"},
            },
            "content": {
                "close": ["<ctrl100>", "<eos>"],
                "content": "text",
                "content_args": {"strip": False},
                "repeats": True,
                "join": "",
            },
        },
    }
    tokenizer.save_pretrained(tmp_path)
    (tmp_path / "chat_template.jinja").write_text("Assistant<ctrl0>")
    processor = ErgoProcessor.from_pretrained(tmp_path, local_files_only=True)
    assert processor.additional_eos_token_ids == processor.convert_tokens_to_ids(
        ["<eos>", "<ctrl100>"]
    )
    assert (
        processor.apply_chat_template(
            [{"role": "user", "content": "Hi"}], tokenize=False
        )
        == "Assistant<ctrl0>"
    )
    raw = '<ctrl1>Check the result.<ctrl2>Before.<ctrl3>{"name":"get_weather","arguments":{}}<ctrl4>After.<ctrl100>'
    if chunk_size is None:
        message = processor.parse_response(raw, prefix="Assistant<ctrl0>")
    else:
        parser = processor.get_response_parser(prefix="Assistant<ctrl0>")
        for start in range(0, len(raw), chunk_size):
            parser.feed(raw[start : start + chunk_size])
        message, _ = parser.finalize()
    assert message["reasoning_content"] == "Check the result."
    assert message["content"] == "Before.After."
    assert message["tool_calls"][0]["function"]["name"] == "get_weather"
