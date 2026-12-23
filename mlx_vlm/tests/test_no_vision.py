"""Tests for --no-vision (text-only loading without vision weights)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import mlx.core as mx
import mlx.nn as nn
import pytest
from fastapi.testclient import TestClient

from mlx_vlm.generate import dispatch
import mlx_vlm.server as server
import mlx_vlm.server.anthropic as anthropic
import mlx_vlm.server.cli as server_cli
import mlx_vlm.server.generation as server_generation
import mlx_vlm.server.openai as server_openai
from mlx_vlm.models.base import InputEmbeddingsFeatures
from mlx_vlm.models.muse_glimmer import Model as MuseGlimmerModel
from mlx_vlm.models.muse_glimmer import ModelConfig as MuseGlimmerConfig
from mlx_vlm.models.muse_glimmer import TextConfig as MuseGlimmerTextConfig
from mlx_vlm.models.muse_glimmer import VisionConfig as MuseGlimmerVisionConfig
from mlx_vlm.server.runtime_config import RuntimeConfig
from mlx_vlm.utils import (
    _is_vision_weight_key,
    check_vision_enabled,
    is_vision_disabled,
    load_model,
)


def _tiny_muse_glimmer_config_dict() -> dict:
    return {
        "model_type": "muse_glimmer",
        "image_token_id": 10,
        "video_token_id": 11,
        "out_hidden_size": 32,
        "projector_hidden_size": 16,
        "text_config": {
            "model_type": "muse_glimmer_text",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "vocab_size": 64,
            "layer_types": ["sliding_attention", "full_attention"],
            "sliding_window": 16,
            "tie_word_embeddings": False,
        },
        "vision_config": {
            "model_type": "muse_glimmer_vision",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "patch_size": 4,
            "patch_temporal": 1,
            "merge_size": 2,
            "max_patches_per_side": 8,
            "layer_types": ["window_attention", "full_attention"],
        },
    }


def _write_tiny_muse_glimmer_checkpoint(
    tmp_path: Path, *, raw_hf_names: bool = False, split_vision_shard: bool = False
) -> Path:
    cfg_dict = _tiny_muse_glimmer_config_dict()
    (tmp_path / "config.json").write_text(json.dumps(cfg_dict))

    cfg = MuseGlimmerConfig.from_dict(cfg_dict)
    mx.random.seed(0)
    model = MuseGlimmerModel(cfg)
    mx.eval(model.parameters())

    flat = dict(nn.utils.tree_flatten(model.parameters()))

    def _export_key(k: str) -> str:
        if not raw_hf_names:
            return k
        if k.startswith("language_model.model."):
            return k.replace("language_model.model.", "model.language_model.", 1)
        if k.startswith("language_model.lm_head."):
            return k.replace("language_model.", "", 1)
        return "model." + k

    exported = {_export_key(k): v for k, v in flat.items()}
    lm_weights = {k: v for k, v in exported.items() if not _is_vision_weight_key(k)}
    vision_weights = {k: v for k, v in exported.items() if _is_vision_weight_key(k)}
    assert lm_weights and vision_weights

    if split_vision_shard:
        shard_lm = "model-00001-of-00002.safetensors"
        shard_vis = "model-00002-of-00002.safetensors"
        mx.save_safetensors(str(tmp_path / shard_lm), lm_weights)
        mx.save_safetensors(str(tmp_path / shard_vis), vision_weights)
        weight_map = {k: shard_lm for k in lm_weights}
        weight_map.update({k: shard_vis for k in vision_weights})
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": weight_map})
        )
    else:
        # Mixed shard (just like stage-glimmer-air shard 3).
        shard = "model-00001-of-00001.safetensors"
        mx.save_safetensors(str(tmp_path / shard), exported)
        weight_map = {k: shard for k in exported}
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": weight_map})
        )
    return tmp_path


@pytest.mark.parametrize("raw_hf_names", [False, True], ids=["mlx_keys", "hf_keys"])
@pytest.mark.parametrize(
    "split_vision_shard", [False, True], ids=["mixed_shard", "separate_vision_shard"]
)
def test_load_model_no_vision_muse_glimmer_parity_and_shard_skip(
    tmp_path, monkeypatch, raw_hf_names, split_vision_shard
):
    ckpt = _write_tiny_muse_glimmer_checkpoint(
        tmp_path, raw_hf_names=raw_hf_names, split_vision_shard=split_vision_shard
    )

    full_model = load_model(ckpt, no_vision=False)
    assert full_model.vision_tower is not None
    assert not is_vision_disabled(full_model)

    opened_shards = []
    real_load_st = __import__("mlx_vlm.utils", fromlist=["_load_safetensors"])._load_safetensors

    def tracking_load_st(path):
        opened_shards.append(Path(path).name)
        return real_load_st(path)

    monkeypatch.setattr("mlx_vlm.utils._load_safetensors", tracking_load_st)
    nv_model = load_model(ckpt, no_vision=True)

    assert is_vision_disabled(nv_model)
    assert nv_model.vision_tower is None
    assert nv_model.vision_adapter is None
    assert nv_model.vision_projection is None
    assert nv_model.perception_emb_norm is None

    if split_vision_shard:
        # Vision-only shard must never be opened at all.
        assert opened_shards == ["model-00001-of-00002.safetensors"]

    nv_param_keys = {k for k, _ in nn.utils.tree_flatten(nv_model.parameters())}
    assert all(k.startswith("language_model.") for k in nv_param_keys)

    # Exact greedy logit parity on text input.
    input_ids = mx.array([[1, 5, 12, 27, 3]], dtype=mx.int32)
    full_logits = full_model(input_ids).logits
    nv_logits = nv_model(input_ids).logits
    mx.eval(full_logits, nv_logits)
    assert mx.array_equal(full_logits, nv_logits).item()

    # Passing image or video pixel tensors must fail closed with ValueError.
    dummy_pixels = mx.zeros((4, 3, 4, 4))
    dummy_grid = mx.array([[1, 2, 2]], dtype=mx.int32)
    with pytest.raises(ValueError, match="--no-vision"):
        nv_model(input_ids, pixel_values=dummy_pixels, image_grid_thw=dummy_grid)
    with pytest.raises(ValueError, match="--no-vision"):
        nv_model(
            input_ids,
            pixel_values_videos=dummy_pixels,
            video_grid_thw=dummy_grid,
        )


def test_load_model_no_vision_keeps_strict_for_missing_lm_weight(tmp_path):
    ckpt = _write_tiny_muse_glimmer_checkpoint(tmp_path)
    shard = tmp_path / "model-00001-of-00001.safetensors"
    weights = mx.load(str(shard))
    dropped_key = next(k for k in weights if k.startswith("language_model.lm_head."))
    del weights[dropped_key]
    mx.save_safetensors(str(shard), weights)

    with pytest.raises(ValueError, match="Missing"):
        load_model(ckpt, no_vision=True, strict=True)


def test_load_model_no_vision_generic_vlm_drops_vision_and_keeps_audio(
    tmp_path, monkeypatch
):
    class GenericConfig:
        model_type = "fake_omni"

        @classmethod
        def from_dict(cls, _params):
            return cls()

    class GenericOmniModel(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.language_model = nn.Linear(4, 4, bias=False)
            self.vision_tower = nn.Linear(4, 4, bias=False)
            self.multi_modal_projector = nn.Linear(4, 4, bias=False)
            self.mlp1 = [nn.Linear(4, 4, bias=False)]
            self.image_newline = mx.zeros((4,))
            self.audio_tower = nn.Linear(4, 4, bias=False)

        def get_input_embeddings(self, input_ids=None, pixel_values=None, **kwargs):
            return InputEmbeddingsFeatures(inputs_embeds=input_ids)

    fake_module = NS(Model=GenericOmniModel, ModelConfig=GenericConfig)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "fake_omni"}))
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"),
        {
            "language_model.weight": mx.ones((4, 4)),
            "audio_tower.weight": mx.full((4, 4), 2.0),
            "vision_tower.weight": mx.full((4, 4), 3.0),
            "multi_modal_projector.weight": mx.full((4, 4), 4.0),
            "mlp1.0.weight": mx.full((4, 4), 5.0),
            "image_newline": mx.full((4,), 6.0),
        },
    )
    monkeypatch.setattr(
        "mlx_vlm.utils.get_model_and_args", lambda **_: (fake_module, None)
    )

    model = load_model(tmp_path, no_vision=True, strict=True)
    assert is_vision_disabled(model)
    assert model.vision_tower is None
    assert model.multi_modal_projector is None
    assert model.mlp1 is None
    assert model.image_newline is None
    assert model.audio_tower is not None

    # Text path still works; pixel input raises clear ValueError.
    out = model.get_input_embeddings(mx.zeros((1, 4)))
    assert out.inputs_embeds is not None
    with pytest.raises(ValueError, match="--no-vision"):
        model.get_input_embeddings(mx.zeros((1, 4)), pixel_values=mx.zeros((1, 4)))


def test_load_model_no_vision_rejects_vision_only_model(tmp_path, monkeypatch):
    class DetectorConfig:
        model_type = "fake_detector"

        @classmethod
        def from_dict(cls, _params):
            return cls()

    class DetectorModel(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.vision = nn.Linear(4, 4, bias=False)

    fake_module = NS(Model=DetectorModel, ModelConfig=DetectorConfig)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "fake_detector"}))
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"),
        {"vision.weight": mx.ones((4, 4))},
    )
    monkeypatch.setattr(
        "mlx_vlm.utils.get_model_and_args", lambda **_: (fake_module, None)
    )

    with pytest.raises(ValueError, match="does not define a language_model"):
        load_model(tmp_path, no_vision=True)


def test_generate_cli_and_prepare_inputs_no_vision(monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["mlx_vlm.generate", "--model", "demo", "--no-vision"]
    )
    args = dispatch.parse_arguments()
    assert args.no_vision is True

    # CLI rejects --no-vision combined with --image before calling load().
    monkeypatch.setattr(
        sys,
        "argv",
        ["mlx_vlm.generate", "--model", "demo", "--no-vision", "--image", "a.png"],
    )
    fake_load = Mock(side_effect=AssertionError("load should not be called"))
    monkeypatch.setattr(dispatch, "load", fake_load)
    with pytest.raises(ValueError, match="--no-vision"):
        dispatch.main()
    fake_load.assert_not_called()

    # _prepare_generation_inputs rejects image/video on a no-vision model.
    nv_model = NS(_no_vision=True, config=NS(model_type="muse_glimmer"))
    with pytest.raises(ValueError, match="--no-vision"):
        dispatch._prepare_generation_inputs(
            nv_model, NS(), "describe this", ["a.png"], None, None, {}
        )
    with pytest.raises(ValueError, match="--no-vision"):
        dispatch._prepare_generation_inputs(
            nv_model, NS(), "describe this", None, None, ["clip.mp4"], {}
        )


def test_server_runtime_config_and_cli_no_vision(monkeypatch):
    monkeypatch.delenv("MLX_VLM_NO_VISION", raising=False)
    cfg = RuntimeConfig.from_env()
    assert cfg.no_vision is False
    before = cfg.fingerprint(kinds=("text_generation",))

    applied, rejected = cfg.apply_changes({"no_vision": True})
    assert applied == {"no_vision": True}
    assert rejected == []
    assert cfg.no_vision is True
    assert cfg.reload_kinds(applied) == {"text_generation"}
    assert cfg.fingerprint(kinds=("text_generation",)) != before

    monkeypatch.setenv("MLX_VLM_NO_VISION", "1")
    assert RuntimeConfig.from_env().no_vision is True

    # Verify load_model_resources forwards no_vision=True when enabled.
    monkeypatch.setattr(server.runtime, "config", RuntimeConfig.from_env())
    monkeypatch.setattr(server.runtime, "distributed_worker", None)
    fake_model = NS(config=NS())
    loader = Mock(return_value=(fake_model, NS()))
    monkeypatch.setattr(server_generation, "load", loader)
    server_generation.load_model_resources("demo", None)
    assert loader.call_args.kwargs["no_vision"] is True

    # Verify CLI --no-vision sets MLX_VLM_NO_VISION=1 before RuntimeConfig.from_env().
    monkeypatch.delenv("MLX_VLM_NO_VISION", raising=False)
    monkeypatch.setattr(sys, "argv", ["mlx_vlm.server", "--no-vision"])
    captured = {}

    def fake_uvicorn_run(*_a, **_kw):
        captured["env"] = __import__("os").environ.get("MLX_VLM_NO_VISION")
        captured["cfg"] = server.runtime.config.no_vision

    monkeypatch.setattr(server_cli.uvicorn, "run", fake_uvicorn_run)
    server_cli.main()
    assert captured == {"env": "1", "cfg": True}


@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
def test_server_endpoints_reject_images_and_videos_with_http_400_when_no_vision(
    monkeypatch, stream
):
    nv_model = NS(_no_vision=True, config=NS(model_type="muse_glimmer"))
    fake_processor = NS(tokenizer=NS(chat_template=None))
    fake_config = nv_model.config
    monkeypatch.setattr(
        server_openai,
        "get_cached_model",
        lambda *_a, **_kw: (nv_model, fake_processor, fake_config),
    )
    monkeypatch.setattr(
        anthropic,
        "get_cached_model",
        lambda *_a, **_kw: (nv_model, fake_processor, fake_config),
    )

    client = TestClient(server.app)

    # 1. OpenAI /v1/chat/completions with image
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "demo",
            "stream": stream,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is this?"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64,AAAA"},
                        },
                    ],
                }
            ],
        },
    )
    assert resp.status_code == 400
    assert "--no-vision" in resp.json()["detail"]

    # 2. OpenAI /v1/chat/completions with video
    resp_vid = client.post(
        "/v1/chat/completions",
        json={
            "model": "demo",
            "stream": stream,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Summarize clip"},
                        {
                            "type": "video_url",
                            "video_url": {"url": "https://example.com/clip.mp4"},
                        },
                    ],
                }
            ],
        },
    )
    assert resp_vid.status_code == 400
    assert "--no-vision" in resp_vid.json()["detail"]

    # 3. OpenAI /v1/responses with input_image
    resp_oai = client.post(
        "/v1/responses",
        json={
            "model": "demo",
            "stream": stream,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "Describe"},
                        {
                            "type": "input_image",
                            "image_url": "data:image/png;base64,AAAA",
                        },
                    ],
                }
            ],
        },
    )
    assert resp_oai.status_code == 400
    assert "--no-vision" in resp_oai.json()["detail"]

    # 4. Anthropic /v1/messages with image
    resp_anth = client.post(
        "/v1/messages",
        json={
            "model": "demo",
            "max_tokens": 16,
            "stream": stream,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe"},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": "AAAA",
                            },
                        },
                    ],
                }
            ],
        },
    )
    assert resp_anth.status_code == 400
    assert "--no-vision" in resp_anth.json()["error"]["message"]


def test_server_chat_completions_compaction_path_returns_http_400_not_500(monkeypatch):
    """When config declares max_position_embeddings, compaction runs before message parsing."""
    from mlx_vlm.utils import VisionDisabledError

    nv_model = NS(
        _no_vision=True,
        config=NS(
            model_type="muse_glimmer",
            text_config=NS(max_position_embeddings=1048576),
        ),
    )
    fake_processor = NS(tokenizer=NS(chat_template=None))
    monkeypatch.setattr(
        server_openai,
        "get_cached_model",
        lambda *_a, **_kw: (nv_model, fake_processor, nv_model.config),
    )

    async def fake_compact(*_a, **_kw):
        raise VisionDisabledError(
            "Cannot process image input: model was loaded with --no-vision (text-only mode)."
        )

    monkeypatch.setattr(server_openai.compaction, "compact_response_context", fake_compact)

    client = TestClient(server.app)
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "demo",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is this?"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64,AAAA"},
                        },
                    ],
                }
            ],
        },
    )
    assert resp.status_code == 400
    assert "--no-vision" in resp.json()["detail"]
