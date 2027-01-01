"""Unit tests for training-free Pre-LLM visual token pruning (mlx_vlm.vision_pruning)."""

from types import SimpleNamespace
import sys

import mlx.core as mx
import numpy as np
import pytest

from mlx_vlm.generate.dispatch import parse_arguments
from mlx_vlm.models.base import InputEmbeddingsFeatures
from mlx_vlm.models.cache import KVCache
from mlx_vlm.models.idefics3.config import TextConfig
from mlx_vlm.models.idefics3.language import LanguageModel as Idefics3LM
from mlx_vlm.models.internvl_chat.config import TextConfig as InternVLTextConfig
from mlx_vlm.models.internvl_chat.language import LanguageModel as InternVLLM
from mlx_vlm.models.rope_utils import apply_1d_rope_with_positions
from mlx_vlm.vision_pruning import (
    VisionPruningConfig,
    prune_visual_embeddings,
    resolve_vision_pruning_config,
)


def _make_multitile_prompt(
    n_tiles: int = 5,
    tokens_per_tile: int = 64,
    image_token_id: int = 49190,
    hidden_dim: int = 32,
    tile_scales=None,
):
    """Build a synthetic SmolVLM/Idefics3-style multi-tile prompt with headers."""
    if tile_scales is None:
        tile_scales = [1.0] * n_tiles

    ids = [1, 10, 11]  # prefix text tokens
    embed_rows = []
    rng = np.random.default_rng(42)
    for _ in ids:
        embed_rows.append(rng.normal(0.0, 1.0, size=(hidden_dim,)).astype(np.float32))

    for t in range(n_tiles):
        # Spatial header token (e.g. <row_1_col_1>)
        ids.append(100 + t)
        embed_rows.append(rng.normal(0.0, 1.0, size=(hidden_dim,)).astype(np.float32))
        # Contiguous visual span
        scale = float(tile_scales[t])
        for j in range(tokens_per_tile):
            ids.append(image_token_id)
            # Monotonic slight ramp inside tile so Top-K is deterministic
            vec = np.ones((hidden_dim,), dtype=np.float32) * (scale * (0.5 + j / tokens_per_tile))
            embed_rows.append(vec)

    # Suffix user question tokens
    for tok in (200, 201, 202, 203):
        ids.append(tok)
        embed_rows.append(rng.normal(0.0, 1.0, size=(hidden_dim,)).astype(np.float32))

    input_ids = mx.array([ids], dtype=mx.int32)
    inputs_embeds = mx.array(np.stack(embed_rows, axis=0)[None, :, :])
    mask = mx.ones((1, len(ids)), dtype=mx.int32)
    cfg = SimpleNamespace(image_token_index=image_token_id)
    return input_ids, InputEmbeddingsFeatures(inputs_embeds=inputs_embeds), mask, cfg


def test_config_validation():
    assert resolve_vision_pruning_config(None) is None
    assert resolve_vision_pruning_config(1.0) is None
    cfg = resolve_vision_pruning_config(0.5, "l2_span_floor", 0.2)
    assert cfg is not None and cfg.enabled
    assert cfg.position_mode == "gapped"
    with pytest.raises(ValueError):
        VisionPruningConfig(keep_ratio=0.0)
    with pytest.raises(ValueError):
        VisionPruningConfig(keep_ratio=1.2)
    with pytest.raises(ValueError):
        VisionPruningConfig(keep_ratio=0.5, strategy="unknown")
    with pytest.raises(ValueError):
        VisionPruningConfig(keep_ratio=0.5, position_mode="invalid")


def test_l2_span_floor_prevents_sparse_tile_starvation():
    """Reproduces the real doc04 Tile-4 starvation case and verifies span-floor rescue."""
    # Tile 4 (index 3) has very small L2 norm (mostly white margin with small numbers)
    input_ids, emb_out, mask, model_cfg = _make_multitile_prompt(
        n_tiles=5,
        tokens_per_tile=64,
        tile_scales=[4.0, 4.5, 3.8, 0.25, 3.2],
    )
    orig_len = input_ids.shape[1]

    # 1. Global Top-50% starves Tile 4 completely (0 tokens kept!)
    cfg_global = VisionPruningConfig(keep_ratio=0.5, strategy="l2_global")
    ids_g, emb_g, _, _, stats_g = prune_visual_embeddings(
        input_ids, emb_out, model_cfg, mask=mask, config=cfg_global
    )
    assert stats_g is not None
    assert stats_g.kept_visual_tokens == 160
    assert stats_g.kept_per_span[3] == 0, "Expected global Top-K to starve low-norm Tile 4"

    # 2. l2_span_floor rescues Tile 4 with >= 20% floor (13 tokens) while keeping exact total 160!
    cfg_floor = VisionPruningConfig(
        keep_ratio=0.5, strategy="l2_span_floor", min_span_ratio=0.20
    )
    ids_f, emb_f, mask_f, _, stats_f = prune_visual_embeddings(
        input_ids, emb_out, model_cfg, mask=mask, config=cfg_floor
    )
    assert stats_f is not None
    assert stats_f.kept_visual_tokens == 160
    assert stats_f.kept_per_span[3] >= 13, f"Expected Tile 4 floor >= 13, got {stats_f.kept_per_span}"
    assert ids_f.shape == (1, orig_len - 160)
    assert emb_f.inputs_embeds.shape[:2] == (1, orig_len - 160)
    assert mask_f.shape == (1, orig_len - 160)

    # All non-visual text tokens (prefix, tile headers, suffix) must be preserved verbatim
    orig_text = [t for t in input_ids[0].tolist() if t != 49190]
    new_text = [t for t in ids_f[0].tolist() if t != 49190]
    assert new_text == orig_text


def test_uniform_strategy_exact_budget_and_monotonic_order():
    input_ids, emb_out, mask, model_cfg = _make_multitile_prompt(n_tiles=5, tokens_per_tile=64)
    cfg = VisionPruningConfig(keep_ratio=0.5, strategy="uniform")
    ids_u, emb_u, _, _, stats_u = prune_visual_embeddings(
        input_ids, emb_out, model_cfg, mask=mask, config=cfg
    )
    assert stats_u is not None
    assert stats_u.kept_visual_tokens == 160
    assert stats_u.kept_per_span == [32, 32, 32, 32, 32]
    assert ids_u.shape[1] == input_ids.shape[1] - 160
    assert emb_u.inputs_embeds.shape[1] == ids_u.shape[1]


def test_qwen25vl_3d_mrope_position_ids_and_rope_deltas_continuity():
    """Verify 3D M-RoPE [3, B, L] slicing and decode-time cache_offset + rope_deltas identity."""
    image_token_id = 151655
    ids = [10, 11] + [image_token_id] * 64 + [20, 21, 22]
    orig_len = len(ids)
    input_ids = mx.array([ids], dtype=mx.int32)
    rng = np.random.default_rng(7)
    embeds = mx.array(rng.normal(0.0, 1.0, size=(1, orig_len, 16)).astype(np.float32))

    # Synthetic 3D M-RoPE position_ids (T, H, W) of shape (3, 1, orig_len)
    t_pos = np.arange(orig_len, dtype=np.int32)
    h_pos = np.arange(orig_len, dtype=np.int32) % 8
    w_pos = np.arange(orig_len, dtype=np.int32) // 8
    pos_3d = mx.array(np.stack([t_pos, h_pos, w_pos], axis=0)[:, None, :])
    rope_deltas = mx.array([[-12]], dtype=mx.int32)

    emb_out = InputEmbeddingsFeatures(
        inputs_embeds=embeds,
        position_ids=pos_3d,
        rope_deltas=rope_deltas,
    )
    model_cfg = SimpleNamespace(image_token_id=image_token_id)
    cfg = VisionPruningConfig(keep_ratio=0.5, strategy="l2_span_floor")

    new_ids, new_emb, _, _, stats = prune_visual_embeddings(
        input_ids, emb_out, model_cfg, config=cfg
    )
    assert stats is not None
    assert stats.dropped_visual_tokens == 32
    assert new_emb.position_ids.shape == (3, 1, orig_len - 32)

    # Decode step 0 position in Qwen2.5-VL is: cache_offset + rope_deltas
    orig_decode_pos = orig_len + int(rope_deltas.item())
    pruned_cache_offset = new_ids.shape[1]
    pruned_decode_pos = pruned_cache_offset + int(new_emb.rope_deltas.item())
    assert pruned_decode_pos == orig_decode_pos, (
        f"M-RoPE decode discontinuity: orig={orig_decode_pos} vs pruned={pruned_decode_pos}"
    )


def test_skips_safely_on_custom_4d_mask_or_batch_gt_1():
    input_ids, emb_out, mask, model_cfg = _make_multitile_prompt(n_tiles=2, tokens_per_tile=32)
    cfg = VisionPruningConfig(keep_ratio=0.5)

    # 1. Custom 4D mask -> safely skipped
    emb_4d = InputEmbeddingsFeatures(
        inputs_embeds=emb_out.inputs_embeds,
        attention_mask_4d=mx.ones((1, 1, input_ids.shape[1], input_ids.shape[1])),
    )
    ids_out, _, _, _, stats = prune_visual_embeddings(
        input_ids, emb_4d, model_cfg, mask=mask, config=cfg
    )
    assert stats is None and ids_out.shape == input_ids.shape

    # 2. Batch > 1 -> safely skipped
    ids_b2 = mx.concatenate([input_ids, input_ids], axis=0)
    emb_b2 = InputEmbeddingsFeatures(
        inputs_embeds=mx.concatenate([emb_out.inputs_embeds, emb_out.inputs_embeds], axis=0)
    )
    ids_out2, _, _, _, stats2 = prune_visual_embeddings(
        ids_b2, emb_b2, model_cfg, config=cfg
    )
    assert stats2 is None and ids_out2.shape == ids_b2.shape


def test_cli_arguments_parsed(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlx_vlm.generate",
            "--model",
            "dummy",
            "--vision-keep-ratio",
            "0.6",
            "--vision-prune-strategy",
            "l2_span_floor",
            "--vision-prune-min-span-ratio",
            "0.25",
            "--vision-prune-position-mode",
            "gapped",
        ],
    )
    args = parse_arguments()
    assert args.vision_keep_ratio == pytest.approx(0.6)
    assert args.vision_prune_strategy == "l2_span_floor"
    assert args.vision_prune_min_span_ratio == pytest.approx(0.25)
    assert args.vision_prune_position_mode == "gapped"


@pytest.mark.parametrize("traditional", [False, True])
def test_apply_1d_rope_matches_native_nn_rope(traditional):
    """Numerical equivalence guard: explicit 0..L-1 positions must match nn.RoPE."""
    import mlx.nn as nn

    head_dim = 64
    base = 273768.0  # SmolVLM-256M rope_theta
    rng = np.random.default_rng(123)
    x = mx.array(rng.normal(0.0, 1.0, size=(1, 4, 37, head_dim)).astype(np.float32))
    native = nn.RoPE(head_dim, traditional=traditional, base=base)

    for offset in (0, 17):
        ref = native(x, offset=offset)
        pos = mx.arange(offset, offset + 37, dtype=mx.int32)[None, :]
        got = apply_1d_rope_with_positions(
            x, pos, dims=head_dim, base=base, traditional=traditional
        )
        mx.eval(ref, got)
        np.testing.assert_allclose(np.asarray(got), np.asarray(ref), atol=1e-5, rtol=1e-5)


def test_implicit_1d_rope_gapped_vs_contiguous_modes_and_lm_equivalence():
    """Verify gapped mode emits original 1D position_ids + rope_deltas and LM matches native RoPE."""
    input_ids, emb_out, mask, model_cfg = _make_multitile_prompt(
        n_tiles=2, tokens_per_tile=32, hidden_dim=64
    )
    orig_len = input_ids.shape[1]

    # Contiguous mode leaves position_ids=None, rope_deltas=None
    cfg_c = VisionPruningConfig(keep_ratio=0.5, position_mode="contiguous")
    ids_c, emb_c, _, _, stats_c = prune_visual_embeddings(
        input_ids, emb_out, model_cfg, mask=mask, config=cfg_c
    )
    assert stats_c is not None and stats_c.position_mode == "contiguous"
    assert emb_c.position_ids is None and emb_c.rope_deltas is None

    # Gapped mode emits original 1D indices + rope_deltas == n_dropped
    cfg_g = VisionPruningConfig(keep_ratio=0.5, position_mode="gapped")
    ids_g, emb_g, _, _, stats_g = prune_visual_embeddings(
        input_ids, emb_out, model_cfg, mask=mask, config=cfg_g
    )
    assert stats_g is not None and stats_g.position_mode == "gapped"
    assert emb_g.position_ids is not None
    assert emb_g.position_ids.shape == (1, ids_g.shape[1])
    pos_list = emb_g.position_ids[0].tolist()
    assert pos_list == sorted(pos_list) and len(set(pos_list)) == len(pos_list)
    assert pos_list[-1] == orig_len - 1  # trailing user prompt keeps original end index
    assert int(emb_g.rope_deltas.item()) == orig_len - ids_g.shape[1]

    # Full Idefics3 LM forward equivalence: explicit 0..L-1 == implicit native nn.RoPE
    tcfg = TextConfig(
        model_type="llama",
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=256,
        rope_theta=10000.0,
        rope_traditional=False,
    )
    lm = Idefics3LM(tcfg)
    toks = mx.array([[1, 5, 9, 12, 3, 7, 2, 8]], dtype=mx.int32)
    cache_ref = [KVCache() for _ in range(2)]
    cache_exp = [KVCache() for _ in range(2)]
    out_ref = lm(toks, cache=cache_ref).logits
    out_exp = lm(
        toks,
        cache=cache_exp,
        position_ids=mx.arange(toks.shape[1], dtype=mx.int32)[None, :],
        rope_deltas=mx.array([[0]], dtype=mx.int32),
    ).logits
    mx.eval(out_ref, out_exp)
    np.testing.assert_allclose(np.asarray(out_exp), np.asarray(out_ref), atol=1e-4, rtol=1e-4)

    # Decode step equivalence after prefill
    next_tok = mx.array([[4]], dtype=mx.int32)
    dec_ref = lm(next_tok, cache=cache_ref).logits
    dec_exp = lm(next_tok, cache=cache_exp).logits
    mx.eval(dec_ref, dec_exp)
    np.testing.assert_allclose(np.asarray(dec_exp), np.asarray(dec_ref), atol=1e-4, rtol=1e-4)


def test_internvl_lm_gapped_1d_rope_equivalence():
    """Verify internvl_chat LanguageModel explicit 1D RoPE matches native rotary_emb."""
    tcfg = InternVLTextConfig(
        model_type="qwen2",
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        vocab_size=256,
        rope_theta=1000000.0,
        rope_traditional=False,
    )
    lm = InternVLLM(tcfg)
    toks = mx.array([[3, 7, 11, 2, 9, 4, 8, 1]], dtype=mx.int32)
    c_ref = [KVCache() for _ in range(2)]
    c_exp = [KVCache() for _ in range(2)]
    out_ref = lm(toks, cache=c_ref).logits
    out_exp = lm(
        toks,
        cache=c_exp,
        position_ids=mx.arange(toks.shape[1], dtype=mx.int32)[None, :],
        rope_deltas=mx.array([[0]], dtype=mx.int32),
    ).logits
    mx.eval(out_ref, out_exp)
    np.testing.assert_allclose(np.asarray(out_exp), np.asarray(out_ref), atol=1e-4, rtol=1e-4)

    next_tok = mx.array([[6]], dtype=mx.int32)
    dec_ref = lm(next_tok, cache=c_ref).logits
    dec_exp = lm(next_tok, cache=c_exp).logits
    mx.eval(dec_ref, dec_exp)
    np.testing.assert_allclose(np.asarray(dec_exp), np.asarray(dec_ref), atol=1e-4, rtol=1e-4)
