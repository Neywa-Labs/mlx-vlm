"""Loop recurrence, cache isolation, conditioning and streaming seam regressions."""

import json
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_vlm.models.ace_music import LoopConfig
from mlx_vlm.models.ace_music.conditions import Condition, format_condition
from mlx_vlm.models.ace_music.dit import _refiner_constants
from mlx_vlm.models.ace_music.language import Boundary, Head, Model, ModelArgs, _Loop
from mlx_vlm.models.ace_music.prompting import (
    build_chat_prompt,
    code_generation_budget,
    parse_cot_metadata,
    prepare_user_prompt,
    replace_cot_duration,
)
from mlx_vlm.models.ace_music.sampling import make_logits_processor, truncate_probs
from mlx_vlm.models.ace_music.solver import ab3
from mlx_vlm.models.ace_music.timeline import SAMPLES_PER_FRAME, Timeline


class TestAceMusic(unittest.TestCase):
    def setUp(self):
        mx.random.seed(0)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)
        loop = self.path / "loop"
        loop.mkdir()
        (loop / "config.json").write_text(
            json.dumps(
                {
                    "layout": [4, 4, 4],
                    "depth": 2,
                    "injection": "orthoinj",
                    "ortho_eps": 1e-6,
                }
            )
        )
        mx.save_safetensors(
            str(loop / "weights.safetensors"),
            {
                "projection.weight": mx.random.normal((32, 32)) * 0.1,
                "dt_bias": mx.array(0.1),
                "log_a": mx.array(0.0),
            },
        )
        mx.save_safetensors(
            str(loop / "initial_state.safetensors"),
            {
                "initial_state": mx.random.normal((32, 32)).astype(mx.bfloat16),
            },
        )

    def model(self, depth=2):
        args = ModelArgs(
            model_type="qwen3_5",
            checkpoint=str(self.path),
            loop_depth=depth,
            text_config={
                "model_type": "qwen3_5_text",
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 12,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 16,
                "vocab_size": 64,
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 128,
                "tie_word_embeddings": True,
                "linear_num_value_heads": 2,
                "linear_num_key_heads": 2,
                "linear_key_head_dim": 32,
                "linear_value_head_dim": 16,
                "linear_conv_kernel_dim": 4,
                "full_attention_interval": 4,
                "partial_rotary_factor": 0.5,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 0.5,
                },
            },
        )
        model = Model(args)
        model._expand()
        model.eval()
        return model

    def test_logical_visits_share_weights_but_not_caches(self):
        for depth in (1, 2, 3):
            with self.subTest(depth=depth):
                model = self.model(depth)
                self.assertEqual(len(model.layers), 8 + 4 * depth)
                if depth > 1:
                    self.assertIs(model.layers[4].layer, model.layers[8].layer)
                    self.assertIs(model.layers[5], model.layers[9])
                caches = model.make_cache()
                self.assertEqual(len({id(c) for c in caches}), len(caches))
                with self.assertRaises(RuntimeError):
                    model._expand()

    def test_chunked_and_token_decoding_match_full_forward(self):
        tokens = mx.array([[1, 5, 3, 8, 2, 6]])
        for depth in (1, 2, 3):
            with self.subTest(depth=depth):
                model = self.model(depth)
                full = model(tokens).logits
                mx.eval(full)
                cache = model.make_cache()
                parts = [model(tokens[:, :3], cache=cache).logits]
                parts.extend(
                    model(tokens[:, i : i + 1], cache=cache).logits for i in range(3, 6)
                )
                actual = mx.concatenate(parts, axis=1)
                mx.eval(actual)
                np.testing.assert_allclose(
                    np.asarray(actual), np.asarray(full), atol=2e-4, rtol=2e-4
                )
                self.assertEqual(cache[3].offset, 6)
                # A fresh call must not inherit the previous request's position or write vector.
                np.testing.assert_allclose(
                    np.asarray(model(tokens).logits),
                    np.asarray(full),
                    atol=1e-5,
                    rtol=1e-5,
                )

    def test_shared_generation_matches_manual_decode(self):
        from mlx_vlm.generate.ar import generate_step

        model = self.model()
        model.set_head(allow=[1, 3, 7])
        prompt = mx.array([[1, 5, 3, 8, 2, 6]])
        cache = model.make_cache()
        expected = []
        inputs = prompt
        for _ in range(4):
            token = model(inputs, cache=cache).logits[:, -1].argmax(-1)
            expected.append(token.item())
            inputs = token[:, None]
        for chunk_size in (2, 6):
            with self.subTest(prefill_step_size=chunk_size):
                actual = [
                    token
                    for token, _ in generate_step(
                        prompt,
                        model,
                        pixel_values=None,
                        mask=None,
                        max_tokens=4,
                        temperature=0,
                        prefill_step_size=chunk_size,
                    )
                ]
                self.assertEqual(actual, expected)
                self.assertTrue(set(actual) <= {1, 3, 7})

    def test_orthogonal_boundary_against_numpy(self):
        class Identity(nn.Module):
            def __call__(self, x, mask=None, cache=None):
                return x

        loop = _Loop(32, self.path / "loop")
        loop.start = 2
        hidden = mx.random.normal((1, 3, 32))
        actual = Boundary(Identity(), loop, first=True)(hidden)
        mx.eval(actual)
        write = (
            np.asarray(hidden)
            @ np.asarray(loop.projection.astype(mx.float32)).T
            * np.asarray(loop.scale.astype(mx.float32))
        )
        # Retention is rounded in BF16 before FP32 orthogonalization, as in the released model.
        retained = np.asarray((loop.initial[2:5] * loop.decay).astype(mx.float32))[None]
        coefficient = (retained * write).sum(-1, keepdims=True) / (
            (write * write).sum(-1, keepdims=True) + loop.ortho_eps
        )
        projected = (
            mx.array(retained - coefficient * write)
            .astype(mx.bfloat16)
            .astype(mx.float32)
        )
        expected = np.asarray(projected) + write
        np.testing.assert_allclose(np.asarray(actual), expected, atol=1e-5, rtol=1e-5)

    def test_restricted_head_dense_and_quantized(self):
        for quantized in (False, True):
            table = nn.Embedding(64, 64)
            if quantized:
                table = table.to_quantized(group_size=64, bits=8)
            head = Head(table)
            x = mx.random.normal((1, 2, 64))
            expected = table.as_linear(x)
            head.restrict(allow=[7, 2, 63])
            result = head.as_linear(x)
            np.testing.assert_allclose(
                np.asarray(result[..., [2, 7, 63]]),
                np.asarray(expected[..., [2, 7, 63]]),
                atol=1e-5,
                rtol=1e-5,
            )
            self.assertTrue(bool(mx.all(mx.isneginf(result[..., [0, 3, 62]]))))
            head.restrict()
            np.testing.assert_allclose(
                np.asarray(head.as_linear(x)),
                np.asarray(expected),
                atol=1e-5,
                rtol=1e-5,
            )

    def test_prompt_and_duration_rewrite(self):
        user = prepare_user_prompt("  Quiet piano  ", "[Verse]\r\n")
        self.assertIn("# Lyric\n[Instrumental]", user)
        self.assertIn("conditions:<|im_end|>", build_chat_prompt(user))
        plan = "<think>\nbpm: 80\ncaption: |\n  Piano in a quiet room.\nduration: 120\nlanguage: zxx\n</think>"
        replaced = replace_cot_duration(plan, 12.5, units_per_second=1)
        meta = parse_cot_metadata(replaced)
        self.assertEqual(meta["duration"], 12.5)
        self.assertEqual(meta["caption"], "Piano in a quiet room.")
        self.assertEqual(code_generation_budget(12.5), 312)
        caption, lyrics = format_condition(Condition("Piano", "[Instrumental]", 12.5))
        self.assertIn("duration: 13 seconds", caption)
        self.assertIn("# Languages\nzxx", lyrics)

    def test_missing_and_partial_refiner_fail(self):
        config = {"num_hidden_layers": 24, "hidden_size": 2048}
        with self.assertRaisesRegex(ValueError, "refiner"):
            _refiner_constants({}, config, bidirectional=True)
        with self.assertRaises(ValueError):
            _refiner_constants(
                {"layers.18.refiner_key": mx.zeros((16, 2048))},
                config,
                bidirectional=True,
            )

    def test_streaming_windows_have_no_gap_or_duplicate_samples(self):
        timeline = Timeline()
        total, committed = 850, []
        while (window := timeline.next_window(total, True)) is not None:
            reference = timeline.reference(window)
            latent = np.full((window.end - window.start, 128), 0.5, np.float32)
            latent[: window.locked] = reference[: window.locked]
            n = len(latent) * SAMPLES_PER_FRAME
            audio = np.broadcast_to(
                np.arange(
                    window.start * SAMPLES_PER_FRAME,
                    window.start * SAMPLES_PER_FRAME + n,
                    dtype=np.float32,
                )[:, None],
                (n, 2),
            ).copy()
            begin, pcm = timeline.accept(window, latent, audio)
            self.assertEqual(begin, sum(len(p) for p in committed))
            committed.append(pcm)
        begin, tail = timeline.finish()
        self.assertEqual(begin, sum(len(p) for p in committed))
        committed.append(tail)
        audio = np.concatenate(committed)
        self.assertEqual(len(audio), total * SAMPLES_PER_FRAME)
        np.testing.assert_allclose(
            audio[:, 0], np.arange(len(audio)), atol=0.125, rtol=0
        )

    def test_ab3_integrates_linear_velocity(self):
        result = ab3(
            0.0, [1.0, 0.8, 0.5, 0.0], lambda x, t, i, mid: t, lambda x, v, h: x - h * v
        )
        self.assertAlmostEqual(result, -0.5)

    def test_sampling_matches_numpy_topk_then_nucleus_with_ties(self):
        probs = np.array(
            [
                [0.05, 0.2, 0.2, 0.1, 0.2, 0.2, 0.05],
                [0.4, 0.3, 0.1, 0.1, 0.04, 0.03, 0.03],
            ],
            dtype=np.float32,
        )
        for top_k, top_p in ((3, 1.0), (3, 0.8), (0, 0.9)):
            expected = np.zeros_like(probs)
            for i, row in enumerate(probs):
                order = np.argsort(-row, kind="stable")[: top_k or len(row)]
                ordered = row[order]
                selected = np.cumsum(ordered) - ordered < top_p * ordered.sum()
                expected[i, order[selected]] = (
                    ordered[selected] / ordered[selected].sum()
                )
            np.testing.assert_allclose(
                np.asarray(truncate_probs(mx.array(probs), top_p, top_k)),
                expected,
                atol=1e-7,
            )

    def test_repetition_counts_occurrences_and_excludes_prompt(self):
        process = make_logits_processor(prompt_length=2, penalty=2.0, window=3)
        logits = mx.array([[8, -8, 8, 4]], dtype=mx.bfloat16)
        tokens = mx.array([3, 3, 1, 0, 0])
        # Token 0 appears twice, token 1 once; prompt-only token 3 is untouched.
        np.testing.assert_array_equal(
            np.asarray(process(tokens, logits)), [[2, -16, 8, 4]]
        )
        self.assertEqual(process(tokens[:2], logits).dtype, mx.float32)

    def test_invalid_loop_configuration(self):
        for kwargs in (
            {"depth": 4},
            {"ortho_eps": 0},
            {"layout": (1, 2)},
            {"injection": "unknown"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                LoopConfig(**kwargs)


if __name__ == "__main__":
    unittest.main()
