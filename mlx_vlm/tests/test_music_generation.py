import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import pytest

from mlx_vlm.generate.music import (
    MusicGenerationChunk,
    MusicGenerationRequest,
    MusicGenerationResult,
    generate_music,
    stream_generate_music,
)


class TestMusicGeneration(unittest.TestCase):
    def test_invalid_requests(self):
        for values in (
            {"prompt": ""},
            {"duration": float("nan")},
            {"duration": 601},
            {"steps": 0},
            {"seed": -1},
            {"guidance": float("inf")},
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                MusicGenerationRequest(**{"prompt": "piano", **values})

    def test_stream_assembly_and_seed(self):
        class FakeModel:
            model_id = "test"

            def stream_generate(self, request):
                yield MusicGenerationChunk(mx.ones((3, 2)), 0, 48000, request.seed)
                yield MusicGenerationChunk(
                    mx.zeros((2, 2)), 3, 48000, request.seed, {"done": True}
                )

        result = generate_music(FakeModel(), "piano", seed=42)
        self.assertEqual(result.audio.shape, (5, 2))
        self.assertEqual(result.seed, 42)
        self.assertEqual(result.metadata, {"done": True})
        request = MusicGenerationRequest("piano")
        chunks = list(stream_generate_music(FakeModel(), request))
        self.assertIsNone(request.seed)
        self.assertIsInstance(chunks[0].seed, int)

    def test_rejects_audio_gaps(self):
        class FakeModel:
            model_id = "test"

            def stream_generate(self, request):
                yield MusicGenerationChunk(mx.zeros((2, 2)), 1, 48000, 0)

        with self.assertRaisesRegex(RuntimeError, "gap"):
            generate_music(FakeModel(), "piano")

    def test_wav_has_correct_format_and_clips_without_wrapping(self):
        result = MusicGenerationResult(
            mx.array([[-2.0, 2.0], [0.0, 0.5]]), 48000, 0, "test"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = result.save(Path(directory) / "audio.wav")
            with wave.open(str(path)) as audio:
                self.assertEqual(
                    (audio.getnchannels(), audio.getframerate(), audio.getnframes()),
                    (2, 48000, 2),
                )
                self.assertEqual(audio.readframes(1), b"\x01\x80\xff\x7f")

    def test_cli_dispatches_audio(self):
        from mlx_vlm.generate.dispatch import main, parse_arguments

        argv = [
            "mlx_vlm.generate",
            "--output-modality",
            "audio",
            "--model",
            "ace-music",
            "--prompt",
            "piano",
            "--duration",
            "8",
            "--weight-bits",
            "4",
        ]
        with patch("sys.argv", argv):
            args = parse_arguments()
            self.assertEqual(args.duration, 8)
            self.assertEqual(args.weight_bits, 4)
            with patch("mlx_vlm.generate.dispatch.run_music_generation_cli") as run:
                main()
                self.assertEqual(run.call_args.args[0].output_modality, "audio")

    def test_cancellation_closes_sampler_and_restores_head(self):
        pytest.importorskip("mlx_lm", minversion="0.32.2")
        from mlx_vlm.models.ace_music.pipeline import Model

        calls, closed = [], []
        model = Model.__new__(Model)
        model.first, model.last, model.stops = 10, 15, {16}
        model.tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: [1, 2])
        model.language_model = SimpleNamespace(
            set_head=lambda **kwargs: calls.append(kwargs)
        )

        def fake_step(*args, **kwargs):
            try:
                yield 10, mx.zeros((17,))
                yield 11, mx.zeros((17,))
            finally:
                closed.append(True)

        with patch("mlx_lm.generate.generate_step", fake_step):
            iterator = model._sample("piano", "music", seed=0, limit=2)
            self.assertEqual(next(iterator), 10)
            self.assertIn("allow", calls[-1])
            iterator.close()
        self.assertEqual(closed, [True])
        self.assertEqual(calls[-1], {})


if __name__ == "__main__":
    unittest.main()
