"""Text-to-music generation and contiguous 48 kHz stereo audio streaming."""

from __future__ import annotations

import json
import math
import secrets
import sys
import wave
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterator

import mlx.core as mx
import numpy as np

DEFAULT_MUSIC_MODEL = "ACE-Music/ACE-Music-V1-Flash"
DEFAULT_MUSIC_STEPS = 15


@dataclass
class MusicGenerationRequest:
    prompt: str
    lyrics: str = ""
    duration: float = 30.0
    seed: int | None = None
    steps: int = DEFAULT_MUSIC_STEPS
    guidance: float = 1.0
    generate_score: bool = False
    score: str | None = None
    language: str | None = None
    progress_callback: Callable[[str, int, int], None] | None = None

    def __post_init__(self):
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("An audio prompt is required")
        if not math.isfinite(self.duration) or not 1 <= self.duration <= 600:
            raise ValueError("duration must be finite and between 1 and 600 seconds")
        if type(self.steps) is not int or self.steps <= 0:
            raise ValueError("steps must be a positive integer")
        if not math.isfinite(self.guidance) or self.guidance <= 0:
            raise ValueError("guidance must be finite and positive")
        if self.seed is not None and (
            type(self.seed) is not int or not 0 <= self.seed < 2**32
        ):
            raise ValueError("seed must be an unsigned 32-bit integer")


@dataclass
class MusicGenerationChunk:
    audio: mx.array
    start_sample: int
    sample_rate: int
    seed: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class MusicGenerationResult:
    audio: mx.array
    sample_rate: int
    seed: int
    model: str
    metadata: dict[str, Any] = field(default_factory=dict)
    path: Path | None = None

    @property
    def duration(self):
        return self.audio.shape[0] / self.sample_rate

    def save(self, path: str | Path) -> Path:
        path = Path(path).expanduser()
        if not path.suffix:
            path = path.with_suffix(".wav")
        if path.suffix.lower() not in (".wav", ".flac"):
            raise ValueError("Audio output must be WAV or FLAC")
        audio = np.asarray(self.audio.astype(mx.float32))
        if audio.ndim != 2 or audio.shape[1] != 2 or not np.isfinite(audio).all():
            raise ValueError("Expected finite stereo audio with shape [samples, 2]")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() == ".flac":
            import soundfile as sf

            sf.write(path, audio, self.sample_rate, subtype="PCM_16")
        else:
            pcm = np.rint(np.clip(audio, -1, 1) * 32767).astype("<i2")
            with wave.open(str(path), "wb") as output:
                output.setnchannels(2)
                output.setsampwidth(2)
                output.setframerate(self.sample_rate)
                output.writeframes(pcm.tobytes())
        self.path = path
        return path


def is_music_generation_model(model: str | Path) -> bool:
    """Recognize music checkpoints locally, without importing optional model code."""
    if str(model).lower() in (
        DEFAULT_MUSIC_MODEL.lower(),
        "ace-music",
        "ace-music-v1-flash",
    ):
        return True
    path = Path(model).expanduser() / "config.json"
    if path.is_file():
        try:
            return json.loads(path.read_text()).get("model") == "ace-music-v1-flash"
        except (ValueError, OSError):
            return False
    return False


def load_music_generation_model(model=DEFAULT_MUSIC_MODEL, **kwargs):
    if sys.version_info < (3, 11):
        raise RuntimeError(
            "ACE Music requires Python 3.11+ and the mlx-vlm[music] extra"
        )
    from ..models.ace_music import Model

    if not Model.supports_model(str(model)):
        raise ValueError(f"Unsupported audio generation model: {model}")
    return Model.from_model_id(str(model), **kwargs)


def stream_generate_music(
    model, request: MusicGenerationRequest | str, **kwargs
) -> Iterator[MusicGenerationChunk]:
    if isinstance(request, str):
        request = MusicGenerationRequest(prompt=request, **kwargs)
    elif kwargs:
        request = replace(request, **kwargs)
    if request.seed is None:
        request = replace(request, seed=secrets.randbits(32))
    yield from model.stream_generate(request)


def generate_music(
    model, request: MusicGenerationRequest | str, *, output_path=None, **kwargs
):
    chunks = list(stream_generate_music(model, request, **kwargs))
    if not chunks:
        raise RuntimeError("The model generated no audio")
    end = 0
    for chunk in chunks:
        if chunk.start_sample != end:
            raise RuntimeError("Audio stream contains a gap or duplicate samples")
        end += chunk.audio.shape[0]
    audio = mx.concatenate([chunk.audio for chunk in chunks])
    mx.eval(audio)
    result = MusicGenerationResult(
        audio,
        chunks[0].sample_rate,
        chunks[0].seed,
        model.model_id,
        chunks[-1].metadata,
    )
    if output_path is not None:
        result.save(output_path)
    return result


def run_music_generation_cli(args):
    if getattr(args, "chat", False):
        raise ValueError("Music generation does not support --chat")
    lyrics = (
        Path(args.lyrics_file).read_text() if args.lyrics_file else (args.lyrics or "")
    )
    score = Path(args.score_file).read_text() if args.score_file else None
    prompt = " ".join(args.prompt) if isinstance(args.prompt, list) else args.prompt
    request = MusicGenerationRequest(
        prompt=prompt,
        lyrics=lyrics,
        duration=args.duration,
        seed=args.seed,
        steps=args.steps if args.steps is not None else DEFAULT_MUSIC_STEPS,
        guidance=args.guidance if args.guidance is not None else 1.0,
        generate_score=args.generate_score,
        score=score,
        language=args.language,
    )
    if args.verbose:

        def progress(stage, current, total):
            print(f"\r{stage}: {current}/{total}", end="", flush=True)

        request.progress_callback = progress
    model = load_music_generation_model(
        args.model, bits=args.weight_bits, loop_depth=args.loop_depth
    )
    result = generate_music(model, request)
    result.save(args.output or f"outputs/music-{result.seed}.wav")
    if args.verbose:
        print()
    print(
        f"Saved {result.path} ({result.duration:.2f}s, {result.sample_rate} Hz stereo, seed {result.seed})"
    )
    if args.metadata_output:
        path = Path(args.metadata_output).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {"seed": result.seed, **result.metadata}, indent=2, ensure_ascii=False
            )
        )
