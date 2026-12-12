"""The looped LM → music tokens → DiT → audio decoder pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from . import prompting
from .config import MODEL_ID, MODEL_TYPE, resolve_model
from .timeline import SAMPLE_RATE, Timeline


class Model:
    model_type = "ace_music"
    is_audio_generation_model = True

    @classmethod
    def supports_model(cls, model):
        from ...generate.music import is_music_generation_model

        return is_music_generation_model(model)

    @classmethod
    def from_model_id(cls, model=MODEL_ID, *, bits=8, loop_depth=None, revision=None):
        if bits not in (4, 8, 16):
            raise ValueError("bits must be 4, 8 or 16")
        if loop_depth is not None and loop_depth not in (1, 2, 3):
            raise ValueError("loop_depth must be 1, 2 or 3")
        if model.lower() in ("ace-music", MODEL_TYPE):
            model = MODEL_ID
        path = resolve_model(model, revision=revision)
        return cls(path, model_id=model, bits=bits, loop_depth=loop_depth)

    def __init__(self, path, *, model_id=MODEL_ID, bits=8, loop_depth=None):
        from transformers import AutoTokenizer

        from .audio_decoder import AceMusicFlashAudioDecoder
        from .dit import AceMusicFlashDiT
        from .language import Model as LanguageModel
        from .language import ModelArgs

        self.model_id, self.path, self.bits = model_id, Path(path), bits
        config = json.loads((self.path / "lm/config.json").read_text())
        args = ModelArgs.from_dict(
            {**config, "checkpoint": str(self.path / "lm"), "loop_depth": loop_depth}
        )
        self.language_model = LanguageModel(args)
        weights = mx.load(str(self.path / "lm/model.safetensors"))
        self.language_model.load_weights(
            list(self.language_model.sanitize(weights).items()), strict=True
        )
        del weights
        # Quantize physical layers once, before the loop creates shared logical visits.
        if bits != 16:
            nn.quantize(self.language_model, group_size=64, bits=bits)
        mx.eval(self.language_model.parameters())
        self.language_model._expand()
        self.language_model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.path / "lm", local_files_only=True
        )
        self.first, self.last = prompting.validate_music_tokenizer(self.tokenizer)
        self.stops = prompting.stop_token_ids(self.tokenizer)
        self.think_stops = prompting.cot_stop_token_ids(self.tokenizer)
        self.dit = AceMusicFlashDiT(self.path / "dit", text_bits=bits)
        self.decoder = AceMusicFlashAudioDecoder(self.path / "decoder")
        mx.clear_cache()

    def _sample(self, text, stage, *, seed, limit, progress=None):
        from ...generate.ar import generate_step
        from .sampling import make_logits_processor, make_sampler

        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) + limit > 24576:
            raise ValueError(
                "The prompt and requested generation exceed the 24576-token loop context"
            )
        model = self.language_model
        if stage == "music":
            model.set_head(
                allow=list(range(self.first, self.last + 1)) + sorted(self.stops)
            )
            temperature, top_k, top_p, penalty, window = 1.0, 100, 0.95, 1.2, 50
        elif stage == "abc":
            model.set_head(
                block=(
                    int(self.tokenizer.convert_tokens_to_ids("<|endoftext|>")),
                    self.last,
                )
            )
            temperature, top_k, top_p, penalty, window = 0.7, 30, 0.9, 1.005, 100
        else:
            model.set_head(block=(self.first, self.last))
            temperature, top_k, top_p, penalty, window = 1.0, 30, 0.9, 1.0, 0
        processors = [make_logits_processor(len(ids), penalty, window)]
        mx.random.seed(seed % 2**32)
        iterator = generate_step(
            mx.array([ids]),
            model,
            pixel_values=None,
            mask=None,
            max_tokens=limit,
            sampler=make_sampler(temperature, top_k, top_p),
            logits_processors=processors,
        )
        seen = []
        try:
            for index, (token, _) in enumerate(iterator):
                if progress and (index % 25 == 0 or index + 1 == limit):
                    progress(stage, index + 1, limit)
                if token in self.stops:
                    break
                seen.append(token)
                yield token
                if stage == "plan" and token in self.think_stops:
                    break
                if stage == "abc" and "</abc>" in self.tokenizer.decode(seen):
                    break
        finally:
            iterator.close()
            model.set_head()

    def _plan(self, request):
        user = prompting.prepare_user_prompt(request.prompt, request.lyrics)
        use_score = request.generate_score or bool(request.score)
        chat = prompting.build_chat_prompt(
            user + f"\n\n# Reference\nnone\nuse_abc: {str(use_score).lower()}"
        )
        for attempt in range(5):
            ids = list(
                self._sample(
                    chat,
                    "plan",
                    seed=prompting.cot_retry_seed(request.seed, attempt),
                    limit=1024,
                    progress=request.progress_callback,
                )
            )
            plan, complete = prompting.extract_cot(
                self.tokenizer.decode(ids, skip_special_tokens=False)
            )
            try:
                if not complete:
                    raise ValueError("The language model did not close the plan")
                plan = prompting.replace_cot_duration(
                    plan, request.duration, units_per_second=1
                )
                meta = prompting.parse_cot_metadata(plan)
                break
            except (TypeError, ValueError):
                if attempt == 4:
                    raise
        score = request.score
        if request.generate_score and not score:
            ids = list(
                self._sample(
                    chat + plan + "\n<abc>\n",
                    "abc",
                    seed=request.seed,
                    limit=8192,
                    progress=request.progress_callback,
                )
            )
            score = self.tokenizer.decode(ids, skip_special_tokens=False)
            if "</abc>" not in score:
                raise ValueError("The language model did not close the ABC score")
            score = score.split("</abc>", 1)[0].rstrip()
        suffix = f"\n<abc>\n{score}\n</abc>\n\n" if score else "\n\n"
        condition = {
            "caption": meta.get("caption") or request.prompt,
            "lyrics": request.lyrics or "[Instrumental]",
            "duration_seconds": request.duration,
            "bpm": meta.get("bpm"),
            "timesignature": meta.get("timesignature"),
            "keyscale": meta.get("keyscale"),
            "vocal_language": request.language or meta.get("language"),
        }
        return (
            chat + plan + suffix,
            condition,
            {"plan": plan, "score": score, "condition": condition},
        )

    def stream_generate(self, request):
        from ...generate.music import MusicGenerationChunk

        started = perf_counter()
        prefix, condition, metadata = self._plan(request)
        codes, timeline = [], Timeline()
        limit = prompting.code_generation_budget(request.duration)

        def render(closed):
            while (window := timeline.next_window(len(codes), closed)) is not None:
                if request.progress_callback:
                    request.progress_callback("denoise", window.start, limit)
                latent, _ = self.dit.generate(
                    codes[window.start : window.end],
                    condition,
                    mx.array(timeline.reference(window)),
                    seed=(request.seed + window.start) % 2**32,
                    redo=window.redo,
                    steps=request.steps,
                    scale=request.guidance,
                )
                if request.progress_callback:
                    request.progress_callback("decode", window.end, limit)
                pcm = self.decoder.decode(latent)
                begin, audio = timeline.accept(
                    window, np.asarray(latent), np.asarray(pcm)
                )
                if len(audio):
                    yield MusicGenerationChunk(
                        mx.array(audio), begin, SAMPLE_RATE, request.seed, metadata
                    )

        iterator = self._sample(
            prefix,
            "music",
            seed=request.seed + 1,
            limit=limit,
            progress=request.progress_callback,
        )
        try:
            for token in iterator:
                if not self.first <= token <= self.last:
                    raise RuntimeError(f"Unexpected token in the music stage: {token}")
                codes.append(token - self.first)
                yield from render(False)
        finally:
            iterator.close()
        if len(codes) < 2:
            raise RuntimeError(
                "The language model generated fewer than two music tokens"
            )
        yield from render(True)
        begin, audio = timeline.finish()
        metadata.update(
            music_tokens=codes, seconds=perf_counter() - started, weight_bits=self.bits
        )
        if len(audio):
            yield MusicGenerationChunk(
                mx.array(audio), begin, SAMPLE_RATE, request.seed, metadata
            )
