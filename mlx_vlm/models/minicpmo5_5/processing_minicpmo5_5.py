"""NumPy/Pillow preprocessing for MiniCPM-o 5.5, without PyTorch."""

import json
import math
import re
from pathlib import Path

import numpy as np
from transformers import WhisperFeatureExtractor

from ..base import install_auto_processor_patch
from ..minicpmo.processing_minicpmo import MiniCPMOProcessor
from ..minicpmv4_6.processing_minicpmv4_6 import _extract_hf_from_pretrained_kwargs
from ..minicpmv4_7.processing_minicpmv4_7 import MiniCPMV4_7Processor

IMAGE_MARKER = re.compile(r"\(<image>\./</image>\)|<image>(?:\./</image>)?")
AUDIO_MARKER = re.compile(r"<audio>\./</audio>|<audio>")
SAMPLE_RATE = 16000
MAX_AUDIO_SECONDS = 30  # Whisper window; longer audio is encoded in pieces.


class MiniCPMO5_5Processor(MiniCPMV4_7Processor):
    model_type = "minicpmo"
    supports_multiple_audio = True
    _AUDIO_MARKER_PATTERN = AUDIO_MARKER
    _count_audio_markers = classmethod(MiniCPMOProcessor._count_audio_markers.__func__)
    _normalize_audios = MiniCPMOProcessor._normalize_audios
    _inject_audio_placeholders = MiniCPMOProcessor._inject_audio_placeholders
    prepare_audio_generation = MiniCPMOProcessor.prepare_audio_generation

    audio_pool_step = 5
    # Set after construction: the parent processor has no audio component.
    feature_extractor = None

    @property
    def additional_eos_token_ids(self):
        # The model ends an answer to audio with this token, as in its own chat().
        return [self.tokenizer.convert_tokens_to_ids("<|tts_eos|>")]

    def _audio_tokens(self, samples):
        frames = (
            math.ceil(max(samples, 1) / self.feature_extractor.hop_length) - 1
        ) // 2 + 1
        return max(1, (frames - self.audio_pool_step) // self.audio_pool_step + 1)

    def _audio_inputs(self, batched_audios):
        """Mel features per piece, frame counts per sample, tokens per audio."""
        mels, lengths, counts = [], [], []
        window = MAX_AUDIO_SECONDS * SAMPLE_RATE
        for audios in batched_audios:
            sample_lengths, sample_counts = [], []
            for audio in audios:
                audio = np.asarray(audio, dtype=np.float32)
                if audio.ndim > 1:
                    audio = audio.mean(axis=-1)
                tokens = 0
                for start in range(0, max(len(audio), 1), window):
                    piece = audio[start : start + window]
                    # Shorter than one audio token: fill up with silence.
                    shortest = (
                        2 * self.audio_pool_step * self.feature_extractor.hop_length
                    )
                    piece = np.pad(piece, (0, max(shortest - len(piece), 0)))
                    out = self.feature_extractor(
                        piece,
                        sampling_rate=SAMPLE_RATE,
                        return_attention_mask=True,
                        padding="max_length",
                        return_tensors="np",
                    )
                    frames = int(out["attention_mask"][0].sum())
                    mels.append(out["input_features"][0, :, :frames])
                    sample_lengths.append(frames)
                    tokens += self._audio_tokens(len(piece))
                sample_counts.append(tokens)
            lengths.append(sample_lengths)
            counts.append(sample_counts)
        if not mels:
            return None, lengths, counts
        features = np.zeros(
            (len(mels), mels[0].shape[0], max(m.shape[1] for m in mels)), np.float32
        )
        for row, mel in zip(features, mels):
            row[:, : mel.shape[1]] = mel
        return features, lengths, counts

    def __call__(self, text=None, images=None, audios=None, audio=None, **kwargs):
        texts = self._normalize_text(text)
        batched = self._normalize_audios(
            audios if audios is not None else audio, len(texts), texts
        )
        features, lengths, counts = self._audio_inputs(batched)
        prompts = []
        for prompt, sample in zip(texts, counts):
            prompt = IMAGE_MARKER.sub("<|image_pad|>", prompt)
            prompts.append(
                self._inject_audio_placeholders(
                    prompt,
                    [f"<|audio_start|>{'<unk>' * n}<|audio_end|>" for n in sample],
                )
            )
        result = super().__call__(text=prompts, images=images, **kwargs)
        if features is not None:
            start, end = (
                self.tokenizer.convert_tokens_to_ids(t)
                for t in ("<|audio_start|>", "<|audio_end|>")
            )
            result["audio_features"] = features
            result["audio_feature_lens"] = lengths
            result["audio_bounds"] = [
                np.stack(
                    [np.flatnonzero(row == start) + 1, np.flatnonzero(row == end)], -1
                )
                for row in np.asarray(result["input_ids"])
            ]
        return result

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        processor = super().from_pretrained(pretrained_model_name_or_path, **kwargs)
        hf_kwargs = _extract_hf_from_pretrained_kwargs(kwargs)
        processor.feature_extractor = WhisperFeatureExtractor.from_pretrained(
            pretrained_model_name_or_path, **hf_kwargs
        )
        return processor

    def save_pretrained(self, save_directory, **kwargs):
        saved = super().save_pretrained(save_directory, **kwargs)
        path = Path(saved[0])
        config = json.loads(path.read_text())
        # The parent only knows pictures and video.
        config["feature_extractor"] = {
            key: value
            for key, value in self.feature_extractor.to_dict().items()
            if key != "mel_filters"
        }
        path.write_text(json.dumps(config, indent=2) + "\n")
        return saved


install_auto_processor_patch("minicpmo5_5", MiniCPMO5_5Processor)
