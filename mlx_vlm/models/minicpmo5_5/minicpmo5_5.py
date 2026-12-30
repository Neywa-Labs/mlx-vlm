import mlx.core as mx
import numpy as np

from ..base import InputEmbeddingsFeatures
from ..minicpmo.audio import AudioModel, AudioProjector, check_conv1d_weight_shape
from ..minicpmo.minicpmo import Model as MiniCPMOModel
from ..minicpmo.tts import MiniCPMTTS, sanitize_tts_weights
from ..minicpmv4_7.minicpmv4_7 import Model as MiniCPMV4_7Model
from .config import ModelConfig
from .processing_minicpmo5_5 import MiniCPMO5_5Processor  # noqa: F401

# Checkpoint prefixes that differ from MiniCPM-V 4.7 only by name.
VISION_LANGUAGE_PREFIXES = {
    "llm.model.": "model.language_model.",
    "llm.lm_head.": "lm_head.",
    "vpm.": "model.vision_tower.",
    "resampler.": "model.merger.",
}


class Model(MiniCPMV4_7Model, MiniCPMOModel):
    """Vision and language from MiniCPM-V 4.7, audio and speech from MiniCPM-o."""

    min_speech_tokens = 0
    speech_end_tokens = ("<|tts_eos|>", "<|im_end|>", "<|endoftext|>")

    def __init__(self, config: ModelConfig):
        MiniCPMV4_7Model.__init__(self, config)
        self.audio_tower = None
        self.audio_projection_layer = None
        self.tts = None
        if config.init_audio and config.audio_config is not None:
            self.audio_tower = AudioModel(config.audio_config)
            self.audio_projection_layer = AudioProjector(
                in_dim=config.audio_config.encoder_ffn_dim // 4,
                out_dim=config.text_config.hidden_size,
            )
        if config.init_tts and config.tts_config is not None:
            self.tts = MiniCPMTTS(config.tts_config)

    @property
    def quant_predicate(self):
        vision_language = MiniCPMV4_7Model.quant_predicate.fget(self)

        def predicate(path, module):
            # Audio and speech are a few percent of the weights: keep them exact.
            if path.startswith(("audio_tower", "audio_projection_layer", "tts")):
                return False
            return vision_language(path, module)

        return predicate

    def sanitize(self, weights):
        vision_language, audio, speech = {}, {}, {}
        for key, value in weights.items():
            if key.startswith("tts."):
                # Speaker channel norms are unused: the checkpoint has no speaker slot
                # and normalizes the semantic projection by L2.
                if not key.startswith(
                    ("tts.projector_semantic_norm.", "tts.projector_spk_norm.")
                ):
                    speech[key] = value
            elif key.startswith(("apm.", "audio_tower.")):
                key = "audio_tower." + key.split(".", 1)[1]
                if key.endswith(("conv1.weight", "conv2.weight")):
                    if not check_conv1d_weight_shape(value):
                        value = value.transpose(0, 2, 1)
                audio[key] = value
            elif key.startswith("audio_projection_layer."):
                audio[key] = value
            else:
                for source, target in VISION_LANGUAGE_PREFIXES.items():
                    if key.startswith(source):
                        key = target + key[len(source) :]
                        break
                vision_language[key] = value
        weights = MiniCPMV4_7Model.sanitize(self, vision_language)
        if self.audio_tower is not None:
            weights.update(audio)
        if self.tts is not None:
            weights.update(sanitize_tts_weights(speech))
        return weights

    def get_input_embeddings(self, input_ids, pixel_values=None, **kwargs):
        features = MiniCPMV4_7Model.get_input_embeddings(
            self, input_ids, pixel_values, **kwargs
        )
        audio_features = kwargs.get("audio_features")
        if audio_features is None or np.asarray(audio_features).size == 0:
            return features

        segments = self.get_audio_embedding(
            audio_features, kwargs.get("audio_feature_lens")
        )
        rows = []
        for row, bounds, parts in zip(
            features.inputs_embeds, kwargs["audio_bounds"], segments
        ):
            bounds = np.asarray(bounds, dtype=np.int32).reshape(-1, 2)
            if len(parts) == 0 and len(bounds) == 0:
                rows.append(row)
                continue
            index = np.concatenate([np.arange(*bound) for bound in bounds])
            merged = mx.concatenate(list(parts), axis=0).astype(row.dtype)
            if merged.shape[0] != len(index):
                raise ValueError(
                    "MiniCPM-o audio features do not match their placeholders: "
                    f"features={merged.shape[0]} placeholders={len(index)}."
                )
            row[mx.array(index)] = merged
            rows.append(row)
        return InputEmbeddingsFeatures(
            inputs_embeds=mx.stack(rows),
            position_ids=features.position_ids,
            rope_deltas=features.rope_deltas,
        )
