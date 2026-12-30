import inspect
from dataclasses import dataclass
from typing import Optional

from ..minicpmo.config import AudioConfig as MiniCPMOAudioConfig
from ..minicpmo.config import MiniCPMTTSConfig
from ..minicpmv4_7.config import ModelConfig as MiniCPMV4_7Config
from ..qwen3_5_moe.config import TextConfig


@dataclass
class AudioConfig(MiniCPMOAudioConfig):
    chunk_frames: Optional[int] = 50  # Encoder frames per one-second audio chunk.


@dataclass
class ModelConfig(MiniCPMV4_7Config):
    """MiniCPM-o 5.5: the MiniCPM-V 4.7 MoE stack with audio input and speech."""

    model_type: str = "minicpmo"
    text_model_type: str = "qwen3_5_moe_text"
    audio_config: Optional[AudioConfig] = None
    tts_config: Optional[MiniCPMTTSConfig] = None
    init_audio: bool = True
    init_tts: bool = True
    audio_pool_step: int = 5
    audio_chunk_length: float = 1.0
    # The checkpoint keeps these only in its tokenizer.
    image_token_id: Optional[int] = 248056
    video_token_id: Optional[int] = 248057
    image_start_id: Optional[int] = 248078
    image_end_id: Optional[int] = 248079
    slice_start_id: Optional[int] = 248088
    slice_end_id: Optional[int] = 248089
    newline_id: Optional[int] = 198

    @staticmethod
    def _parse_text_config(params):
        return TextConfig.from_dict(params)

    @classmethod
    def from_dict(cls, params):
        source = params
        # The text settings sit at the root, next to the omni model's own type.
        if not params.get("text_config"):
            fields = inspect.signature(TextConfig).parameters
            source["text_config"] = {k: v for k, v in params.items() if k in fields}
            source["text_config"]["model_type"] = params.get(
                "text_model_type", "qwen3_5_moe_text"
            )
        config = super().from_dict(source)
        audio, tts = source.get("audio_config"), source.get("tts_config")
        if audio:
            # Kept in the source too: load_model builds this part from it again.
            chunk = config.audio_chunk_length
            audio["chunk_frames"] = int(chunk * 50) if chunk > 0 else None
        config.audio_config = AudioConfig.from_dict(audio) if audio else None
        config.tts_config = MiniCPMTTSConfig.from_dict(tts) if tts else None
        if config.tts_config is not None:
            if config.tts_config.condition_type == "tokens_and_hidden_merge":
                # The 5.5 name for the 4.5 conditioning: token plus hidden state.
                config.tts_config.condition_type = "hidden_text_merge"
            norm = tts.get("normalize_projected_hidden_type", "l2_norm")
            if norm != "l2_norm":
                raise ValueError(f"Unsupported speech conditioning norm: {norm}")
        return config
