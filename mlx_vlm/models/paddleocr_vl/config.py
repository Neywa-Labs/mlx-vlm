import inspect
from dataclasses import dataclass, field
from typing import Dict, Optional, Union

from ..base import BaseModelConfig


@dataclass
class VisionConfig(BaseModelConfig):
    model_type: str = "paddleocr_vl"
    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_hidden_layers: int = 27
    num_attention_heads: int = 16
    num_channels: int = 3
    image_size: int = 384
    patch_size: int = 14
    hidden_act: str = "gelu_pytorch_tanh"
    layer_norm_eps: float = 1e-6
    attention_dropout: float = 0.0
    spatial_merge_size: int = 2


@dataclass
class TextConfig(BaseModelConfig):
    model_type: str = "paddleocr_vl"
    hidden_size: int = 1024
    num_hidden_layers: int = 18
    intermediate_size: int = 3072
    num_attention_heads: int = 16
    rms_norm_eps: float = 1e-05
    vocab_size: int = 103424
    num_key_value_heads: Optional[int] = 2
    max_position_embeddings: Optional[int] = 131072
    rope_theta: float = 500000.0
    rope_traditional: bool = False
    rope_scaling: Optional[Dict[str, Union[float, str]]] = None
    use_cache: bool = True
    hidden_act: str = "silu"
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    use_bias: bool = False
    head_dim: int = 128
    rope_parameters: Dict = None
    rope_scaling: Dict = field(
        default_factory=lambda: {
            "rope_type": "default",
            "type": "default",
            "mrope_section": [16, 24, 24],
        }
    )

    def __post_init__(self):
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads

        if self.rope_scaling:
            required_keys = {"mrope_section", "type"}
            if not all(key in self.rope_scaling for key in required_keys):
                raise ValueError(f"rope_scaling must contain keys {required_keys}")

            if not self.rope_scaling["type"] in ["mrope", "default"]:
                raise ValueError(f"rope_scaling type must be 'mrope' or 'default'")


@dataclass
class ModelConfig(BaseModelConfig):
    text_config: TextConfig
    vision_config: VisionConfig
    model_type: str = "paddleocr_vl"
    ignore_index: int = -100
    image_token_id: int = 100295
    video_token_id: int = 100296
    vision_start_token_id: int = 101305
    vision_end_token_id: int = 101306
    eos_token_id: int = 2

    def __post_init__(self):
        if isinstance(self.text_config, dict):
            self.text_config = TextConfig.from_dict(self.text_config)
        if isinstance(self.vision_config, dict):
            self.vision_config = VisionConfig.from_dict(self.vision_config)

    @classmethod
    def from_dict(cls, params):
        text_config = params.get("text_config")
        if isinstance(text_config, dict):
            # Hugging Face configs keep text fields in a nested dictionary.
            # Retain those values while allowing older flat fields to fill
            # any missing entries.
            text_fields = inspect.signature(TextConfig).parameters
            flat_text_config = {
                key: value
                for key, value in params.items()
                if key != "vision_config" and key in text_fields
            }
            text_config = {**flat_text_config, **text_config}
        elif not isinstance(text_config, TextConfig):
            # Legacy MLX configs store text fields at the root.
            text_config = {
                key: value
                for key, value in params.items()
                if key != "vision_config"
            }

        # Keep the merged dictionary in params for loaders that refresh module
        # configs from the original JSON after this method returns.
        params["text_config"] = text_config

        vision_config = params.get("vision_config")
        if not isinstance(vision_config, VisionConfig):
            vision_config = vision_config or {}
            params["vision_config"] = vision_config

        config_params = dict(params)
        config_params["text_config"] = (
            text_config
            if isinstance(text_config, TextConfig)
            else TextConfig.from_dict(text_config)
        )
        config_params["vision_config"] = (
            vision_config
            if isinstance(vision_config, VisionConfig)
            else VisionConfig.from_dict(vision_config)
        )

        return cls(
            **{
                k: v
                for k, v in config_params.items()
                if k in inspect.signature(cls).parameters
            }
        )
