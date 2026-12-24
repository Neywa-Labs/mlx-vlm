from dataclasses import dataclass, field
from typing import Optional, Union

from ..base import BaseModelConfig
from ..glm5_next.config import ModelConfig as Glm5NextConfig
from ..glm5_next.config import VisionConfig as Glm5NextVisionConfig


@dataclass
class TextConfig(BaseModelConfig):
    model_type: str = "glm_loop_text"
    vocab_size: int = 154880
    hidden_size: int = 6144
    intermediate_size: int = 12288
    moe_intermediate_size: int = 2048
    num_hidden_layers: int = 78
    num_attention_heads: int = 64
    num_key_value_heads: int = 64
    n_shared_experts: int = 1
    n_routed_experts: int = 256
    num_experts_per_tok: int = 8
    first_k_dense_replace: int = 3
    routed_scaling_factor: float = 2.5
    norm_topk_prob: bool = True
    topk_method: str = "noaux_tc"
    scoring_func: str = "sigmoid"
    n_group: int = 1
    topk_group: int = 1
    kv_lora_rank: int = 512
    q_lora_rank: int = 2048
    qk_rope_head_dim: int = 64
    qk_nope_head_dim: int = 192
    v_head_dim: int = 256
    attention_bias: bool = False
    rms_norm_eps: float = 1e-5
    max_position_embeddings: int = 1048576
    index_topk: int = 2048
    index_n_heads: int = 32
    index_head_dim: int = 128
    indexer_types: Optional[list[str]] = None
    mlp_layer_types: Optional[list[str]] = None
    loop_prelude_layers: int = 26
    loop_layers: int = 28
    loop_cycles: int = 2
    loop_coda_layers: int = 24
    loop_swa_window: int = 128
    num_nextn_predict_layers: int = 0
    pad_token_id: int = 154820
    eos_token_id: Optional[Union[int, list[int]]] = None
    position_embedding_type: str = "mrope-interleave"
    rope_interleave: bool = True
    indexer_rope_interleave: bool = True
    rope_parameters: dict = field(
        default_factory=lambda: {
            "rope_type": "default",
            "rope_theta": 8000000,
            "mrope_section": [8, 12, 12],
        }
    )

    def __post_init__(self):
        if (
            self.loop_prelude_layers + self.loop_layers + self.loop_coda_layers
            != self.num_hidden_layers
        ):
            raise ValueError("GLM loop regions must cover all physical layers.")
        if (
            min(
                self.loop_cycles,
                self.loop_layers,
                self.loop_swa_window,
                self.index_topk,
            )
            < 1
        ):
            raise ValueError("GLM loop sizes and index_topk must be positive.")
        if (
            self.position_embedding_type != "mrope-interleave"
            or not self.rope_interleave
            or not self.indexer_rope_interleave
            or self.rope_parameters.get("rope_type", "default") != "default"
            or self.rope_parameters.get("partial_rotary_factor", 1) != 1
        ):
            raise ValueError(
                "GLM loop requires interleaved, full-dimension default M-RoPE."
            )
        sections = self.rope_parameters["mrope_section"]
        if (
            len(sections) != 3
            or min(sections) < 1
            or sum(sections) * 2 != self.qk_rope_head_dim
        ):
            raise ValueError(
                "mrope_section must partition the rotary pairs into three axes."
            )
        if self.index_head_dim < self.qk_rope_head_dim or self.index_head_dim & (
            self.index_head_dim - 1
        ):
            raise ValueError(
                "index_head_dim must be a power of two covering the rotary channels."
            )
        if self.num_attention_heads != self.num_key_value_heads:
            raise ValueError("GLM loop requires equal query and key/value head counts.")
        if self.scoring_func != "sigmoid" or self.topk_method != "noaux_tc":
            raise ValueError("Unsupported GLM loop router.")
        if self.indexer_types is None:
            self.indexer_types = [
                "full" if i < 3 or i % 4 == 2 else "shared"
                for i in range(self.num_hidden_layers)
            ]
        if self.mlp_layer_types is None:
            self.mlp_layer_types = [
                "dense" if i < self.first_k_dense_replace else "sparse"
                for i in range(self.num_hidden_layers)
            ]
        if (
            len(self.indexer_types) != self.num_hidden_layers
            or self.indexer_types[0] != "full"
            or set(self.indexer_types) - {"full", "shared"}
        ):
            raise ValueError("Invalid physical indexer layout.")
        if len(self.mlp_layer_types) != self.num_hidden_layers or set(
            self.mlp_layer_types
        ) - {"dense", "sparse"}:
            raise ValueError("Invalid physical MLP layout.")

    @property
    def effective_num_hidden_layers(self):
        return self.num_hidden_layers + (self.loop_cycles - 1) * self.loop_layers


@dataclass
class VisionConfig(Glm5NextVisionConfig):
    model_type: str = "glm_loop_vision"
    out_hidden_size: int = 6144
    swiglu_limit: Optional[float] = None


@dataclass
class ModelConfig(Glm5NextConfig):
    model_type: str = "glm_loop"
    text_config: Optional[TextConfig] = None
    vision_config: Optional[VisionConfig] = None

    def __post_init__(self):
        if not isinstance(self.text_config, TextConfig):
            self.text_config = TextConfig.from_dict(self.text_config)
        if not isinstance(self.vision_config, VisionConfig):
            self.vision_config = VisionConfig.from_dict(self.vision_config)
        super().__post_init__()
