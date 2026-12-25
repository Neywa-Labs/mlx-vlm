from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

from ..base import BaseModelConfig

_SPARSE_LAYER_TYPE = "deepseek_sparse_attention"
_SLIDING_LAYER_TYPE = "sliding_attention"
_DEFAULT_ROPE_THETA = {
    _SPARSE_LAYER_TYPE: 10000000.0,
    _SLIDING_LAYER_TYPE: 10000.0,
}
_DEFAULT_MROPE_SECTION = [12, 10, 10]


def _normalize_layer_type(layer_type: str) -> str:
    if layer_type in (
        "indexed_attention",
        "deepseek_sparse_attention",
        "full_attention",
    ):
        return _SPARSE_LAYER_TYPE
    if layer_type == _SLIDING_LAYER_TYPE:
        return _SLIDING_LAYER_TYPE
    raise ValueError(f"Unsupported HYV4-Flash layer type: {layer_type!r}")


@dataclass
class TextConfig(BaseModelConfig):
    model_type: str = "hy_v4_flash"
    vocab_size: int = 120832
    hidden_size: int = 3072
    intermediate_size: int = 13824
    moe_intermediate_size: int = 1536
    routed_expert_hidden_size: int = 1536
    num_hidden_layers: int = 42
    num_attention_heads: int = 32
    num_key_value_heads: int = 32
    swa_num_attention_heads: int = 64
    swa_qk_nope_head_dim: Optional[int] = None
    swa_qk_rope_head_dim: Optional[int] = None
    swa_v_head_dim: Optional[int] = None
    swa_pattern: Optional[List[int]] = None
    layer_types: Optional[List[str]] = None
    mlp_layer_types: Optional[List[str]] = None
    first_k_dense_replace: int = 1
    n_routed_experts: int = 512
    n_shared_experts: int = 1
    num_experts_per_tok: int = 16
    routed_scaling_factor: float = 3.998
    norm_topk_prob: bool = True
    n_group: int = 1
    topk_group: int = 1
    moe_router_enable_expert_bias: bool = True
    moe_router_use_sigmoid: bool = True
    swiglu_limit: float = 10.0
    q_lora_rank: int = 1024
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 192
    qk_rope_head_dim: int = 64
    v_head_dim: int = 256
    head_dim: int = 64
    attention_bias: bool = False
    gated_mla: bool = True
    learnable_sink: bool = True
    learnable_sink_init: float = 0.0
    sandwich_norm: bool = True
    dsa_skip_attn_post_norm: bool = False
    sliding_window: int = 512
    window_size: Optional[List[int]] = None
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = 1e-5
    rope_parameters: Optional[Dict[str, Any]] = None
    rope_theta: Optional[float] = None
    rope_scaling: Optional[Dict[str, Any]] = None
    hc_mult: int = 4
    hc_eps: float = 1e-6
    hc_magnitude: float = 2.0
    enable_ihc: bool = True
    enable_lm_head_fp32: bool = True
    tie_word_embeddings: bool = False
    use_compressed_indexer: bool = True
    index_head_dim: int = 128
    index_n_heads: int = 16
    index_topk: int = 2048
    compressed_indexer_compress_ratio: int = 4
    compressed_indexer_head_dim: Optional[int] = None
    compressed_indexer_num_attention_heads: Optional[int] = None
    compressed_indexer_candidate_topk: Optional[int] = None
    compressed_indexer_group_topk: Optional[int] = None
    compressed_indexer_key_pooling: str = "gated"
    compressed_indexer_skip_fine_select: bool = True
    engram_layer_ids: Optional[List[int]] = None
    engram_layer_head_vocab_sizes: Optional[Dict[str, List[List[int]]]] = None
    engram_max_ngram_size: int = 3
    engram_n_embed_per_ngram: int = 768
    engram_n_head_per_ngram: int = 8
    engram_pad_id: int = 120002
    engram_seed: int = 0
    engram_lookup_table_size: int = 120818
    engram_vocab_size: Optional[List[int]] = None
    bos_token_id: Optional[int] = 120000
    eos_token_id: Optional[Union[int, List[int]]] = 120025
    pad_token_id: Optional[int] = 120002
    image_token_id: int = 120120
    video_token_id: int = 120124

    @classmethod
    def from_dict(cls, params):
        if not params:
            return cls()
        normalized = dict(params)
        aliases = {
            "moe_hidden_size": "routed_expert_hidden_size",
            "index_kpool": "compressed_indexer_compress_ratio",
            "ple_layer_ids": "engram_layer_ids",
            "ngram_size": "engram_max_ngram_size",
            "heads_per_ngram": "engram_n_head_per_ngram",
            "ple_embed_dim_per_ngram": "engram_n_embed_per_ngram",
            "ple_layer_head_vocab_sizes": "engram_layer_head_vocab_sizes",
            "ple_pad_id": "engram_pad_id",
            "seed": "engram_seed",
            "ple_lookup_table_size": "engram_lookup_table_size",
        }
        for src, dst in aliases.items():
            if src in normalized and dst not in normalized:
                normalized[dst] = normalized[src]
        return super().from_dict(normalized)

    def __post_init__(self):
        if self.swa_pattern is not None:
            if len(self.swa_pattern) != self.num_hidden_layers:
                raise ValueError(
                    f"`swa_pattern` length ({len(self.swa_pattern)}) must match "
                    f"`num_hidden_layers` ({self.num_hidden_layers})."
                )
            self.swa_pattern = [int(v) for v in self.swa_pattern]
            if self.layer_types is None:
                self.layer_types = [
                    _SLIDING_LAYER_TYPE if flag else _SPARSE_LAYER_TYPE
                    for flag in self.swa_pattern
                ]
            else:
                self.layer_types = [
                    _normalize_layer_type(lt) for lt in self.layer_types
                ]
        elif self.layer_types is not None:
            if len(self.layer_types) != self.num_hidden_layers:
                raise ValueError(
                    f"`layer_types` length ({len(self.layer_types)}) must match "
                    f"`num_hidden_layers` ({self.num_hidden_layers})."
                )
            self.layer_types = [_normalize_layer_type(lt) for lt in self.layer_types]
            self.swa_pattern = [
                1 if lt == _SLIDING_LAYER_TYPE else 0 for lt in self.layer_types
            ]
        else:
            self.layer_types = [
                (
                    _SPARSE_LAYER_TYPE
                    if idx < 2 or (idx - 1) % 4 == 0
                    else _SLIDING_LAYER_TYPE
                )
                for idx in range(self.num_hidden_layers)
            ]
            self.swa_pattern = [
                1 if lt == _SLIDING_LAYER_TYPE else 0 for lt in self.layer_types
            ]

        if self.mlp_layer_types is None:
            dense_count = min(self.first_k_dense_replace, self.num_hidden_layers)
            self.mlp_layer_types = ["dense"] * dense_count + ["sparse"] * (
                self.num_hidden_layers - dense_count
            )
        elif len(self.mlp_layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"`mlp_layer_types` length ({len(self.mlp_layer_types)}) must match "
                f"`num_hidden_layers` ({self.num_hidden_layers})."
            )

        if self.swa_qk_nope_head_dim is None:
            self.swa_qk_nope_head_dim = self.qk_nope_head_dim
        if self.swa_qk_rope_head_dim is None:
            self.swa_qk_rope_head_dim = self.qk_rope_head_dim
        if self.swa_v_head_dim is None:
            self.swa_v_head_dim = self.v_head_dim

        # Normalize dual rope_parameters for sparse and sliding layers.
        raw_rope = dict(self.rope_parameters or {})
        normalized_rope: Dict[str, Dict[str, Any]] = {}
        for key, value in raw_rope.items():
            if value is None:
                continue
            normalized_rope[_normalize_layer_type(key)] = dict(value)
        for layer_type in (_SPARSE_LAYER_TYPE, _SLIDING_LAYER_TYPE):
            entry = normalized_rope.setdefault(layer_type, {})
            entry.setdefault("rope_type", "default")
            if "rope_theta" not in entry:
                entry["rope_theta"] = (
                    float(self.rope_theta)
                    if self.rope_theta is not None
                    else _DEFAULT_ROPE_THETA[layer_type]
                )
            entry.setdefault("mrope_section", list(_DEFAULT_MROPE_SECTION))
            entry.setdefault("mrope_interleaved", True)
        if self.rope_scaling is not None:
            normalized_rope[_SPARSE_LAYER_TYPE].update(self.rope_scaling)
        self.rope_parameters = normalized_rope

        if self.compressed_indexer_compress_ratio < 1:
            raise ValueError(
                "`compressed_indexer_compress_ratio` must be positive, got "
                f"{self.compressed_indexer_compress_ratio}."
            )
        if self.indexer_topk % self.compressed_indexer_compress_ratio != 0:
            raise ValueError(
                f"`index_topk` ({self.indexer_topk}) must be divisible by "
                f"`compressed_indexer_compress_ratio` ({self.compressed_indexer_compress_ratio})."
            )

        if self.engram_layer_ids is not None:
            self.engram_layer_ids = [int(i) for i in self.engram_layer_ids]
            if self.engram_layer_head_vocab_sizes is not None:
                self.engram_layer_head_vocab_sizes = {
                    str(k): [[int(x) for x in order] for order in v]
                    for k, v in self.engram_layer_head_vocab_sizes.items()
                }
            num_orders = self.engram_max_ngram_size - 1
            for layer_id in self.engram_layer_ids:
                sizes = (self.engram_layer_head_vocab_sizes or {}).get(str(layer_id))
                if (
                    not isinstance(sizes, list)
                    or len(sizes) != num_orders
                    or any(
                        not isinstance(order, list)
                        or len(order) != self.engram_n_head_per_ngram
                        for order in sizes
                    )
                ):
                    raise ValueError(
                        f"`engram_layer_head_vocab_sizes['{layer_id}']` must hold "
                        f"{num_orders} lists of {self.engram_n_head_per_ngram} sizes."
                    )

    @property
    def compress_ratio(self) -> int:
        return self.compressed_indexer_compress_ratio

    @property
    def indexer_head_dim(self) -> int:
        return self.compressed_indexer_head_dim or self.index_head_dim

    @property
    def indexer_num_heads(self) -> int:
        return self.compressed_indexer_num_attention_heads or self.index_n_heads

    @property
    def indexer_topk(self) -> int:
        return self.compressed_indexer_candidate_topk or self.index_topk

    def is_sliding_layer(self, layer_idx: int) -> bool:
        return bool(self.swa_pattern[layer_idx])

    def is_sparse_mlp(self, layer_idx: int) -> bool:
        return self.mlp_layer_types[layer_idx] == "sparse"

    def has_engram_layer(self, layer_idx: int) -> bool:
        return (
            self.engram_layer_ids is not None
            and (layer_idx + 1) in self.engram_layer_ids
        )

    def layer_num_attention_heads(self, layer_idx: int) -> int:
        return (
            self.swa_num_attention_heads
            if self.is_sliding_layer(layer_idx)
            else self.num_attention_heads
        )

    def layer_qk_nope_head_dim(self, layer_idx: int) -> int:
        return (
            self.swa_qk_nope_head_dim
            if self.is_sliding_layer(layer_idx)
            else self.qk_nope_head_dim
        )

    def layer_qk_rope_head_dim(self, layer_idx: int) -> int:
        return (
            self.swa_qk_rope_head_dim
            if self.is_sliding_layer(layer_idx)
            else self.qk_rope_head_dim
        )

    def layer_v_head_dim(self, layer_idx: int) -> int:
        return (
            self.swa_v_head_dim if self.is_sliding_layer(layer_idx) else self.v_head_dim
        )

    def layer_rope_params(self, layer_idx: int) -> Dict[str, Any]:
        layer_type = (
            _SLIDING_LAYER_TYPE
            if self.is_sliding_layer(layer_idx)
            else _SPARSE_LAYER_TYPE
        )
        return self.rope_parameters[layer_type]


@dataclass
class VisionConfig(BaseModelConfig):
    model_type: str = "hy_v4_flash"
    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_hidden_layers: int = 27
    num_attention_heads: int = 16
    num_key_value_heads: int = 16
    num_channels: int = 3
    out_hidden_size: int = 3072
    text_hidden_size: int = 3072
    patch_size: int = 16
    spatial_merge_size: int = 2
    temporal_patch_size: int = 1
    max_image_size: int = 2048
    interpolate_mode: str = "bilinear"
    hidden_act: str = "gelu"
    rms_norm_eps: float = 1e-5
    add_patchemb_bias: bool = True
    attention_dropout: float = 0.0
    skip_vision: bool = False

    @classmethod
    def from_dict(cls, params):
        if not params:
            return cls()
        normalized = dict(params)
        aliases = {
            "attention_heads": "num_attention_heads",
            "layer_norm_eps": "rms_norm_eps",
        }
        for src, dst in aliases.items():
            if src in normalized and dst not in normalized:
                normalized[dst] = normalized[src]
        if "out_hidden_size" not in normalized and "text_hidden_size" in normalized:
            normalized["out_hidden_size"] = normalized["text_hidden_size"]
        return super().from_dict(normalized)

    def __post_init__(self):
        if not self.num_key_value_heads:
            self.num_key_value_heads = self.num_attention_heads
        if self.patch_size <= 0:
            raise ValueError(f"`patch_size` must be positive, got {self.patch_size}.")
        if self.spatial_merge_size <= 0:
            raise ValueError(
                f"`spatial_merge_size` must be positive, got {self.spatial_merge_size}."
            )
        if self.max_image_size < self.patch_size or (
            self.max_image_size % self.patch_size != 0
        ):
            raise ValueError(
                f"`max_image_size` ({self.max_image_size}) must be a positive multiple of "
                f"`patch_size` ({self.patch_size})."
            )


@dataclass
class ModelConfig(BaseModelConfig):
    text_config: TextConfig = field(default_factory=TextConfig)
    vision_config: Optional[VisionConfig] = None
    model_type: str = "hy_v4_flash"
    image_token_id: int = 120120
    video_token_id: int = 120124
    image_start_token_id: int = 120118
    image_end_token_id: int = 120119
    image_newline_token_id: int = 120121
    video_start_token_id: int = 120122
    video_end_token_id: int = 120123
    vision_start_token_id: int = 120118
    spatial_merge_size: int = 2
    skip_vision: bool = False
    thinking_start_token: str = "<think:opensource>"
    thinking_end_token: str = "</think:opensource>"
    eos_token_id: Optional[Union[int, List[int]]] = None
    bos_token_id: Optional[int] = None
    pad_token_id: Optional[int] = None
    tie_word_embeddings: bool = False
    model_path: Optional[str] = None
    engram_use_pread_nocache: bool = False
    quantization: Optional[Dict[str, Any]] = None
    quantization_config: Optional[Dict[str, Any]] = None

    def __post_init__(self):
        if isinstance(self.text_config, dict):
            self.text_config = TextConfig.from_dict(self.text_config)
        elif self.text_config is None:
            self.text_config = TextConfig()

        if isinstance(self.vision_config, dict):
            self.vision_config = VisionConfig.from_dict(self.vision_config)

        if self.vision_config is not None and getattr(
            self.vision_config, "skip_vision", False
        ):
            self.skip_vision = True

        self.text_config.image_token_id = self.image_token_id
        self.text_config.video_token_id = self.video_token_id

        if self.eos_token_id is None:
            self.eos_token_id = self.text_config.eos_token_id
        if self.bos_token_id is None:
            self.bos_token_id = self.text_config.bos_token_id
        if self.pad_token_id is None:
            self.pad_token_id = self.text_config.pad_token_id
