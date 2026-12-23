from dataclasses import dataclass

from ..base import BaseModelConfig


@dataclass
class ModelConfig(BaseModelConfig):
    model_type: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    layer_types: list[str]
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    linear_num_householder: int
    n_input_layers: int
    n_recurrent_layers: int
    n_output_layers: int
    n_recurrent_loops: int
    loop_conditioning_hidden_size: int
    loop_conditioning_max_loops: int
    loop_adapter_rank: int
    loop_input_mixing: bool = True
    rms_norm_eps: float = 1e-5
    max_position_embeddings: int = 262144
    hidden_act: str = "relu2"
    tie_word_embeddings: bool = False
    recurrent_kv_cache_mode: str = "per_loop"

    def validate_loop_count(self):
        if not (
            type(self.n_recurrent_loops) is int
            and 1 <= self.n_recurrent_loops <= self.loop_conditioning_max_loops
        ):
            raise ValueError("Invalid Dory2 loop count")

    def __post_init__(self):
        self.validate_loop_count()
        if self.recurrent_kv_cache_mode != "per_loop":
            raise ValueError("Dory2 requires per_loop caches")
        if self.hidden_act != "relu2" or self.tie_word_embeddings:
            raise ValueError("Dory2 requires squared ReLU and untied embeddings")
        if (
            self.n_input_layers + self.n_recurrent_layers + self.n_output_layers
            != self.num_hidden_layers
            or len(self.layer_types) != self.num_hidden_layers
            or self.n_recurrent_layers < 1
            or min(self.n_input_layers, self.n_output_layers) < 0
            or set(self.layer_types) - {"linear_attention", "full_attention", "mlp"}
        ):
            raise ValueError("Invalid Dory2 layer layout")
        if (
            min(
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim,
                self.linear_num_key_heads,
                self.linear_num_value_heads,
                self.linear_key_head_dim,
                self.linear_value_head_dim,
                self.linear_num_householder,
                self.linear_conv_kernel_dim,
                self.loop_conditioning_hidden_size,
            )
            < 1
            or self.loop_adapter_rank < 0
            or self.linear_num_value_heads % self.linear_num_key_heads
            or self.num_attention_heads % self.num_key_value_heads
            or self.loop_conditioning_hidden_size % 2
        ):
            raise ValueError("Invalid Dory2 attention or conditioning dimensions")
