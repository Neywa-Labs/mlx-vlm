from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from ..base import (
    LanguageModelOutput,
    create_attention_mask,
    scaled_dot_product_attention,
)
from ..cache import KVCache
from ..mlp import SwiGLUMLP as MLP
from ..rope_utils import apply_1d_rope_with_positions
from .config import TextConfig


class Attention(nn.Module):
    def __init__(self, config: TextConfig):
        super().__init__()

        dim = config.hidden_size
        self.n_heads = n_heads = config.num_attention_heads
        head_dim = config.hidden_size // n_heads
        self.n_kv_heads = n_kv_heads = config.num_key_value_heads

        self.scale = head_dim**-0.5

        self.q_proj = nn.Linear(dim, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, dim, bias=False)

        self.head_dim = head_dim
        self.rope_traditional = config.rope_traditional
        self.rope_theta = config.rope_theta
        self.rope = nn.RoPE(
            head_dim,
            traditional=config.rope_traditional,
            base=config.rope_theta,
        )

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[KVCache] = None,
        position_ids: Optional[mx.array] = None,
        rope_offset_delta: int = 0,
    ) -> mx.array:
        B, L, D = x.shape

        queries, keys, values = self.q_proj(x), self.k_proj(x), self.v_proj(x)

        # Prepare the queries, keys and values for the attention computation
        queries = queries.reshape(B, L, self.n_heads, -1).transpose(0, 2, 1, 3)
        keys = keys.reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        values = values.reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)

        if position_ids is not None:
            queries = apply_1d_rope_with_positions(
                queries,
                position_ids,
                dims=self.head_dim,
                base=self.rope_theta,
                traditional=self.rope_traditional,
            )
            keys = apply_1d_rope_with_positions(
                keys,
                position_ids,
                dims=self.head_dim,
                base=self.rope_theta,
                traditional=self.rope_traditional,
            )
            if cache is not None and hasattr(cache, "update_and_fetch"):
                keys, values = cache.update_and_fetch(keys, values)
        elif cache is not None and hasattr(cache, "update_and_fetch"):
            eff_offset = cache.offset + rope_offset_delta
            queries = self.rope(queries, offset=eff_offset)
            keys = self.rope(keys, offset=eff_offset)
            keys, values = cache.update_and_fetch(keys, values)
        else:
            queries = self.rope(queries, offset=rope_offset_delta)
            keys = self.rope(keys, offset=rope_offset_delta)

        output = scaled_dot_product_attention(
            queries, keys, values, cache, scale=self.scale, mask=mask
        )
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(output)


class TransformerBlock(nn.Module):
    def __init__(self, config: TextConfig):
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.hidden_size = config.hidden_size
        self.self_attn = Attention(config)
        self.mlp = MLP(config.hidden_size, config.intermediate_size)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.config = config

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[KVCache] = None,
        position_ids: Optional[mx.array] = None,
        rope_offset_delta: int = 0,
    ) -> mx.array:
        r = self.self_attn(
            self.input_layernorm(x),
            mask,
            cache,
            position_ids=position_ids,
            rope_offset_delta=rope_offset_delta,
        )
        h = x + r
        r = self.mlp(self.post_attention_layernorm(h))
        out = h + r
        return out


class LanguageModel(nn.Module):
    def __init__(self, config: TextConfig):
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.vocab_size = config.vocab_size
        self.num_hidden_layers = config.num_hidden_layers
        assert self.vocab_size > 0
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [
            TransformerBlock(config=config) for _ in range(config.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self._rope_offset_delta: int = 0

    def __call__(
        self,
        inputs: mx.array,
        inputs_embeds: Optional[mx.array] = None,
        mask: Optional[mx.array] = None,
        cache=None,
        **kwargs,
    ):
        # for passing merged input embeddings
        if inputs_embeds is None:
            h = self.embed_tokens(inputs)
        else:
            h = inputs_embeds.astype(self.norm.weight.dtype)

        if cache is None:
            cache = [None] * len(self.layers)

        cache_offset = 0
        if cache and cache[0] is not None and hasattr(cache[0], "offset"):
            off = cache[0].offset
            cache_offset = int(off.item()) if isinstance(off, mx.array) else int(off)

        position_ids = kwargs.get("position_ids", None)
        rope_deltas = kwargs.get("rope_deltas", None)
        if rope_deltas is not None:
            self._rope_offset_delta = (
                int(rope_deltas.reshape(-1)[0].item())
                if isinstance(rope_deltas, mx.array)
                else int(rope_deltas)
            )
        elif cache_offset == 0:
            self._rope_offset_delta = 0

        pos_chunk = None
        if position_ids is not None:
            seq_len = h.shape[1]
            if position_ids.shape[-1] >= cache_offset + seq_len:
                pos_chunk = position_ids[..., cache_offset : cache_offset + seq_len]
            elif position_ids.shape[-1] == seq_len:
                pos_chunk = position_ids

        if mask is None:
            mask = create_attention_mask(h, cache)

        for layer, c in zip(self.layers, cache):
            h = layer(
                h,
                mask,
                c,
                position_ids=pos_chunk,
                rope_offset_delta=self._rope_offset_delta,
            )

        logits = self.lm_head(self.norm(h))
        return LanguageModelOutput(logits=logits)

    def sanitize(self, weights):
        # Remove unused precomputed rotary freqs
        return {
            k: v for k, v in weights.items() if "self_attn.rotary_emb.inv_freq" not in k
        }

    @property
    def head_dim(self):
        return self.config.hidden_size // self.config.num_attention_heads

    @property
    def n_kv_heads(self):
        return self.config.num_key_value_heads
