from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from ..base import (
    LanguageModelOutput,
    create_attention_mask,
    kv_sequence_length,
    scaled_dot_product_attention,
)
from ..cache import KVCache
from ..mlp import SwiGLUMLP as MLP
from ..rope_utils import apply_1d_rope_with_positions
from .config import TextConfig


class Attention(nn.Module):
    def __init__(self, args: TextConfig):
        super().__init__()

        dim = args.hidden_size
        self.n_heads = n_heads = args.num_attention_heads
        assert args.num_key_value_heads is not None
        self.n_kv_heads = n_kv_heads = args.num_key_value_heads

        # Allow overriding head_dim to support architectures where
        # n_heads * head_dim != hidden_size.
        self.head_dim = head_dim = getattr(args, "head_dim", None) or (
            args.hidden_size // n_heads
        )
        self.scale = head_dim**-0.5

        attention_bias = getattr(args, "attention_bias", True)
        self.q_proj = nn.Linear(dim, n_heads * head_dim, bias=attention_bias)
        self.k_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=attention_bias)
        self.v_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=attention_bias)
        self.o_proj = nn.Linear(n_heads * head_dim, dim, bias=False)

        # QK normalization (used by Qwen3 and similar)
        self._use_qk_norm = not attention_bias
        if self._use_qk_norm:
            self.q_norm = nn.RMSNorm(head_dim, eps=args.rms_norm_eps)
            self.k_norm = nn.RMSNorm(head_dim, eps=args.rms_norm_eps)

        self.rope_theta = args.rope_theta
        self.rope_traditional = args.rope_traditional
        self.rotary_emb = nn.RoPE(
            head_dim,
            base=args.rope_theta,
            traditional=args.rope_traditional,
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
        queries = queries.reshape(B, L, self.n_heads, self.head_dim)
        keys = keys.reshape(B, L, self.n_kv_heads, self.head_dim)

        if self._use_qk_norm:
            queries = self.q_norm(queries)
            keys = self.k_norm(keys)

        queries = queries.transpose(0, 2, 1, 3)
        keys = keys.transpose(0, 2, 1, 3)
        values = values.reshape(B, L, self.n_kv_heads, self.head_dim).transpose(
            0, 2, 1, 3
        )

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
        else:
            offset = (cache.offset if cache else 0) + rope_offset_delta
            queries = self.rotary_emb(queries, offset=offset)
            keys = self.rotary_emb(keys, offset=offset)

        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)

        if mask is not None and isinstance(mask, mx.array):
            mask = mask[..., : kv_sequence_length(keys)]

        output = scaled_dot_product_attention(
            queries, keys, values, cache, scale=self.scale, mask=mask
        )
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(output)


class Qwen2VLDecoderLayer(nn.Module):
    def __init__(self, args: TextConfig):
        super().__init__()
        self.num_attention_heads = args.num_attention_heads
        self.hidden_size = args.hidden_size
        self.self_attn = Attention(args)
        self.mlp = MLP(args.hidden_size, args.intermediate_size)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            args.hidden_size, eps=args.rms_norm_eps
        )
        self.args = args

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


class Qwen2Model(nn.Module):
    def __init__(self, args: TextConfig):
        super().__init__()
        self.args = args
        self.vocab_size = args.vocab_size
        self.num_hidden_layers = args.num_hidden_layers
        assert self.vocab_size > 0
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            Qwen2VLDecoderLayer(args=args) for _ in range(args.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(
        self,
        inputs: mx.array,
        inputs_embeds: Optional[mx.array] = None,
        mask: Optional[mx.array] = None,
        cache=None,
        position_ids: Optional[mx.array] = None,
        rope_offset_delta: int = 0,
    ):
        if inputs_embeds is None:
            h = self.embed_tokens(inputs)
        else:
            h = inputs_embeds

        if cache is None:
            cache = [None] * len(self.layers)

        if mask is None:
            mask = create_attention_mask(
                h, cache[0] if cache and cache[0] is not None else cache
            )

        for layer, c in zip(self.layers, cache):
            h = layer(
                h,
                mask,
                c,
                position_ids=position_ids,
                rope_offset_delta=rope_offset_delta,
            )

        return self.norm(h)


class LanguageModel(nn.Module):
    def __init__(self, args: TextConfig):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Qwen2Model(args)
        self._rope_offset_delta: int = 0

        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(
        self,
        inputs: mx.array,
        inputs_embeds: Optional[mx.array] = None,
        mask: Optional[mx.array] = None,
        cache=None,
        **kwargs,
    ):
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
            seq_len = (
                inputs_embeds.shape[1] if inputs_embeds is not None else inputs.shape[1]
            )
            if position_ids.shape[-1] >= cache_offset + seq_len:
                pos_chunk = position_ids[..., cache_offset : cache_offset + seq_len]
            elif position_ids.shape[-1] == seq_len:
                pos_chunk = position_ids

        out = self.model(
            inputs,
            cache=cache,
            inputs_embeds=inputs_embeds,
            mask=mask,
            position_ids=pos_chunk,
            rope_offset_delta=self._rope_offset_delta,
        )
        if self.args.tie_word_embeddings:
            out = self.model.embed_tokens.as_linear(out)
        else:
            out = self.lm_head(out)
        return LanguageModelOutput(logits=out)

    @property
    def layers(self):
        return self.model.layers

    @property
    def head_dim(self):
        return self.args.hidden_size // self.args.num_attention_heads

    @property
    def n_kv_heads(self):
        return self.args.num_key_value_heads
