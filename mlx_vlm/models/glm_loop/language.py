"""GLM-5.4, with one parameter set per physical layer and one cache per visit."""

import mlx.core as mx
import mlx.nn as nn

from ..base import LanguageModelOutput, cache_position_offset, create_attention_mask
from ..cache import CacheList, KVCache
from ..deepseek_v32.language import DeepseekV32MoE, MoEGate
from ..mla import MultiLinear, max_absorbed_queries
from ..mlp import DeepseekMLP
from .config import TextConfig


class RotaryEmbedding:
    def __init__(self, config):
        remaining = list(config.rope_parameters["mrope_section"])
        axes = []
        for i in range(sum(remaining)):
            axis = i % 3
            while not remaining[axis]:
                axis = (axis + 1) % 3
            axes.append(axis)
            remaining[axis] -= 1
        self.axes = mx.array(axes)
        pairs = self.axes.size
        theta = config.rope_parameters["rope_theta"]
        self.inv_freq = 1.0 / (theta ** (mx.arange(pairs, dtype=mx.float32) / pairs))

    def __call__(self, positions, dtype):
        # Each successive pair uses the next non-exhausted T, H or W axis.
        pos = positions.transpose(1, 2, 0)[..., self.axes]
        angles = pos.astype(mx.float32) * self.inv_freq
        return mx.cos(angles)[:, None].astype(dtype), mx.sin(angles)[:, None].astype(
            dtype
        )


def _rotate(x, embeddings):
    cos, sin = embeddings
    even, odd = x[..., ::2], x[..., 1::2]
    return mx.concatenate([even * cos - odd * sin, odd * cos + even * sin], axis=-1)


class Indexer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.index_n_heads
        self.dim = config.index_head_dim
        self.rotary_dim = config.qk_rope_head_dim
        self.topk = config.index_topk
        self.wq_b = nn.Linear(config.q_lora_rank, self.heads * self.dim, bias=False)
        self.wk = nn.Linear(config.hidden_size, self.dim, bias=False)
        self.k_norm = nn.LayerNorm(self.dim, eps=1e-6)
        self.weights_proj = nn.Linear(config.hidden_size, self.heads, bias=False)

    def _transform(self, states, embeddings):
        rot, tail = mx.split(states, [self.rotary_dim], axis=-1)
        states = mx.concatenate([_rotate(rot, embeddings), tail], axis=-1)
        return mx.hadamard_transform(states.astype(mx.float32)).astype(states.dtype)

    def __call__(self, x, qr, embeddings, mask, cache):
        b, length, _ = x.shape
        k = self.wk(x)
        k = self.k_norm(k.astype(mx.float32)).astype(k.dtype)
        k = self._transform(k[:, None], embeddings)
        if cache is not None:
            k, _ = cache.update_and_fetch(k, k[..., :0])
        if k.shape[2] <= self.topk:
            return None
        q = self.wq_b(qr).reshape(b, length, self.heads, self.dim).swapaxes(1, 2)
        q = self._transform(q, embeddings).astype(mx.float32)
        weights = x.astype(mx.float32) @ self.weights_proj.weight.astype(mx.float32).T
        weights = weights.swapaxes(1, 2)[..., None] * (self.heads**-0.5)
        keys = k.astype(mx.float32).swapaxes(-1, -2)
        indices = []
        for start in range(0, length, 32):
            rows = slice(start, start + 32)
            scores = nn.relu((q[:, :, rows] @ keys) * self.dim**-0.5)
            scores = (scores * weights[:, :, rows]).sum(axis=1, keepdims=True)
            if mask is not None:
                scores = mx.where(mask[..., rows, :], scores, -float("inf"))
            indices.append(
                mx.argpartition(-scores, kth=self.topk - 1, axis=-1)[..., : self.topk]
            )
        return mx.concatenate(indices, axis=2)


class Attention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.num_heads = config.num_attention_heads
        d = config.hidden_size
        r = config.kv_lora_rank
        q = config.q_lora_rank
        self.head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
        self.scale = self.head_dim**-0.5
        self.q_a_proj = nn.Linear(d, q, bias=config.attention_bias)
        self.q_a_layernorm = nn.RMSNorm(q, eps=config.rms_norm_eps)
        self.q_b_proj = nn.Linear(q, self.num_heads * self.head_dim, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(
            d, r + config.qk_rope_head_dim, bias=config.attention_bias
        )
        self.kv_a_layernorm = nn.RMSNorm(r, eps=config.rms_norm_eps)
        # Keep the original grouping along the latent dimension, including for MXFP8.
        self.k_proj = MultiLinear(r, config.qk_nope_head_dim, self.num_heads)
        self.v_proj = MultiLinear(r, config.v_head_dim, self.num_heads)
        self.o_proj = nn.Linear(
            self.num_heads * config.v_head_dim, d, bias=config.attention_bias
        )
        self.indexer = (
            Indexer(config) if config.indexer_types[layer_idx] == "full" else None
        )

    def __call__(self, x, embeddings, mask, window_mask, cache, indices, prefix):
        b, length, _ = x.shape
        c = self.config
        qr = self.q_a_layernorm(self.q_a_proj(x))
        q = (
            self.q_b_proj(qr)
            .reshape(b, length, self.num_heads, self.head_dim)
            .swapaxes(1, 2)
        )
        q, q_rot = mx.split(q, [c.qk_nope_head_dim], axis=-1)
        q_rot = _rotate(q_rot, embeddings)
        latent, k_rot = mx.split(self.kv_a_proj_with_mqa(x), [c.kv_lora_rank], axis=-1)
        latent = self.kv_a_layernorm(latent)[:, None]
        k_rot = _rotate(k_rot[:, None], embeddings)
        if cache is not None:
            latent, k_rot = cache[0].update_and_fetch(latent, k_rot)
        current = (latent, k_rot)
        if prefix is not None:
            latent, k_rot = prefix
        elif self.indexer is not None:
            indices = self.indexer(
                x, qr, embeddings, mask, cache[1] if cache is not None else None
            )

        if indices is not None:
            if length == 1:
                idx = indices[:, :, 0, :, None]
                latent = mx.take_along_axis(latent, idx, axis=2)
                k_rot = mx.take_along_axis(k_rot, idx, axis=2)
                if mask is not None:
                    mask = mx.take_along_axis(mask, indices, axis=-1)
            else:
                selected = mx.zeros((b, 1, length, latent.shape[2]), dtype=mx.bool_)
                selected = mx.put_along_axis(selected, indices, mx.array(True), axis=-1)
                mask = selected if mask is None else selected & mask

        if prefix is not None:
            # One softmax covers both banks. A position selected in both must occur twice.
            span = length + c.loop_swa_window - 1
            if mask is None:
                mask = mx.ones((1, 1, length, latent.shape[2]), dtype=mx.bool_)
            local = window_mask[..., -span:]
            leading = (b, 1, length)
            mask = mx.concatenate(
                [mx.broadcast_to(m, (*leading, m.shape[-1])) for m in (mask, local)],
                axis=-1,
            )
            latent = mx.concatenate([latent, current[0][:, :, -span:]], axis=2)
            k_rot = mx.concatenate([k_rot, current[1][:, :, -span:]], axis=2)

        bias = (q_rot * self.scale) @ k_rot.swapaxes(-1, -2)
        if mask is not None:
            bias = mx.where(mask, bias, mx.array(mx.finfo(bias.dtype).min, bias.dtype))
        absorbed = length <= max_absorbed_queries(
            c.kv_lora_rank, c.qk_nope_head_dim, c.v_head_dim, latent.shape[2]
        )
        if absorbed:
            q = self.k_proj(q, transpose=False)
            k = v = latent
        else:
            k = self.k_proj(latent)
            v = self.v_proj(latent)
        h = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=bias)
        if absorbed:
            h = self.v_proj(h)
        h = h.swapaxes(1, 2).reshape(b, length, -1)
        return self.o_proj(h), indices, current


class Router(MoEGate):
    def __call__(self, x):
        return super().__call__(x.astype(mx.float32))


class DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.self_attn = Attention(config, layer_idx)
        if config.mlp_layer_types[layer_idx] == "sparse":
            self.mlp = DeepseekV32MoE(config)
            self.mlp.gate = Router(config)
        else:
            self.mlp = DeepseekMLP(config)

    def __call__(self, h, embeddings, mask, window_mask, cache, indices, prefix=None):
        out, indices, kv = self.self_attn(
            self.input_layernorm(h),
            embeddings,
            mask,
            window_mask,
            cache,
            indices,
            prefix,
        )
        h = h + out
        return h + self.mlp(self.post_attention_layernorm(h)), indices, kv


class TextModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        self.loop_damp_gates = [
            nn.Linear(config.hidden_size, 1) for _ in range(config.loop_cycles)
        ]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary = RotaryEmbedding(config)

    def __call__(self, h, cache, positions, attention_mask):
        c = self.config
        first = cache[0][0] if cache[0] is not None else None
        mask = create_attention_mask(h, first, return_array=True)
        window = create_attention_mask(
            h, first, return_array=True, window_size=c.loop_swa_window
        )
        if window is None:
            window = mx.ones((1, 1), dtype=mx.bool_)
        if attention_mask is not None and attention_mask.ndim == 2:
            width = window.shape[-1]
            if attention_mask.shape[-1] >= width:
                valid = attention_mask[:, None, None, :width].astype(mx.bool_)
                window = window & valid
                mask = valid if mask is None else mask & valid

        embeddings = self.rotary(positions, h.dtype)
        pre = c.loop_prelude_layers
        end = pre + c.loop_layers
        indices = None
        for i in range(pre):
            h, indices, _ = self.layers[i](
                h, embeddings, mask, window, cache[i], indices
            )
        anchors = []
        for cycle, gate in enumerate(self.loop_damp_gates):
            residual = h
            beta = mx.sigmoid(gate(mx.fast.rms_norm(h, None, mx.finfo(mx.float32).eps)))
            for j in range(c.loop_layers):
                i = pre + j
                prior, prefix = anchors[j] if cycle else (indices, None)
                h, selected, kv = self.layers[i](
                    h,
                    embeddings,
                    mask,
                    window,
                    cache[i + cycle * c.loop_layers],
                    prior,
                    prefix,
                )
                if not cycle:
                    indices = selected
                    anchors.append((indices, kv))
            h = residual + beta * (h - residual)
        for i in range(end, c.num_hidden_layers):
            h, indices, _ = self.layers[i](
                h,
                embeddings,
                mask,
                window,
                cache[i + (c.loop_cycles - 1) * c.loop_layers],
                indices,
            )
        return self.norm(h)


class LanguageModel(nn.Module):
    def __init__(self, config: TextConfig):
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.model = TextModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        c = self.config
        caches = []
        for i, kind in enumerate(c.indexer_types):
            parts = [KVCache()]
            if kind == "full":
                parts.append(KVCache())
            if i == 0:
                # Carry the next multimodal position with the sequence through batching and rollback.
                parts.append(KVCache())
            caches.append(CacheList(*parts))
            if i + 1 == c.loop_prelude_layers + c.loop_layers:
                caches.extend(
                    CacheList(KVCache())
                    for _ in range((c.loop_cycles - 1) * c.loop_layers)
                )
        return caches

    def __call__(
        self,
        inputs=None,
        inputs_embeds=None,
        cache=None,
        position_ids=None,
        attention_mask=None,
        logits_to_keep=0,
        **kwargs,
    ):
        h = self.model.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
        b, n, _ = h.shape
        if cache is None:
            cache = [None] * self.config.effective_num_hidden_layers
        if len(cache) != self.config.effective_num_hidden_layers:
            raise ValueError("GLM loop requires a separate cache for each layer visit.")
        pos_cache = cache[0][-1] if cache[0] is not None else None
        offset = cache_position_offset(pos_cache)
        if position_ids is not None and position_ids.shape[-1] != n:
            position_ids = position_ids[..., offset : offset + n]
        if position_ids is None:
            start = pos_cache.state[0][:, 0, -1, :] + 1 if offset else 0
            position_ids = mx.arange(n)[None] + start
            if not offset and attention_mask is not None and attention_mask.ndim == 2:
                position_ids = mx.maximum(
                    mx.cumsum(attention_mask[:, :n].astype(mx.int32), axis=-1) - 1, 0
                )
        if position_ids.ndim == 2:
            position_ids = mx.broadcast_to(position_ids[None], (3, b, n))
        if pos_cache is not None:
            pos = mx.max(position_ids, axis=0)[:, None, :, None]
            pos_cache.update_and_fetch(pos, pos[..., :0])
        h = self.model(h, cache, position_ids, attention_mask)
        if logits_to_keep:
            h = h[:, -logits_to_keep:]
        return LanguageModelOutput(logits=self.lm_head(h))
