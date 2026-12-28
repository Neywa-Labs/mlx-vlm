"""Dory 2.0 hybrid decoder with independent history for each visit to a layer."""

import math

import mlx.core as mx
import mlx.nn as nn

from ..base import (
    LanguageModelOutput,
    create_ssm_mask,
    project_logits,
    scaled_dot_product_attention,
)
from ..cache import ArraysCache, KVCache
from ..gated_delta import compute_g, gated_delta_kernel, gated_delta_ops
from ..nanbeige.language import _attention_mask, _LayerCaches


class GatedDeltaProduct(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.hk, self.hv = args.linear_num_key_heads, args.linear_num_value_heads
        self.dk, self.dv = args.linear_key_head_dim, args.linear_value_head_dim
        self.steps = r = args.linear_num_householder
        self.width = args.linear_conv_kernel_dim
        self.eps = args.rms_norm_eps
        d, k, v = args.hidden_size, self.hk * self.dk, self.hv * self.dv
        self.v_proj = nn.Linear(d, r * v, bias=False)
        self.k_proj = nn.Linear(d, r * k, bias=False)
        self.q_proj = nn.Linear(d, k, bias=False)
        self.z_proj = nn.Linear(d, v, bias=False)
        self.a_proj = nn.Linear(d, self.hv, bias=False)
        self.b_proj = nn.Linear(d, r * self.hv, bias=False)
        channels = r * (v + k) + k
        self.conv1d = nn.Conv1d(
            channels, channels, self.width, groups=channels, bias=False
        )
        self.dt_bias = mx.zeros((self.hv,))
        self.A_log = mx.zeros((self.hv,))
        self.norm = nn.RMSNorm(v, eps=self.eps)
        self.out_proj = nn.Linear(v, d, bias=False)

    def __call__(self, x, mask, cache):
        b, n, _ = x.shape
        r = self.steps
        # The convolution channels are step-major, with all values before keys.
        vkq = mx.concatenate([self.v_proj(x), self.k_proj(x), self.q_proj(x)], axis=-1)
        if mask is not None:
            vkq = mx.where(mask[..., None], vkq, 0)
        history, state = cache.state if cache is not None else (None, None)
        if history is None:
            history = mx.zeros((b, self.width - 1, vkq.shape[-1]), x.dtype)
        conv_input = mx.concatenate([history, vkq], axis=1)
        if cache is not None:
            if mask is None:
                cache[0] = mx.contiguous(conv_input[:, n:])
            else:
                end = mx.max(mx.where(mask, mx.arange(1, n + 1), 0), axis=1)
                idx = end[:, None] + mx.arange(self.width - 1)
                cache[0] = mx.take_along_axis(conv_input, idx[..., None], axis=1)
            cache.advance(n)
        v, k, q = mx.split(
            nn.silu(self.conv1d(conv_input)),
            [r * self.hv * self.dv, vkq.shape[-1] - self.hk * self.dk],
            axis=-1,
        )
        v = v.reshape(b, n * r, self.hv, self.dv)
        k = k.reshape(b, n * r, self.hk, self.dk)
        q = q.reshape(b, n, self.hk, self.dk)
        # L2 normalization uses sum(x**2) + eps, then attention scales Q.
        k = mx.fast.rms_norm(k, None, 1e-6 / self.dk) * self.dk**-0.5
        q = mx.fast.rms_norm(q, None, 1e-6 / self.dk) / self.dk
        beta = mx.sigmoid(self.b_proj(x).astype(mx.float32)).reshape(b, n * r, self.hv)
        g = compute_g(self.A_log, self.a_proj(x).astype(mx.float32), self.dt_bias)
        # A token decays memory once, writes r times and reads only the final state.
        g = mx.pad(
            g[:, :, None], [(0, 0), (0, 0), (0, r - 1), (0, 0)], constant_values=1
        )
        q = mx.repeat(q, r, axis=1)
        if mask is not None:
            mask = mx.repeat(mask, r, axis=1)
        if state is None:
            state = mx.zeros((b, self.hv, self.dv, self.dk), mx.float32)
        use_kernel = (
            not self.training
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
            and self.dk % 32 == 0
            and self.dv % 4 == 0
        )
        update = gated_delta_kernel if use_kernel else gated_delta_ops
        y, state = update(q, k, v, g.flatten(1, 2), beta, state, mask)
        if cache is not None:
            cache[1] = state
        y = y[:, r - 1 :: r].reshape(b, n, -1)
        # Gate before RMS normalization, grouping by key head rather than value head.
        y = y.astype(mx.float32) * nn.silu(self.z_proj(x).astype(mx.float32))
        y = mx.fast.rms_norm(y.reshape(b, n, self.hk, -1), None, self.eps)
        return self.out_proj((y.flatten(2) * self.norm.weight).astype(x.dtype))


class Attention(nn.Module):
    def __init__(self, args):
        super().__init__()
        d, h = args.hidden_size, args.head_dim
        self.head_dim = h
        self.q_proj = nn.Linear(d, args.num_attention_heads * h, bias=False)
        self.k_proj = nn.Linear(d, args.num_key_value_heads * h, bias=False)
        self.v_proj = nn.Linear(d, args.num_key_value_heads * h, bias=False)
        self.o_proj = nn.Linear(args.num_attention_heads * h, d, bias=False)

    def __call__(self, x, mask, cache):
        # Dory uses grouped-query attention without a positional embedding.
        b, n, _ = x.shape
        q, k, v = (
            proj(x).reshape(b, n, -1, self.head_dim).swapaxes(1, 2)
            for proj in (self.q_proj, self.k_proj, self.v_proj)
        )
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        y = scaled_dot_product_attention(
            q, k, v, cache, scale=self.head_dim**-0.5, mask=mask
        )
        return self.o_proj(y.swapaxes(1, 2).reshape(b, n, -1))


class MLP(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.up_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.down_proj = nn.Linear(args.intermediate_size, args.hidden_size, bias=False)

    def __call__(self, x):
        return self.down_proj(mx.square(nn.relu(self.up_proj(x))))


class LoopConditioner(nn.Module):
    def __init__(self, args):
        super().__init__()
        c = args.loop_conditioning_hidden_size
        self.mlp = [nn.Linear(2 * c, c), nn.SiLU(), nn.Linear(c, c)]
        self.half = c // 2
        self.max_loops = args.loop_conditioning_max_loops

    def __call__(self, count):
        # The output block uses the last loop's progress and budget.
        freqs = mx.exp(-math.log(100.0) * mx.arange(self.half) / self.half)
        progress = mx.arange(1, count + 1) / count
        budget = mx.full((count,), count / self.max_loops)
        phases = mx.stack([progress, budget], axis=1)[..., None] * freqs * 100
        x = mx.concatenate([mx.cos(phases), mx.sin(phases)], axis=-1)
        x = x.flatten(1).astype(self.mlp[0].bias.dtype)
        for layer in self.mlp:
            x = layer(x)
        return x


class LoopConditioning(nn.Module):
    def __init__(self, args):
        super().__init__()
        c, d, r = (
            args.loop_conditioning_hidden_size,
            args.hidden_size,
            args.loop_adapter_rank,
        )
        self.gamma_head = nn.Linear(c, d)
        self.beta_head = nn.Linear(c, d)
        self.gate_head = nn.Linear(c, d)
        self.adapter_gate = nn.Linear(c, r) if r else None
        if r:
            self.down_proj = nn.Linear(d, r, bias=False)
            self.up_proj = nn.Linear(r, d, bias=False)

    def __call__(self, x, c):
        x = (1 + self.gamma_head(c)) * x + self.beta_head(c)
        if self.adapter_gate is not None:
            x = x + self.up_proj(self.adapter_gate(c) * self.down_proj(x))
        return x, 1 + self.gate_head(c)


class LoopSeam(nn.Module):
    def __init__(self, args):
        super().__init__()
        c, d = args.loop_conditioning_hidden_size, args.hidden_size
        self.entry_norm = nn.RMSNorm(d, eps=args.rms_norm_eps)
        self.entry_gamma = nn.Linear(c, d)
        self.entry_beta = nn.Linear(c, d)
        self.input_mix = nn.Linear(c, d) if args.loop_input_mixing else None
        self.exit_gate = nn.Linear(c, d)

    def entry(self, x, initial, c):
        x = (1 + self.entry_gamma(c)) * self.entry_norm(x) + self.entry_beta(c)
        if self.input_mix is not None:
            x = x + self.input_mix(c) * initial
        return x


class StateUpdate(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.proj = nn.Linear(args.hidden_size, args.hidden_size)
        self.base_alpha_raw = mx.zeros((args.hidden_size,))

    def __call__(self, state, x, loop_input):
        beta = mx.sigmoid(self.proj(loop_input)) * nn.softplus(self.base_alpha_raw)
        return state + beta * (x - state)


class DecoderLayer(nn.Module):
    def __init__(self, args, index):
        super().__init__()
        self.kind = args.layer_types[index]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        mixers = {
            "linear_attention": GatedDeltaProduct,
            "full_attention": Attention,
            "mlp": MLP,
        }
        self.mixer = mixers[self.kind](args)
        if index >= args.n_input_layers:
            self.loop_conditioning = LoopConditioning(args)

    def __call__(self, x, cond, masks, caches):
        y = self.norm(x)
        if cond is not None:
            if isinstance(cond, tuple):
                scale, beta, gate, adapter_gate = cond
                y = scale * y + beta
                if adapter_gate is not None:
                    lc = self.loop_conditioning
                    y = y + lc.up_proj(adapter_gate * lc.down_proj(y))
            else:
                y, gate = self.loop_conditioning(y, cond)
        if self.kind == "mlp":
            y = self.mixer(y)
        else:
            y = self.mixer(y, masks[self.kind], next(caches))
        return x + (gate * y if cond is not None else y)


class Dory2Model(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.loop_conditioner = LoopConditioner(args)
        self.loop_seam = LoopSeam(args)
        self.state_update = StateUpdate(args)
        self.norm_f = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self._cond_cache = {}

    def _get_cond_cache(self, count):
        cached = self._cond_cache.get(count)
        if cached is not None:
            return cached
        _, shared, last = self.blocks
        conditions = self.loop_conditioner(count)
        to_eval = []
        seam_entries = []
        exit_gates = []
        for step in range(count):
            c = conditions[step]
            if step > 0:
                e_scale = 1 + self.loop_seam.entry_gamma(c)
                e_beta = self.loop_seam.entry_beta(c)
                e_mix = (
                    self.loop_seam.input_mix(c)
                    if self.loop_seam.input_mix is not None
                    else None
                )
                seam_entries.append((e_scale, e_beta, e_mix))
                to_eval.extend(
                    [e_scale, e_beta] + ([e_mix] if e_mix is not None else [])
                )
            else:
                seam_entries.append(None)
            eg = self.loop_seam.exit_gate(c) + (1.0 if step == 0 else 0.0)
            exit_gates.append(eg)
            to_eval.append(eg)

        def precompute_layer(layer, c):
            lc = layer.loop_conditioning
            scale = 1 + lc.gamma_head(c)
            beta = lc.beta_head(c)
            gate = 1 + lc.gate_head(c)
            ag = lc.adapter_gate(c) if lc.adapter_gate is not None else None
            to_eval.extend([scale, beta, gate] + ([ag] if ag is not None else []))
            return (scale, beta, gate, ag)

        shared_conds = [
            [precompute_layer(layer, conditions[step]) for layer in shared]
            for step in range(count)
        ]
        last_conds = [precompute_layer(layer, conditions[-1]) for layer in last]
        base_alpha = nn.softplus(self.state_update.base_alpha_raw)
        to_eval.append(base_alpha)
        mx.eval(*to_eval)
        cached = (seam_entries, exit_gates, shared_conds, last_conds, base_alpha)
        self._cond_cache[count] = cached
        return cached

    @property
    def blocks(self):
        start = self.args.n_input_layers
        end = start + self.args.n_recurrent_layers
        return self.layers[:start], self.layers[start:end], self.layers[end:]

    @property
    def visits(self):
        # The loop budget can change between generation requests.
        self.args.validate_loop_count()
        first, shared, last = self.blocks
        return first + shared * self.args.n_recurrent_loops + last

    def __call__(self, x, cache=None, mask=None):
        kinds = [layer.kind for layer in self.visits if layer.kind != "mlp"]
        if cache is None:
            cache = [None] * len(kinds)
        if len(cache) != len(kinds):
            raise ValueError(
                f"Dory2 requires {len(kinds)} cache entries for this loop count"
            )
        masks = {}
        if "full_attention" in kinds:
            masks["full_attention"] = _attention_mask(
                x, cache, mask, cache_index=kinds.index("full_attention")
            )
        if "linear_attention" in kinds:
            ssm = create_ssm_mask(x, cache[kinds.index("linear_attention")])
            if mask is not None:
                valid = mask[:, -x.shape[1] :].astype(mx.bool_)
                ssm = valid if ssm is None else valid & ssm
            masks["linear_attention"] = ssm
        caches = iter(cache)
        first, shared, last = self.blocks
        for layer in first:
            x = layer(x, None, masks, caches)
        state = initial = x
        count = self.args.n_recurrent_loops
        if not self.training:
            seam_entries, exit_gates, shared_conds, last_conds, base_alpha = (
                self._get_cond_cache(count)
            )
            for step in range(count):
                loop_input = state + initial
                if step:
                    e_scale, e_beta, e_mix = seam_entries[step]
                    x = e_scale * self.loop_seam.entry_norm(loop_input) + e_beta
                    if e_mix is not None:
                        x = x + e_mix * initial
                else:
                    x = loop_input
                for layer, l_cond in zip(shared, shared_conds[step]):
                    x = layer(x, l_cond, masks, caches)
                beta = mx.sigmoid(self.state_update.proj(loop_input)) * base_alpha
                updated = state + beta * (x - state)
                state = state + exit_gates[step] * (updated - state)
            for layer, l_cond in zip(last, last_conds):
                state = layer(state, l_cond, masks, caches)
            return self.norm_f(state)
        conditions = self.loop_conditioner(count)
        for step in range(count):
            cond = conditions[step]
            loop_input = state + initial
            x = self.loop_seam.entry(loop_input, initial, cond) if step else loop_input
            for layer in shared:
                x = layer(x, cond, masks, caches)
            updated = self.state_update(state, x, loop_input)
            gate = self.loop_seam.exit_gate(cond) + (1.0 if step == 0 else 0.0)
            state = state + gate * (updated - state)
        for layer in last:
            state = layer(state, conditions[-1], masks, caches)
        return self.norm_f(state)


class LanguageModel(nn.Module):
    uses_token_padding_mask = True

    def __init__(self, args):
        super().__init__()
        self.args = self.config = args
        self.model_type = args.model_type
        self.model = Dory2Model(args)
        self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(
        self,
        inputs=None,
        cache=None,
        inputs_embeds=None,
        mask=None,
        logits_to_keep=0,
        **kwargs,
    ):
        if inputs_embeds is None:
            inputs_embeds = kwargs.get("input_embeddings")
        if inputs_embeds is None:
            inputs_embeds = self.model.embed_tokens(
                inputs if inputs is not None else kwargs["input_ids"]
            )
        if mask is None:
            mask = kwargs.get("attention_mask")
        x = self.model(inputs_embeds, cache, mask)
        return LanguageModelOutput(
            logits=project_logits(x, self.lm_head, logits_to_keep)
        )

    @property
    def layers(self):
        return self.model.visits

    def make_cache(self):
        return _LayerCaches(
            ArraysCache(size=2) if layer.kind == "linear_attention" else KVCache()
            for layer in self.layers
            if layer.kind != "mlp"
        )

    @staticmethod
    def sanitize(weights):
        return {
            k: (
                v.swapaxes(1, 2)
                if k.endswith("conv1d.weight") and v.shape[-1] != 1
                else v
            )
            for k, v in weights.items()
        }
