# Copyright © 2026 Neywa Labs Inc, Abdur Rahim

"""Inference kernels that retain Inkling 2's FP32 intermediate arithmetic."""

import math
from functools import lru_cache

import mlx.core as mx


@lru_cache(maxsize=None)
def _short_convolution(write_window, add_residual):
    source = r"""
        uint i = thread_position_in_grid.x;
        int B = x_shape[0], L = x_shape[1], C = x_shape[2];
        if (i >= B * L * C) return;
        int c = i % C, t = (i / C) % L, b = i / (C * L);
        float value = 0;
        for (int j = 0; j < W; ++j) {
            int p = t + j - W + 1;
            float xv = p < 0
                ? float(state[b * state_strides[0] + (p + W - 1) * state_strides[1]
                              + c * state_strides[2]])
                : ((HAS_MASK && !mask[b * mask_strides[0] + p * mask_strides[1]])
                    ? 0.0f
                    : float(x[b * x_strides[0] + p * x_strides[1] + c * x_strides[2]]));
            float w = weight[c * weight_strides[0] + j * weight_strides[1]];
            value = value + xv * w;
        }
        float input = float(x[b * x_strides[0] + t * x_strides[1] + c * x_strides[2]]);
        // Match the BF16 convolution output before the decoder's FP32 residual add.
        float result = float(T((value + input) / divisor));
    """
    inputs = ["state", "weight", "x", "mask", "divisor"]
    outputs = ["out"]
    if add_residual:
        inputs.append("residual")
        source += r"""
        result += float(residual[b * residual_strides[0] + t * residual_strides[1]
                                 + c * residual_strides[2]]);
        """
    source += "out[i] = OT(result);"
    if write_window:
        outputs.append("window")
        source += r"""
        int base = b * (W - 1 + L) * C + c;
        window[base + (W - 1 + t) * C] = input;
        if (t == 0) {
            for (int j = 0; j < W - 1; ++j) {
                window[base + j * C] = state[b * state_strides[0] + j * state_strides[1]
                                              + c * state_strides[2]];
            }
        }
        """
    return mx.fast.metal_kernel(
        name=f"inkling2_short_convolution_{int(write_window)}_{int(add_residual)}",
        input_names=inputs,
        output_names=outputs,
        ensure_row_contiguous=False,
        compile_options={"math_mode": "safe"},
        source=source,
    )


@lru_cache(maxsize=None)
def _divisor(width):
    return mx.array(math.sqrt(width + 1), mx.float32)


def short_convolution(
    state, weight, x, mask, width, residual=None, output_dtype=None, write_window=False
):
    """Return None off Metal, otherwise emit the output and optional FP32 window."""
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return None
    inputs = [state, weight, x, x if mask is None else mask, _divisor(width)]
    output_dtype = x.dtype if output_dtype is None else output_dtype
    shapes, dtypes = [x.shape], [output_dtype]
    if residual is not None:
        inputs.append(residual)
    if write_window:
        shapes.append((x.shape[0], width - 1 + x.shape[1], x.shape[2]))
        dtypes.append(mx.float32)
    outputs = _short_convolution(write_window, residual is not None)(
        inputs=inputs,
        template=[
            ("T", x.dtype),
            ("OT", output_dtype),
            ("W", width),
            ("HAS_MASK", mask is not None),
        ],
        grid=(x.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=shapes,
        output_dtypes=dtypes,
    )
    return outputs if write_window else outputs[0]


@lru_cache(maxsize=1)
def _attention_head_kernel():
    return mx.fast.metal_kernel(
        name="inkling2_prepare_attention_heads",
        input_names=["q", "k", "v", "r", "q_scale", "r_scale", "params"],
        output_names=["qo", "ko", "vo", "ro"],
        compile_options={"math_mode": "safe"},
        source=r"""
        // One SIMD group per row and head. Inputs are row-contiguous BF16.
        const uint lane = thread_index_in_simdgroup;
        const uint heads = q_shape[2], kv_heads = k_shape[2];
        const uint slot = threadgroup_position_in_grid.y;
        const uint row = threadgroup_position_in_grid.z;
        if (slot >= heads + 2 * kv_heads) {
            if (lane >= 16) return;
            const uint head = slot - heads - 2 * kv_heads;
            const uint base = (row * heads + head) * 16;
            // MLX sums a 16-element relative-position head sequentially.
            float sum = 0, own = 0;
            for (uint i = 0; i < 16; ++i) {
                float x = float(r[base + i]) * float(r_scale[head * 16 + i]);
                const float square = x * x;
                sum += square;
                if (i == lane) own = x;
            }
            float factor = params[1] / (metal::precise::sqrt(sum) + 1e-6f);
            ro[base + lane] = bfloat16_t(own * (factor > 1.0f ? 1.0f : factor));
            return;
        }
        const bool query = slot < heads;
        const bool value = slot >= heads + kv_heads;
        const uint head = query ? slot : slot - heads - (value ? kv_heads : 0);
        const uint offset = head * 128 + lane * 4;
        const uint base = row * (query ? heads : kv_heads) * 128 + offset;
        auto input = query ? q : (value ? v : k);
        auto output = query ? qo : (value ? vo : ko);
        // Match MLX's 128-wide reduction: four consecutive squares per lane,
        // followed by a SIMD sum. Keep the square's FP32 rounding point.
        float xs[4], sum = 0;
        for (uint i = 0; i < 4; ++i) {
            xs[i] = float(input[base + i]);
            if (query) xs[i] *= float(q_scale[offset + i]);
            const float square = xs[i] * xs[i];
            sum += square;
        }
        sum = simd_sum(sum);
        float factor;
        if (value) {
            factor = metal::precise::rsqrt(sum / 128.0f + params[2]);
        } else {
            float ratio = params[0] / (metal::precise::sqrt(sum) + 1e-6f);
            // mx.minimum propagates a NaN norm to the entire head.
            factor = ratio > 1.0f ? 1.0f : ratio;
        }
        for (uint i = 0; i < 4; ++i) output[base + i] = bfloat16_t(xs[i] * factor);
        """,
    )


@lru_cache(maxsize=16)
def _head_parameters(clip, rel_clip, eps):
    return mx.array([clip, rel_clip, eps], dtype=mx.float32)


def prepare_attention_heads(q, k, v, r, q_scale, r_scale, clip, rel_clip, eps):
    """Return Q/K/R after clipping and V after RMSNorm, or None for the MLX path."""
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return None
    batch, rows, heads, dim = q.shape
    kv_heads = k.shape[2]
    if (
        batch != 1
        or not 1 <= rows <= 8
        or dim != 128
        or k.shape != (batch, rows, kv_heads, dim)
        or v.shape != k.shape
        or r.shape != (batch, rows, heads, 16)
        or q_scale.shape != (heads, dim)
        or r_scale.shape != (heads, 16)
        or any(a.dtype != mx.bfloat16 for a in (q, k, v, r, q_scale, r_scale))
    ):
        return None
    return _attention_head_kernel()(
        inputs=[q, k, v, r, q_scale, r_scale, _head_parameters(clip, rel_clip, eps)],
        grid=(32, 2 * (heads + kv_heads), rows),
        threadgroup=(32, 1, 1),
        output_shapes=[q.shape, k.shape, v.shape, r.shape],
        output_dtypes=[mx.bfloat16] * 4,
    )


def _uses_metal():
    return mx.metal.is_available() and mx.default_device() == mx.gpu


_FLOATS = (mx.float32, mx.bfloat16, mx.float16)


@lru_cache(maxsize=16)
def _scalar(value):
    return mx.array([value], mx.float32)


@lru_cache(maxsize=1)
def _message_controller_kernels():
    # N rows share each weight read. Products and sums stay in FP32; the
    # normalized inputs and the down projection round to BF16 as in MLX.
    down = r"""
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sid = simdgroup_index_in_threadgroup;
        const uint H = x_shape[1], R = down_shape[0];
        threadgroup float partial[16 * N], scale[2 * N];
        float sums[2 * N] = {};
        for (uint j = tid; j < H; j += 256) {
            for (int t = 0; t < N; ++t) {
                const float a = float(x[t * H + j]), b = float(msg[t * H + j]);
                sums[2 * t] = fma(a, a, sums[2 * t]);
                sums[2 * t + 1] = fma(b, b, sums[2 * t + 1]);
            }
        }
        for (int i = 0; i < 2 * N; ++i) {
            const float s = simd_sum(sums[i]);
            if (lane == 0) partial[i * 8 + sid] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < uint(2 * N)) {
            float s = 0.0f;
            for (int i = 0; i < 8; ++i) s += partial[tid * 8 + i];
            scale[tid] = metal::precise::rsqrt(s / float(H) + eps[0]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Two rank rows per threadgroup.
        const uint first = 2 * threadgroup_position_in_grid.x;
        for (uint r = first; r < min(first + 2, R); ++r) {
            float acc[N] = {};
            for (uint j = tid; j < H; j += 256) {
                const float wx = float(down[r * 2 * H + j]);
                const float wm = float(down[r * 2 * H + H + j]);
                for (int t = 0; t < N; ++t) {
                    const float a = bfloat16_t(float(x[t * H + j]) * scale[2 * t]);
                    const float b = bfloat16_t(float(msg[t * H + j]) * scale[2 * t + 1]);
                    acc[t] = fma(b, wm, fma(a, wx, acc[t]));
                }
            }
            for (int t = 0; t < N; ++t) {
                const float s = simd_sum(acc[t]);
                if (lane == 0) partial[t * 8 + sid] = s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < uint(N)) {
                float s = 0.0f;
                for (int i = 0; i < 8; ++i) s += partial[tid * 8 + i];
                hidden[tid * R + r] = float(bfloat16_t(s));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    """
    up = r"""
        // Each SIMD group computes four channels.
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint H = x_shape[1], R = hidden_shape[1];
        threadgroup float h[64 * N];
        for (uint i = tid; i < uint(N) * R; i += 256) h[i] = hidden[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint first =
            (threadgroup_position_in_grid.x * 8 + simdgroup_index_in_threadgroup) * 4;
        for (uint c = first; c < min(first + 4, H); ++c) {
            float f[N] = {}, g[N] = {};
            for (uint r = lane; r < R; r += 32) {
                const float fw = float(forget[c * R + r]), gw = float(gain[c * R + r]);
                for (int t = 0; t < N; ++t) {
                    f[t] = fma(h[t * R + r], fw, f[t]);
                    g[t] = fma(h[t * R + r], gw, g[t]);
                }
            }
            for (int t = 0; t < N; ++t) {
                const float fs = simd_sum(f[t]), gs = simd_sum(g[t]);
                if (lane == 0) {
                    out[t * H + c] = (1.0f - metal::precise::tanh(fs)) * float(x[t * H + c])
                        + metal::precise::tanh(gs) * float(msg[t * H + c]);
                }
            }
        }
    """
    return (
        mx.fast.metal_kernel(
            name="inkling2_message_controller_down",
            input_names=["x", "msg", "down", "eps"],
            output_names=["hidden"],
            compile_options={"math_mode": "safe"},
            source=down,
        ),
        mx.fast.metal_kernel(
            name="inkling2_message_controller_up",
            input_names=["x", "msg", "hidden", "forget", "gain"],
            output_names=["out"],
            compile_options={"math_mode": "safe"},
            source=up,
        ),
    )


def message_controller(x, message, down_weight, forget_weight, gain_weight, eps):
    """Return the controller blend for 1-8 rows, or None for the MLX path."""
    if not _uses_metal() or x.ndim == 0 or message.shape != x.shape:
        return None
    shape, width, rank = x.shape, x.shape[-1], down_weight.shape[0]
    rows = x.size // width if width else 0
    if (
        not 1 <= rows <= 8
        or not 1 <= rank <= 64
        or x.dtype not in (mx.float32, mx.bfloat16)
        or message.dtype not in (mx.float32, mx.bfloat16)
        or down_weight.shape != (rank, 2 * width)
        or forget_weight.shape != (width, rank)
        or gain_weight.shape != (width, rank)
        or any(
            w.dtype != mx.bfloat16 for w in (down_weight, forget_weight, gain_weight)
        )
    ):
        return None
    down, up = _message_controller_kernels()
    x, message = x.reshape(rows, width), message.reshape(rows, width)
    hidden = down(
        inputs=[x, message, down_weight, _scalar(float(eps))],
        template=[("N", rows)],
        grid=((rank + 1) // 2 * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, rank)],
        output_dtypes=[mx.float32],
    )[0]
    return up(
        inputs=[x, message, hidden, forget_weight, gain_weight],
        template=[("N", rows)],
        grid=((width + 31) // 32 * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, width)],
        output_dtypes=[mx.float32],
    )[0].reshape(shape)


# Softmax over K states per row and query, then a weighted sum of the states.
# Sums of squares and query dots share one pass: dot(v * s, q) == s * dot(v, q).
_SOFTMAX_MIX = r"""
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sid = simdgroup_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.y;
    const uint H = query_shape[1];
    constexpr int M = K * (Q + 1);
    threadgroup float partial[8 * M], total[M], value_scale[K], weights[Q * K];
    float acc[M] = {};
    float v[K];
    for (uint j = tid; j < H; j += 256) {
        LOAD_STATES
        for (int k = 0; k < K; ++k) acc[k] = fma(v[k], v[k], acc[k]);
        for (int q = 0; q < Q; ++q) {
            const float qv = float(query[q * H + j]);
            for (int k = 0; k < K; ++k) acc[K + q * K + k] = fma(v[k], qv, acc[K + q * K + k]);
        }
    }
    for (int m = 0; m < M; ++m) {
        const float s = simd_sum(acc[m]);
        if (lane == 0) partial[m * 8 + sid] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = sid; m < uint(M); m += 8) {
        const float s = simd_sum(lane < 8 ? partial[m * 8 + lane] : 0.0f);
        if (lane == 0) total[m] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        const float inv_sqrt_h = metal::precise::rsqrt(float(H));
        float key_scale[K];
        for (int k = 0; k < K; ++k) {
            const float inv_rms = metal::precise::rsqrt(total[k] / float(H) + 1e-6f);
            key_scale[k] = NORM_KEYS ? inv_rms : 1.0f;
            value_scale[k] = NORM_VALUES ? inv_rms : 1.0f;
        }
        for (int q = 0; q < Q; ++q) {
            float score[K], top = -INFINITY, sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                score[k] = total[K + q * K + k] * key_scale[k] * inv_sqrt_h;
                top = max(top, score[k]);
            }
            for (int k = 0; k < K; ++k) {
                score[k] = metal::precise::exp(score[k] - top);
                sum += score[k];
            }
            for (int k = 0; k < K; ++k) weights[q * K + k] = score[k] / sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < H; j += 256) {
        LOAD_STATES
        for (int q = 0; q < Q; ++q) {
            float mixed = 0.0f;
            for (int k = 0; k < K; ++k) {
                mixed = fma(weights[q * K + k], v[k] * value_scale[k], mixed);
            }
            out[(row * Q + q) * H + j] = mixed;
        }
    }
"""


@lru_cache(maxsize=None)
def _softmax_mix_kernel(states, stacked):
    # A list of states keeps its own buffers and dtypes, so no stack is needed.
    if stacked:
        names = ["bank"]
        load = "for (int k = 0; k < K; ++k) v[k] = float(bank[(row * K + k) * H + j]);"
    else:
        names = [f"s{k}" for k in range(states)]
        load = " ".join(f"v[{k}] = float(s{k}[row * H + j]);" for k in range(states))
    return mx.fast.metal_kernel(
        name=f"inkling2_softmax_mix_{'bank' if stacked else 'list'}{states}",
        input_names=[*names, "query"],
        output_names=["out"],
        compile_options={"math_mode": "safe"},
        source=f"constexpr int K = {states};\n"
        + _SOFTMAX_MIX.replace("LOAD_STATES", load),
    )


def _softmax_mix(inputs, states, stacked, rows, query, norm_keys, norm_values):
    return _softmax_mix_kernel(states, stacked)(
        inputs=[*inputs, query],
        template=[
            ("Q", query.shape[0]),
            ("NORM_KEYS", norm_keys),
            ("NORM_VALUES", norm_values),
        ],
        grid=(256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, *query.shape)],
        output_dtypes=[mx.float32],
    )[0]


def attention_residual(states, query, normalize_values):
    """Return the attention residual over unstacked states, or None for MLX."""
    if not _uses_metal() or not 1 <= len(states) <= 8 or states[0].ndim == 0:
        return None
    shape, width = states[0].shape, states[0].shape[-1]
    rows = states[0].size // width if width else 0
    if (
        not 1 <= rows <= 65535
        or query.ndim not in (1, 2)
        or query.shape[-1] != width
        or not 1 <= query.size // width <= 4
        or query.dtype not in _FLOATS
        or any(s.shape != shape or s.dtype not in _FLOATS for s in states)
    ):
        return None
    query = query.reshape(-1, width)
    out = _softmax_mix(
        [s.reshape(rows, width) for s in states],
        len(states),
        False,
        rows,
        query,
        True,
        bool(normalize_values),
    )
    return out.reshape(*shape[:-1], *query.shape)


def message_query_attention(bank, query):
    """Return softmax(query @ bank^T / sqrt(H)) @ bank, or None for MLX."""
    if not _uses_metal() or bank.ndim < 2 or query.ndim != 2:
        return None
    *batch, states, width = bank.shape
    rows = bank.size // (states * width) if states * width else 0
    if (
        not 1 <= states <= 8
        or not 1 <= rows <= 65535
        or query.shape[1] != width
        or not 1 <= query.shape[0] <= 4
        or bank.dtype not in _FLOATS
        or query.dtype not in _FLOATS
    ):
        return None
    out = _softmax_mix(
        [bank.reshape(rows, states, width)], states, True, rows, query, False, False
    )
    return out.reshape(*batch, *query.shape)
