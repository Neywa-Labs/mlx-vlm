"""Small decode kernels for the GLM-5.4 checkpoint layout."""

from functools import lru_cache, partial

import mlx.core as mx
import mlx.nn as nn

from ..fast_ops import _affine_exact_header
from ..switch_layers import QuantizedSwitchLinear, SwiGLU


@lru_cache(maxsize=1)
def _rope_kernel():
    return mx.fast.metal_kernel(
        name="glm_loop_mla_rope",
        input_names=["query", "kv", "cs", "sn"],
        output_names=["qr", "kr"],
        source=r"""
        uint i = thread_index_in_simdgroup;
        uint head = threadgroup_position_in_grid.y;
        uint t = threadgroup_position_in_grid.z;
        // The extra SIMD group writes the single rotary cache row.
        bool key = head == 64;
        uint src = key ? t * 576 + 512 : (t * 64 + head) * 256 + 192;
        const device T* pair = (key ? kv : query) + src + 2 * i;
        T c = cs[t * 32 + i], s = sn[t * 32 + i];
        // Preserve the model's rounding at both products before the add.
        volatile T ac = pair[0] * c, bs = pair[1] * s;
        volatile T bc = pair[1] * c, as_ = pair[0] * s;
        T a = ac - bs, b = bc + as_;
        if (key) {
            kr[t * 64 + i] = a;
            kr[t * 64 + 32 + i] = b;
        } else {
            device T* dst = qr + (head * L + t) * 64 + i;
            dst[0] = a * T(0.0625f);
            dst[32] = b * T(0.0625f);
        }
        """,
    )


def rotate_decode(query, kv, embeddings):
    length = query.shape[1]
    return _rope_kernel()(
        inputs=[query, kv, *embeddings],
        template=[("T", query.dtype), ("L", length)],
        grid=(32, 65, length),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, 64, length, 64), (1, 1, length, 64)],
        output_dtypes=[query.dtype, query.dtype],
    )


@partial(mx.compile, shapeless=True)
def _latent_attention(q, scaled_rotary, latent, keys, scale):
    # Reuse the same graph as the cache grows. Attention sees one bank,
    # including duplicate positions when the two loop visits overlap.
    bias = scaled_rotary @ keys.swapaxes(-1, -2)
    return mx.fast.scaled_dot_product_attention(
        q, latent, latent, scale=scale, mask=bias
    )


@lru_cache(maxsize=1)
def _route_kernel():
    return mx.fast.metal_kernel(
        name="glm_loop_select_experts",
        input_names=["scores", "bias"],
        output_names=["indices", "weights"],
        source=r"""
        uint lane = thread_index_in_simdgroup;
        uint row = threadgroup_position_in_grid.y;
        float candidates[8];
        for (uint j = 0; j < 8; ++j) {
            uint i = j * 32 + lane;
            candidates[j] = scores[row * 256 + i] + bias[i];
        }
        // Select by corrected score, normalize by the original sigmoid.
        float selected[8];
        float total = 0;
        for (uint k = 0; k < 8; ++k) {
            uint winner = 0;
            for (uint j = 1; j < 8; ++j)
                if (candidates[j] > candidates[winner]) winner = j;
            float best = simd_max(candidates[winner]);
            uint i = winner * 32 + lane;
            uint id = min(simd_min(candidates[winner] == best ? i : 256u), 255u);
            if (i == id) candidates[winner] = -INFINITY;
            if (lane == k) indices[row * 8 + k] = id;
            selected[k] = scores[row * 256 + id];
            total += selected[k];
        }
        if (lane < 8) weights[row * 8 + lane] = (selected[lane] / total) * 2.5f;
        """,
    )


def route_decode(gates, bias):
    shape = (*gates.shape[:-1], 8)
    return _route_kernel()(
        inputs=[mx.sigmoid(gates), bias],
        grid=(32, gates.size // 256, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[shape, shape],
        output_dtypes=[mx.uint32, mx.float32],
    )


@mx.compile
def combine_experts(routed, scores, shared):
    return (routed * scores[..., None]).sum(axis=-2).astype(routed.dtype) + shared


@lru_cache(maxsize=1)
def _cache_kernel():
    return mx.fast.metal_kernel(
        name="glm_loop_read_kv",
        input_names=["latent", "keys", "indices", "local_latent", "local_keys"],
        output_names=["gathered", "rotary"],
        source=r"""
        uint row = threadgroup_position_in_grid.y;
        uint col = thread_position_in_grid.x;
        uint count = SPARSE ? indices_shape[3] : latent_shape[2];
        bool local = row >= count;
        uint src = local ? row - count : (SPARSE ? indices[row] : row);
        // Keep the latent and rotary arrays separate for the two matmuls.
        bool rope = col >= 128;
        const device T* bank = rope ? (local ? local_keys : keys)
                                    : (local ? local_latent : latent);
        device T* output = rope ? rotary : gathered;
        uint width = rope ? 16 : 128;
        uint offset = rope ? col - 128 : col;
        using V = vec<T, 4>;
        ((device V*)output)[row * width + offset] =
            ((const device V*)bank)[src * width + offset];
        """,
    )


def read_cache(latent, keys, indices, window):
    """Gather both banks directly into attention order in one dispatch."""
    sparse = indices is not None
    count = indices.size if sparse else latent.shape[2]
    if window is not None:
        count += window[0].shape[2]
    return _cache_kernel()(
        inputs=[
            latent,
            keys,
            indices if sparse else keys.view(mx.uint32),
            *(window if window is not None else (latent, keys)),
        ],
        template=[("T", latent.dtype), ("SPARSE", sparse)],
        grid=(144, count, 1),
        threadgroup=(144, 1, 1),
        output_shapes=[(1, 1, count, 512), (1, 1, count, 64)],
        output_dtypes=[latent.dtype, latent.dtype],
    )


def latent_attention(q, scaled_rotary, latent, keys, scale):
    # The tile layout and split-K order are validated on M3 Ultra. Shorter
    # banks can use more than two partitions, so leave those to MLX.
    if (
        q.dtype == mx.bfloat16
        and latent.shape[2] > 160
        and q.shape == (1, 64, 1, 512)
        and scaled_rotary.shape == (1, 64, 1, 64)
        and latent.shape == (1, 1, latent.shape[2], 512)
        and keys.shape == (1, 1, latent.shape[2], 64)
        and scale == 0.0625
        and q.dtype == scaled_rotary.dtype == latent.dtype == keys.dtype
        and mx.default_device() == mx.gpu
        and mx.device_info().get("architecture") == "applegpu_g15d"
    ):
        scores = mla_scores(q, scaled_rotary, latent, keys)
        return _weighted_values(scores, latent)
    return _latent_attention(q, scaled_rotary, latent, keys, scale)


@lru_cache(maxsize=1)
def _scores_kernel():
    return mx.fast.metal_kernel(
        name="glm_loop_mla_scores",
        input_names=["query", "rope", "latent", "keys"],
        output_names=["scores"],
        header="#include <metal_simdgroup_matrix>\n",
        source=r"""
        // One SIMD group covers 16 query heads and 16 cached positions.
        // Overlap loads on the last tile, but write each position only once.
        uint head = threadgroup_position_in_grid.y * 16;
        uint start = threadgroup_position_in_grid.x * 16;
        uint n = latent_shape[2];
        simdgroup_float8x8 dot[2][2], bias[2][2], first[2][2];
        auto zero = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                dot[i][j] = zero;
                bias[i][j] = zero;
            }
        }
        // Match the two partial sums of MLX split-K for 161..512 keys.
        // The final 64 columns form a separately rounded rotary product.
        for (uint k = 0; k < 576; k += 8) {
            if (n <= 512 && k == 256) {
                for (int i = 0; i < 2; ++i) {
                    for (int j = 0; j < 2; ++j) {
                        first[i][j] = dot[i][j];
                        dot[i][j] = zero;
                    }
                }
            }
            bool rot = k >= 512;
            uint stride = rot ? 64 : 512;
            uint offset = rot ? k - 512 : k;
            simdgroup_matrix<T, 8, 8> q[2], a[2];
            for (int i = 0; i < 2; ++i) {
                uint row = min(start + i * 8, n - 8);
                simdgroup_load(q[i], (rot ? rope : query) +
                    (head + i * 8) * stride + offset, stride);
                simdgroup_load(a[i], (rot ? keys : latent) +
                    row * stride + offset, stride, ulong2(0), true);
            }
            for (int i = 0; i < 2; ++i) {
                for (int j = 0; j < 2; ++j) {
                    if (rot)
                        simdgroup_multiply_accumulate(bias[i][j], q[i], a[j], bias[i][j]);
                    else
                        simdgroup_multiply_accumulate(dot[i][j], q[i], a[j], dot[i][j]);
                }
            }
        }
        uint lane = thread_index_in_simdgroup;
        uint row = head + (lane / 16) * 4 + (lane % 8) / 2;
        uint col = (lane / 8 % 2) * 4 + (lane % 2) * 2;
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                uint base = start + j * 8;
                uint pos = min(base, n - 8) + col;
                for (int z = 0; z < 2; ++z) {
                    if (pos + z < base) continue;
                    float value = dot[i][j].thread_elements()[z];
                    if (n <= 512) value += first[i][j].thread_elements()[z];
                    scores[(row + 8*i)*n + pos + z] =
                        T(value * 0.0625f) + T(bias[i][j].thread_elements()[z]);
                }
            }
        }
        """,
    )


def mla_scores(query, rope, latent, keys):
    n = latent.shape[2]
    return _scores_kernel()(
        inputs=[query, rope, latent, keys],
        template=[("T", query.dtype)],
        grid=(32 * ((n + 15) // 16), 4, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, 64, 1, n)],
        output_dtypes=[query.dtype],
    )[0]


@partial(mx.compile, shapeless=True)
def _weighted_values(scores, latent):
    probs = mx.softmax(scores, axis=-1, precise=True)
    return mx.where(mx.isnan(probs), 0, probs) @ latent


@lru_cache(maxsize=1)
def _gate_kernel():
    return mx.fast.metal_kernel(
        name="glm_loop_gate_dot",
        input_names=["x", "weights"],
        output_names=["gates"],
        source=r"""
        uint row = threadgroup_position_in_grid.y;
        uint lane = thread_index_in_simdgroup;
        uint group = simdgroup_index_in_threadgroup;
        threadgroup float sums[8];
        float dot = 0;
        for (int i = 4 * (group * 32 + lane); i < 6144; i += 1024) {
            for (int j = 0; j < 4; ++j)
                dot += float(weights[row * 6144 + i + j]) * float(x[i + j]);
        }
        for (int stride = 16; stride; stride >>= 1)
            dot += simd_shuffle_down(dot, stride);
        if (!lane) sums[group] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!group && !lane) {
            for (int i = 1; i < 8; ++i) dot += sums[i];
            gates[row] = dot;
        }
        """,
    )


def gate_dot(x, w):
    """Match the FP32 router GEMV reduction without expanding its BF16 matrix."""
    return _gate_kernel()(
        inputs=[x, w],
        grid=(256, 256, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, 1, 256)],
        output_dtypes=[mx.float32],
    )[0]


@lru_cache(maxsize=2)
def _experts_kernel(up):
    # The ninth row uses the shared matrices directly, without copying
    # a shared expert into each of the 256-expert checkpoint tensors.
    names = ("up", "gate") if up else ("down",)
    params = [
        f"{name}_{suffix}"
        for name in names
        for suffix in ("w", "sc", "bs", "shared_w", "shared_sc", "shared_bs")
    ]
    dots = "".join(f"""
                acc[{idx}][i] += affine4_qdot_exact(
                    ((const device uint8_t*)(shared ? {p}_shared_w : {p}_w)) + offset/2, values,
                    float((shared ? {p}_shared_sc : {p}_sc)[offset/64]),
                    float((shared ? {p}_shared_bs : {p}_bs)[offset/64]), sum);
        """ for idx, p in enumerate(names))
    store_gate = (
        """
            T gate = T(simd_sum(acc[1][i]));
            if (lane == 0) gate_y[route * N + row + i] = gate;
    """
        if up
        else ""
    )
    return mx.fast.metal_kernel(
        name=f"glm_loop_experts_{names[0]}",
        input_names=["x", "indices", *params],
        output_names=["y", "gate_y"] if up else ["y"],
        header=_affine_exact_header(4, 64, 2, 2),
        source=r"""
        uint lane = thread_index_in_simdgroup;
        uint route = threadgroup_position_in_grid.z;
        uint row = threadgroup_position_in_grid.y * ROWS_PER_TG +
                   simdgroup_index_in_threadgroup * RESULTS_PER_SIMDGROUP;
        bool shared = route == 8;
        uint base = (shared ? 0u : uint(indices[route]) * N) + row;
        uint src = (UP ? 0 : route * K) + lane * VALUES_PER_THREAD;
        constexpr int R = RESULTS_PER_SIMDGROUP;
        float acc[2][R] = {};
        for (int k = 0; k < K; k += BLOCK_SIZE) {
            float values[VALUES_PER_THREAD];
            float sum = load_affine4_vector_exact<T>(x + src + k, values);
            #pragma unroll
            for (int i = 0; i < R; ++i) {
                uint offset = (base + i) * K + lane * VALUES_PER_THREAD + k;
        """
        + dots
        + r"""
            }
        }
        for (uint i = 0; i < R; ++i) {
            T value = T(simd_sum(acc[0][i]));
            if (lane == 0) y[route * N + row + i] = value;
        """
        + store_gate
        + r"""
        }
        """,
    )


def _expert_projection(switch, shared, x, indices, up):
    k, n = (6144, 2048) if up else (2048, 6144)
    names = ("up_proj", "gate_proj") if up else ("down_proj",)
    params = [
        getattr(getattr(module, name), field)
        for name in names
        for module in (switch, shared)
        for field in ("weight", "scales", "biases")
    ]
    outputs = _experts_kernel(up)(
        inputs=[x, indices, *params],
        template=[("T", x.dtype), ("K", k), ("N", n), ("UP", up)],
        grid=(32, n // 2, 9),
        threadgroup=(32, 2, 1),
        output_shapes=[(1, 1, 9, n)] * len(names),
        output_dtypes=[x.dtype] * len(names),
    )
    return switch.activation(*outputs) if up else outputs[0]


def joint_experts(switch, shared, x, indices, scores):
    """Project eight routed experts and one shared expert in the same grid."""
    if (
        x.shape != (1, 1, 6144)
        or x.dtype != mx.bfloat16
        or indices.shape != (1, 1, 8)
        or indices.dtype != mx.uint32
        or type(switch.activation) is not SwiGLU
        or not mx.metal.is_available()
        or mx.default_device() != mx.gpu
    ):
        return None
    for module, cls, leading in (
        (switch, QuantizedSwitchLinear, (256,)),
        (shared, nn.QuantizedLinear, ()),
    ):
        for name in ("up_proj", "gate_proj", "down_proj"):
            layer = getattr(module, name)
            k, n = (2048, 6144) if name == "down_proj" else (6144, 2048)
            if (
                type(layer) is not cls
                or layer.mode != "affine"
                or layer.bits != 4
                or layer.group_size != 64
                or "bias" in layer
                or layer.weight.shape != (*leading, n, k // 8)
                or layer.weight.dtype != mx.uint32
                or layer.biases is None
                or layer.scales.dtype != x.dtype
                or layer.biases.dtype != x.dtype
                or layer.scales.shape != (*leading, n, k // 64)
                or layer.biases.shape != layer.scales.shape
            ):
                return None
    act = _expert_projection(switch, shared, x, indices, True)
    y = _expert_projection(switch, shared, act, indices, False)
    return combine_experts(y[:, :, :8], scores, y[:, :, 8])
