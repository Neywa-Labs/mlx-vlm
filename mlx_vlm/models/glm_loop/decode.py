"""Small decode kernels for the GLM-5.4 checkpoint layout."""

from functools import lru_cache, partial

import mlx.core as mx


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
def latent_attention(q, scaled_rotary, latent, keys, scale):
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
