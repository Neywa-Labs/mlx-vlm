# Copyright © 2026 Neywa Labs Inc.

"""Affine and NVFP4 projection kernels with native decoding arithmetic."""

from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn

_BLOCK_POSITION = r"""
const int lane = thread_index_in_simdgroup;
const int kl = lane % L;
const int row = (threadgroup_position_in_grid.y * SG * (32 / L) +
    simdgroup_index_in_threadgroup * (32 / L) + lane / L) * R;
const int r = min(row, N - 1);
const int first = threadgroup_position_in_grid.x * V;
float result[R * V] = {0};
"""

_BLOCK_STORE = r"""
for (int rv = 0; rv < R * V; ++rv) {
    const int rr = rv / V;
    const int v = rv % V;
    if constexpr (SINGLE && QUANTIZED) {
        result[rv] = simd_sum(result[rv]);
    } else {
        #pragma unroll
        for (int step = L / 2; step >= 1; step /= 2)
            result[rv] += simd_shuffle_down(result[rv], step);
    }
    if (kl == 0 && row + rr < N && first + v < M)
        out[(first + v) * N + row + rr] = O(result[rv]);
}
"""


@lru_cache(maxsize=1)
def _nvfp4_kernel():
    return mx.fast.metal_kernel(
        name="nvfp4_verify_qmv",
        input_names=["x", "weight", "scales"],
        output_names=["out"],
        source=_BLOCK_POSITION + r"""
        for (int g = kl; g < K / 16; g += L) {
            float scale[R];
            float4 decoded[R][4];
            #pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                int wr = min(row + rr, N - 1);
                const device ushort* w = (const device ushort*)weight + wr * K / 4;
                uchar bits = scales[wr * (K / 16) + g];
                int exponent = (bits >> 3) & 15;
                float s = exponent == 0 ? float(bits & 7) / 512.0f :
                    ldexp(float(8 + (bits & 7)), exponent - 10);
                if (bits & 128) s = -s;
                if ((bits & 127) == 127) s = NAN;
                scale[rr] = s;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ushort packed = w[g * 4 + j];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int q = (packed >> (i * 4)) & 15;
                        // E2M1 becomes an exact half after an exponent shift.
                        ushort h = ((q & 8) << 12) | ((q & 7) << 9);
                        decoded[rr][j][i] = float(as_type<half>(h) * half(16384));
                    }
                }
            }
            #pragma unroll
            for (int v = 0; v < V; ++v) {
                const device vec<T, 4>* xv = (const device vec<T, 4>*)x +
                    min(first + v, M - 1) * (K / 4) + g * 4;
                float acc[R] = {0};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float4 a = float4(xv[j]);
                    #pragma unroll
                    for (int rr = 0; rr < R; ++rr) {
                        float4 d = decoded[rr][j];
                        if constexpr (SINGLE)
                            acc[rr] += a[0] * d[0] + a[1] * d[1] +
                                a[2] * d[2] + a[3] * d[3];
                        else
                            acc[rr] += dot(d, a);
                    }
                }
                #pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    if constexpr (SINGLE) {
                        // QMV rounds the scaled group dot before adding it;
                        // a single expression would contract this into FMA.
                        float scaled = scale[rr] * acc[rr];
                        result[rr * V + v] += scaled;
                    } else {
                        result[rr * V + v] += scale[rr] * acc[rr];
                    }
                }
            }
        }
        """ + _BLOCK_STORE,
    )


@lru_cache(maxsize=1)
def _nvfp4_batch_kernel():
    # Decode one four-weight group at a time. Keeping the whole 16-weight
    # group live for several output rows and vectors increases register use.
    # The dot, scaled accumulation, and final lane reduction are unchanged.
    return mx.fast.metal_kernel(
        name="nvfp4_verify_interleaved_qmv",
        input_names=["x", "weight", "scales"],
        output_names=["out"],
        source=_BLOCK_POSITION + r"""
        for (int g = kl; g < K / 16; g += L) {
            float acc[R * V] = {0};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float4 decoded[R];
                #pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    int wr = min(row + rr, N - 1);
                    ushort packed = ((const device ushort*)weight)[
                        wr * (K / 4) + g * 4 + j];
                    ushort4 codes = (ushort4(packed) >> ushort4(0, 4, 8, 12)) &
                        ushort(15);
                    ushort4 bits = ((codes & ushort(8)) << 12) |
                        ((codes & ushort(7)) << 9);
                    decoded[rr] = float4(as_type<half4>(bits) * half(16384));
                }
                #pragma unroll
                for (int v = 0; v < V; ++v) {
                    float4 a = float4(((const device vec<T, 4>*)x)[
                        min(first + v, M - 1) * (K / 4) + g * 4 + j]);
                    #pragma unroll
                    for (int rr = 0; rr < R; ++rr)
                        acc[rr * V + v] += dot(decoded[rr], a);
                }
            }
            #pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                uchar bits = scales[min(row + rr, N - 1) * (K / 16) + g];
                // E4M3 scales are exact in FP16, including subnormals.
                ushort encoded = ushort(((bits & 128) << 8) | ((bits & 127) << 7));
                float scale = float(as_type<half>(encoded) * half(256));
                if ((bits & 127) == 127) scale = NAN;
                #pragma unroll
                for (int v = 0; v < V; ++v)
                    result[rr * V + v] += scale * acc[rr * V + v];
            }
        }
        """ + _BLOCK_STORE,
    )


@lru_cache(maxsize=1)
def _affine_kernel():
    # The reduction follows MLX's qmv_wide_impl. As in
    # Mistral Large 4's verifier, vector tiles revisit the same output rows.
    return mx.fast.metal_kernel(
        name="affine_batch_qmv",
        input_names=["x", "weight", "scales", "biases"],
        output_names=["out"],
        source=r"""
        const int lane = thread_index_in_simdgroup;
        const int kl = lane % 8;
        const int row = threadgroup_position_in_grid.y * SG * 4 +
            simdgroup_index_in_threadgroup * 4 + lane / 8;
        const int r = min(row, N - 1);
        const device uchar* w = (const device uchar*)weight + r * K * BITS / 8;
        for (int chunk = threadgroup_position_in_grid.x;
             chunk < (M + V - 1) / V; chunk += threadgroups_per_grid.x) {
            int first = chunk * V;
            float result[V] = {0};
            for (int g = kl; g < K / GS; g += 8) {
                float scale = scales[r * (K / GS) + g];
                float bias = biases[r * (K / GS) + g];
                #pragma unroll
                for (int sc = 0; sc < GS / 8; ++sc) {
                    int k = g * GS + sc * 8;
                    float decoded[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int shift = (i * BITS) % 8;
                        int mask = ((1 << BITS) - 1) << shift;
                        decoded[i] = (scale / float(1 << shift)) *
                            (w[(k + i) * BITS / 8] & mask) + bias;
                    }
                    #pragma unroll
                    for (int v = 0; v < V; ++v) {
                        const device T* xv = x + min(first + v, M - 1) * K + k;
                        float acc = 0;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) acc += float(xv[i]) * decoded[i];
                        result[v] += acc;
                    }
                }
            }
            for (int v = 0; v < V; ++v) {
                result[v] += simd_shuffle_down(result[v], 4);
                result[v] += simd_shuffle_down(result[v], 2);
                result[v] += simd_shuffle_down(result[v], 1);
                if (kl == 0 && row < N && first + v < M)
                    out[(first + v) * N + row] = T(result[v]);
            }
        }
        """,
    )


def native_nvfp4_block(layer, x):
    """Share NVFP4 weights across positions with the native batch reduction."""
    if (
        type(layer) not in (nn.QuantizedLinear, nn.QuantizedEmbedding)
        or layer.training
        or not mx.metal.is_available()
        or mx.default_device() != mx.gpu
        or x.ndim != 3
        or not 1 <= x.shape[0] <= 8
        or not 2 <= x.shape[1] <= 8
        or x.dtype not in (mx.bfloat16, mx.float16)
        or layer.mode != "nvfp4"
        or layer.bits != 4
        or layer.group_size != 16
        or x.shape[-1] % 512
        or x.shape[-1] != layer.scales.shape[-1] * 16
    ):
        return None
    batch, length, dims = x.shape
    outputs = layer.weight.shape[0]
    if batch > 1:
        # Older GPUs can dispatch these batch sizes to GEMM instead of QMV.
        architecture = mx.device_info().get("architecture", "").split("_g")[-1][:2]
        if not architecture.isdigit() or int(architecture) < 15:
            return None
    # Keep narrow outputs on native dispatch, which can split the reduction.
    if dims >= 16 * outputs:
        return None

    # Two requests can share two positions in native QMV-wide without
    # crossing its six-row matrix-kernel threshold.
    native_positions = 2 if batch == 2 else 0
    nax_available = getattr(mx.metal, "is_nax_available", None)
    if batch >= 6 and nax_available is not None:
        # Newer MLX versions use matrix arithmetic for eligible small batches.
        # The scalar kernel below cannot reproduce that reduction. On devices
        # without NAX, use independent native Bx1 projections.
        if not nax_available():
            native_positions = 1
        else:
            minimum = 2048 if batch < 8 or batch * outputs < 16384 else 1024
            if dims >= minimum and outputs >= minimum and outputs % 32 == 0:
                # NAX uses the same reduction for up to sixteen rows. Keep
                # larger draft blocks within that dispatch range.
                native_positions = 16 // batch
            elif batch == 8 and 2048 <= outputs <= 8192 and outputs % 64 == 0:
                # Smaller inner dimensions can use native split-K instead.
                # Its partitioning depends on M, so preserve each Bx1 call.
                native_positions = 1
    if native_positions:
        project = layer.as_linear if type(layer) is nn.QuantizedEmbedding else layer
        parts = []
        for start in range(0, length, native_positions):
            # A contiguous view can still have an unaligned base offset.
            # Materialize it as independent native Bx1 calls would.
            part = mx.asarray(x[:, start : start + native_positions], copy=True)
            parts.append(project(part))
        return mx.concatenate(parts, axis=1)

    # Flatten B and T only for weight reuse. The reduction must still match
    # B-row decoding: singleton QMV uses 32 lanes, small-batch QMV uses 16.
    # Keep the native five-vector tile for B=5; other batches use up to four.
    vectors = min(batch * length, 5 if batch == 5 else 4)
    groups, lanes = 2, 32 if batch == 1 else 16
    row_tile = 1
    kernel = _nvfp4_kernel()
    if batch > 1 and outputs >= 2048:
        # Balance the same number of tiles to avoid repeating padded dots as
        # the batch shrinks: 14 positions fit in two tiles of seven vectors.
        vector_tiles = (batch * length + 7) // 8
        vectors = (batch * length + vector_tiles - 1) // vector_tiles
        groups, row_tile = 4, 2
        kernel = _nvfp4_batch_kernel()
    rows = groups * (32 // lanes) * row_tile
    result = kernel(
        inputs=[x, layer.weight, layer.scales],
        template=[
            ("T", x.dtype),
            ("O", x.dtype),
            ("K", dims),
            ("N", outputs),
            ("M", batch * length),
            ("V", vectors),
            ("SG", groups),
            ("L", lanes),
            ("R", row_tile),
            ("SINGLE", batch == 1),
            ("QUANTIZED", True),
        ],
        grid=(
            32 * ((batch * length + vectors - 1) // vectors),
            groups * ((outputs + rows - 1) // rows),
            1,
        ),
        threadgroup=(32, groups, 1),
        output_shapes=[(batch, length, outputs)],
        output_dtypes=[x.dtype],
    )[0]
    return result + layer.bias if "bias" in layer else result


def native_affine_batch_linear(layer, x):
    """Return a native small-batch QMV block, or None for other dispatches."""
    if (
        type(layer) is not nn.QuantizedLinear
        or layer.training
        or not mx.metal.is_available()
        or mx.default_device() != mx.gpu
        or x.ndim != 3
        or not 2 <= x.shape[0] <= 8
        or not 2 <= x.shape[1] <= 8
        or x.dtype not in (mx.bfloat16, mx.float16)
        or layer.mode != "affine"
        or layer.bits not in (2, 4, 8)
        or layer.biases is None
        or layer.scales.dtype != x.dtype
        or layer.biases.dtype != x.dtype
        or x.shape[-1] <= 128
    ):
        return None
    architecture = mx.device_info().get("architecture", "").split("_g")[-1][:2]
    if not architecture.isdigit() or int(architecture) < 15:
        return None
    b, t, k = x.shape
    n = layer.weight.shape[0]
    if (
        hasattr(mx.metal, "is_nax_available")
        and b >= 4
        and min(k, n) >= 512
        and (k >= 1024 or k * n >= 1 << 20)
    ):
        # Recent MLX can select MMA/NAX here; scalar QMV no longer matches.
        return None
    vectors = 6 if b * t <= 12 else 4
    groups = 2 if b * t <= 6 or n < 10240 else 8
    columns = min(4, (b * t + vectors - 1) // vectors)
    result = _affine_kernel()(
        inputs=[x, layer.weight, layer.scales, layer.biases],
        template=[
            ("T", x.dtype),
            ("K", k),
            ("N", n),
            ("M", b * t),
            ("BITS", layer.bits),
            ("GS", layer.group_size),
            ("V", vectors),
            ("SG", groups),
        ],
        grid=(32 * columns, groups * ((n + 4 * groups - 1) // (4 * groups)), 1),
        threadgroup=(32, groups, 1),
        output_shapes=[(b, t, n)],
        output_dtypes=[x.dtype],
    )[0]
    return result + layer.bias if "bias" in layer else result
