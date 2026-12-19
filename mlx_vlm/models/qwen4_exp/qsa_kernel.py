"""Indexed sparse attention kernel for Qwen Sparse Attention (QSA)."""

from enum import Enum
from functools import lru_cache
from typing import Callable, Optional

import mlx.core as mx

from ..base import scaled_dot_product_attention


class QSAExecutionPlan(str, Enum):
    """Concrete attention implementation selected for one QSA invocation."""

    INDEXED_SPARSE_PREFILL = "indexed_sparse_prefill"
    INDEXED_QUANTIZED_DECODE = "indexed_quantized_decode"
    DENSE_DECODE = "dense_decode"
    DENSE_MASKED = "dense_masked"
    DENSE_SHORT_CONTEXT = "dense_short_context"
    DENSE_UNSUPPORTED = "dense_unsupported"


_QSA_SPARSE_ATTENTION_SOURCE = r"""
    uint row_idx = threadgroup_position_in_grid.y;
    uint simd_gid = simdgroup_index_in_threadgroup;
    uint simd_lid = thread_index_in_simdgroup;

    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int qk_per_thread = D_SIZE / BD;
    constexpr int v_per_thread = D_SIZE / BD;

    typedef float U;
    thread U q[qk_per_thread];
    thread U o[v_per_thread];
    threadgroup U outputs[BN * BD];
    threadgroup U max_scores[BN];
    threadgroup U sum_exp_scores[BN];

    int key_length = int(k_size[0]);
    int query_idx = int(row_idx % Q_LEN);
    int batch_head_idx = int(row_idx / Q_LEN);
    int batch_idx = batch_head_idx / NUM_Q_HEADS;
    int q_head_idx = batch_head_idx - batch_idx * NUM_Q_HEADS;
    int kv_head_idx = q_head_idx / GQA_FACTOR;
    int query_end = int(query_ends[batch_idx * Q_LEN + query_idx]);

    const device T* qptr =
        queries + ((batch_head_idx * Q_LEN + query_idx) * D_SIZE) +
        int(simd_lid) * qk_per_thread;
    device T* optr =
        out + ((batch_head_idx * Q_LEN + query_idx) * D_SIZE) +
        int(simd_gid) * v_per_thread;

    U s = U(scale[0]);
    for (int i = 0; i < qk_per_thread; ++i) {
        q[i] = s * static_cast<U>(qptr[i]);
    }
    for (int i = 0; i < v_per_thread; ++i) {
        o[i] = 0;
    }

    int blocks_offset = (batch_idx * Q_LEN + query_idx) * TOPK_BLOCKS;
    U max_score = -3.4028234663852886e38f;
    U sum_exp_score = 0;

    // The selected blocks are sorted by token position before launch. Each
    // SIMD group owns an interleaved subset and the final reduction combines
    // their independent online-softmax states.
    for (int selected_idx = int(simd_gid); selected_idx < SELECTED_LENGTH;
         selected_idx += BN) {
        int block_slot = selected_idx / BLOCK_SIZE;
        int block_offset = selected_idx - block_slot * BLOCK_SIZE;
        int block_idx = int(block_indices[blocks_offset + block_slot]);
        int key_pos = block_idx * BLOCK_SIZE + block_offset;
        bool valid = block_idx >= 0 && key_pos < key_length && key_pos < query_end;

        U score = -3.4028234663852886e38f;
        if (valid) {
            const device T* kptr =
                keys + (((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_length +
                         key_pos) * D_SIZE) +
                int(simd_lid) * qk_per_thread;
            score = 0;
            for (int j = 0; j < qk_per_thread; ++j) {
                score += q[j] * static_cast<U>(kptr[j]);
            }
            score = simd_sum(score);
        }

        U new_max = max(max_score, score);
        U factor = fast::exp(max_score - new_max);
        U exp_score = valid ? fast::exp(score - new_max) : U(0);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;

        if (valid) {
            const device T* vptr =
                values + (((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_length +
                           key_pos) * D_SIZE) +
                int(simd_lid) * v_per_thread;
            for (int j = 0; j < v_per_thread; ++j) {
                o[j] = o[j] * factor + exp_score * static_cast<U>(vptr[j]);
            }
        } else {
            for (int j = 0; j < v_per_thread; ++j) {
                o[j] *= factor;
            }
        }
    }

    // QSA also attends the incomplete block immediately after the selected
    // complete blocks. It contains at most BLOCK_SIZE - 1 tokens, which can
    // exceed the number of SIMD groups, so each group strides over the tail.
    int tail_start = (query_end / BLOCK_SIZE) * BLOCK_SIZE;
    int tail_end = min(query_end, key_length);
    for (int tail_pos = tail_start + int(simd_gid); tail_pos < tail_end;
         tail_pos += BN) {
        const device T* kptr =
            keys + (((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_length +
                     tail_pos) * D_SIZE) +
            int(simd_lid) * qk_per_thread;
        U score = 0;
        for (int j = 0; j < qk_per_thread; ++j) {
            score += q[j] * static_cast<U>(kptr[j]);
        }
        score = simd_sum(score);

        U new_max = max(max_score, score);
        U factor = fast::exp(max_score - new_max);
        U exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;

        const device T* vptr =
            values + (((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_length +
                       tail_pos) * D_SIZE) +
            int(simd_lid) * v_per_thread;
        for (int j = 0; j < v_per_thread; ++j) {
            o[j] = o[j] * factor + exp_score * static_cast<U>(vptr[j]);
        }
    }

    if (simd_lid == 0) {
        max_scores[simd_gid] = max_score;
        sum_exp_scores[simd_gid] = sum_exp_score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    max_score = max_scores[simd_lid];
    U new_max = simd_max(max_score);
    U factor = fast::exp(max_score - new_max);
    U total_sum = simd_sum(sum_exp_scores[simd_lid] * factor);

    for (int i = 0; i < v_per_thread; ++i) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid] * factor);
        o[i] = total_sum == 0 ? U(0) : (o[i] / total_sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lid == 0) {
        for (int i = 0; i < v_per_thread; ++i) {
            optr[i] = static_cast<T>(o[i]);
        }
    }
"""


@lru_cache(maxsize=None)
def _qsa_sparse_attention_kernel(
    dtype,
    d_size: int,
    selected_length: int,
    block_size: int,
    topk_blocks: int,
    q_heads: int,
    kv_heads: int,
):
    dtype_name = {mx.bfloat16: "bf16", mx.float16: "fp16"}.get(dtype, "unk")
    return mx.fast.metal_kernel(
        name=(
            "qwen4_exp_qsa_sparse_attention_"
            f"{dtype_name}_d{d_size}_s{selected_length}_b{block_size}_"
            f"k{topk_blocks}_qh{q_heads}_kh{kv_heads}"
        ),
        input_names=[
            "queries",
            "keys",
            "values",
            "block_indices",
            "query_ends",
            "scale",
            "k_size",
        ],
        output_names=["out"],
        header="#include <metal_simdgroup>\nusing namespace metal;\n",
        source=_QSA_SPARSE_ATTENTION_SOURCE,
    )


@lru_cache(maxsize=128)
def _qsa_sparse_attention_scalars(scale: float, key_length: int):
    return (
        mx.array([scale], dtype=mx.float32),
        mx.array([key_length], dtype=mx.int32),
    )


def _is_quantized_kv_tuple(value) -> bool:
    if type(value) not in (tuple, list) or len(value) != 3:
        return False
    packed, scales, biases = value
    if (
        not isinstance(packed, mx.array)
        or packed.ndim != 4
        or packed.dtype != mx.uint32
    ):
        return False
    return (
        isinstance(scales, mx.array)
        and isinstance(biases, mx.array)
        and scales.ndim == 4
        and biases.shape == scales.shape
        and biases.dtype == scales.dtype
        and scales.shape[:3] == packed.shape[:3]
    )


def quantized_qsa_sparse_min_length(head_dim: int, bits: int, token_budget: int) -> int:
    # Narrow heads read less dense KV per token; keep a conservative crossover
    # so short contexts never regress on high-bandwidth Apple Silicon GPUs.
    if head_dim <= 128:
        return 4 * token_budget
    return 2 * token_budget


def select_qsa_execution_plan(
    queries: mx.array,
    keys: mx.array | tuple | list,
    values: mx.array | tuple | list,
    block_indices: mx.array,
    query_ends: mx.array,
    *,
    block_size: int,
    causal: bool,
    allow_sparse_decode: bool = False,
    kv_bits: Optional[int] = None,
    kv_group_size: Optional[int] = None,
) -> QSAExecutionPlan:
    """Select one explicit QSA implementation without evaluating MLX arrays."""

    if not causal:
        return QSAExecutionPlan.DENSE_MASKED
    if (
        not isinstance(queries, mx.array)
        or not isinstance(block_indices, mx.array)
        or not isinstance(query_ends, mx.array)
        or queries.ndim != 4
        or block_indices.ndim != 3
        or query_ends.ndim != 2
    ):
        return QSAExecutionPlan.DENSE_UNSUPPORTED

    if _is_quantized_kv_tuple(keys) and _is_quantized_kv_tuple(values):
        if (
            kv_bits not in (2, 4, 8)
            or mx.default_device() != mx.gpu
            or not mx.metal.is_available()
            or queries.dtype not in (mx.bfloat16, mx.float16, mx.float32)
            or keys[1].dtype not in (mx.bfloat16, mx.float16, mx.float32)
            or values[1].dtype != keys[1].dtype
        ):
            return QSAExecutionPlan.DENSE_UNSUPPORTED
        batch, q_heads, query_length, d_size = queries.shape
        k_batch, kv_heads, key_length, packed_d = map(int, keys[0].shape)
        n_groups = int(keys[1].shape[3])
        topk_blocks = int(block_indices.shape[-1])
        if d_size < 32 or d_size % 32 != 0 or n_groups <= 0 or d_size % n_groups != 0:
            return QSAExecutionPlan.DENSE_UNSUPPORTED
        group_size = d_size // n_groups
        per_thread = d_size // 32
        vals_per_word = 32 // kv_bits
        aligned_packing = (
            per_thread <= vals_per_word and vals_per_word % per_thread == 0
        ) or (per_thread > vals_per_word and per_thread % vals_per_word == 0)
        min_length = quantized_qsa_sparse_min_length(
            d_size, kv_bits, topk_blocks * block_size
        )
        if (
            batch == 1
            and k_batch == 1
            and query_length == 1
            and kv_heads > 0
            and q_heads % kv_heads == 0
            and tuple(map(int, values[0].shape)) == (1, kv_heads, key_length, packed_d)
            and d_size * kv_bits == packed_d * 32
            and int(values[1].shape[3]) == n_groups
            and (kv_group_size is None or kv_group_size == group_size)
            and group_size >= per_thread
            and group_size % per_thread == 0
            and aligned_packing
            and block_size > 0
            and topk_blocks > 0
            and block_indices.shape[:2] == (1, 1)
            and query_ends.shape == (1, 1)
            and key_length >= min_length
        ):
            return QSAExecutionPlan.INDEXED_QUANTIZED_DECODE
        return QSAExecutionPlan.DENSE_UNSUPPORTED

    if (
        not isinstance(keys, mx.array)
        or not isinstance(values, mx.array)
        or keys.ndim != 4
        or values.ndim != 4
    ):
        return QSAExecutionPlan.DENSE_UNSUPPORTED

    batch, q_heads, query_length, d_size = queries.shape
    kv_heads = keys.shape[1]
    topk_blocks = block_indices.shape[-1]
    selected_length = topk_blocks * block_size
    if query_length <= 1 and not allow_sparse_decode:
        # The vector SDPA kernel remains faster for singleton decode.
        return QSAExecutionPlan.DENSE_DECODE
    # Short prefixes are represented by sentinel blocks, so causal prefill can
    # retain one reduction geometry regardless of the outer chunk length.
    if kv_heads <= 0 or block_size <= 0 or selected_length <= 0:
        return QSAExecutionPlan.DENSE_SHORT_CONTEXT
    if (
        queries.dtype not in (mx.bfloat16, mx.float16)
        or keys.dtype != queries.dtype
        or values.dtype != queries.dtype
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or batch != block_indices.shape[0]
        or batch != query_ends.shape[0]
        or query_length != block_indices.shape[1]
        or query_length != query_ends.shape[1]
        or values.shape != keys.shape
        or q_heads % kv_heads != 0
        or d_size != values.shape[-1]
        or d_size % 32 != 0
    ):
        return QSAExecutionPlan.DENSE_UNSUPPORTED
    return QSAExecutionPlan.INDEXED_SPARSE_PREFILL


def qsa_sparse_attention(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    block_indices: mx.array,
    query_ends: mx.array,
    *,
    scale: float,
    block_size: int,
    allow_sparse_decode: bool = False,
    _plan: Optional[QSAExecutionPlan] = None,
) -> mx.array:
    """Attend directly to QSA-selected blocks without gathering or a dense mask."""

    plan = _plan or select_qsa_execution_plan(
        queries,
        keys,
        values,
        block_indices,
        query_ends,
        block_size=block_size,
        causal=True,
        allow_sparse_decode=allow_sparse_decode,
    )
    if plan is not QSAExecutionPlan.INDEXED_SPARSE_PREFILL:
        raise ValueError(
            "The indexed QSA kernel was called for an incompatible execution "
            f"plan: {plan.value}."
        )

    batch, q_heads, query_length, d_size = queries.shape
    kv_heads = keys.shape[1]
    key_length = keys.shape[2]
    topk_blocks = block_indices.shape[-1]
    selected_length = topk_blocks * block_size

    queries = mx.contiguous(queries)
    keys = mx.contiguous(keys)
    values = mx.contiguous(values)
    block_indices = mx.contiguous(mx.sort(block_indices.astype(mx.int32), axis=-1))
    query_ends = mx.contiguous(query_ends.astype(mx.int32))
    scale_array, key_length_array = _qsa_sparse_attention_scalars(
        float(scale), int(key_length)
    )
    kernel = _qsa_sparse_attention_kernel(
        queries.dtype,
        int(d_size),
        int(selected_length),
        int(block_size),
        int(topk_blocks),
        int(q_heads),
        int(kv_heads),
    )
    return kernel(
        inputs=[
            queries,
            keys,
            values,
            block_indices,
            query_ends,
            scale_array,
            key_length_array,
        ],
        template=[
            ("T", queries.dtype),
            ("D_SIZE", int(d_size)),
            ("Q_LEN", int(query_length)),
            ("NUM_Q_HEADS", int(q_heads)),
            ("NUM_KV_HEADS", int(kv_heads)),
            ("GQA_FACTOR", int(q_heads // kv_heads)),
            ("BLOCK_SIZE", int(block_size)),
            ("TOPK_BLOCKS", int(topk_blocks)),
            ("SELECTED_LENGTH", int(selected_length)),
        ],
        grid=(1024, batch * q_heads * query_length, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[queries.shape],
        output_dtypes=[queries.dtype],
    )[0]


_QSA_QUANTIZED_SPARSE_HEADER = r"""
#include <metal_simdgroup>
using namespace metal;

template <int BITS, int PER_THREAD, int G_TILE>
inline void qsa_quant_k_dot(
    const device uint* kp_ptr,
    long p_s3,
    int bit_start,
    float ks,
    float kb,
    thread const float (&q)[G_TILE][PER_THREAD],
    thread const float (&q_sum)[G_TILE],
    thread float (&scores)[G_TILE]
) {
    constexpr int VALS_PER_WORD = 32 / BITS;
    constexpr uint MASK = (1u << BITS) - 1u;

    if constexpr (BITS == 4 && PER_THREAD == 8) {
        uint w = kp_ptr[0];
        float4 kf0 = float4(
            w & 0xFu, (w >> 4) & 0xFu, (w >> 8) & 0xFu, (w >> 12) & 0xFu
        );
        float4 kf1 = float4(
            (w >> 16) & 0xFu,
            (w >> 20) & 0xFu,
            (w >> 24) & 0xFu,
            (w >> 28) & 0xFu
        );
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
            float d = q[g][0] * kf0.x + q[g][1] * kf0.y + q[g][2] * kf0.z +
                      q[g][3] * kf0.w + q[g][4] * kf1.x + q[g][5] * kf1.y +
                      q[g][6] * kf1.z + q[g][7] * kf1.w;
            scores[g] = simd_sum(ks * d + kb * q_sum[g]);
        }
    } else if constexpr (BITS == 8 && PER_THREAD == 8) {
        float4 kf0 = float4(as_type<uchar4>(kp_ptr[0]));
        float4 kf1 = float4(as_type<uchar4>(kp_ptr[p_s3]));
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
            float d = q[g][0] * kf0.x + q[g][1] * kf0.y + q[g][2] * kf0.z +
                      q[g][3] * kf0.w + q[g][4] * kf1.x + q[g][5] * kf1.y +
                      q[g][6] * kf1.z + q[g][7] * kf1.w;
            scores[g] = simd_sum(ks * d + kb * q_sum[g]);
        }
    } else if constexpr (BITS == 4 && PER_THREAD == 4) {
        uint w = kp_ptr[0] >> bit_start;
        float4 kf0 = float4(
            w & 0xFu, (w >> 4) & 0xFu, (w >> 8) & 0xFu, (w >> 12) & 0xFu
        );
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
            float d = q[g][0] * kf0.x + q[g][1] * kf0.y + q[g][2] * kf0.z +
                      q[g][3] * kf0.w;
            scores[g] = simd_sum(ks * d + kb * q_sum[g]);
        }
    } else if constexpr (BITS == 8 && PER_THREAD == 4) {
        float4 kf0 = float4(as_type<uchar4>(kp_ptr[0]));
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
            float d = q[g][0] * kf0.x + q[g][1] * kf0.y + q[g][2] * kf0.z +
                      q[g][3] * kf0.w;
            scores[g] = simd_sum(ks * d + kb * q_sum[g]);
        }
    } else if constexpr (PER_THREAD <= VALS_PER_WORD) {
        uint w = kp_ptr[0] >> bit_start;
        float kf[PER_THREAD];
        #pragma unroll
        for (int j = 0; j < PER_THREAD; ++j) {
            kf[j] = float((w >> (j * BITS)) & MASK);
        }
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
            float d = 0.0f;
            #pragma unroll
            for (int j = 0; j < PER_THREAD; ++j) {
                d += q[g][j] * kf[j];
            }
            scores[g] = simd_sum(ks * d + kb * q_sum[g]);
        }
    } else {
        constexpr int WORDS = PER_THREAD / VALS_PER_WORD;
        float kf[PER_THREAD];
        #pragma unroll
        for (int wi = 0; wi < WORDS; ++wi) {
            uint w = kp_ptr[long(wi) * p_s3];
            #pragma unroll
            for (int j = 0; j < VALS_PER_WORD; ++j) {
                kf[wi * VALS_PER_WORD + j] = float((w >> (j * BITS)) & MASK);
            }
        }
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
            float d = 0.0f;
            #pragma unroll
            for (int j = 0; j < PER_THREAD; ++j) {
                d += q[g][j] * kf[j];
            }
            scores[g] = simd_sum(ks * d + kb * q_sum[g]);
        }
    }
}

template <int BITS, int PER_THREAD, int G_TILE>
inline void qsa_quant_v_accum(
    const device uint* vp_ptr,
    long p_s3,
    int bit_start,
    float vs_raw,
    float vb_raw,
    thread const float (&es)[G_TILE],
    thread float (&o)[G_TILE][PER_THREAD],
    thread float (&o_bias)[G_TILE]
) {
    constexpr int VALS_PER_WORD = 32 / BITS;
    constexpr uint MASK = (1u << BITS) - 1u;

    if constexpr (BITS == 4 && PER_THREAD == 8) {
        uint w = vp_ptr[0];
        float4 vf0 = float4(
            w & 0xFu, (w >> 4) & 0xFu, (w >> 8) & 0xFu, (w >> 12) & 0xFu
        );
        float4 vf1 = float4(
            (w >> 16) & 0xFu,
            (w >> 20) & 0xFu,
            (w >> 24) & 0xFu,
            (w >> 28) & 0xFu
        );
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
            float vs = es[g] * vs_raw;
            o_bias[g] += es[g] * vb_raw;
            o[g][0] += vs * vf0.x;
            o[g][1] += vs * vf0.y;
            o[g][2] += vs * vf0.z;
            o[g][3] += vs * vf0.w;
            o[g][4] += vs * vf1.x;
            o[g][5] += vs * vf1.y;
            o[g][6] += vs * vf1.z;
            o[g][7] += vs * vf1.w;
        }
    } else if constexpr (BITS == 8 && PER_THREAD == 8) {
        float4 vf0 = float4(as_type<uchar4>(vp_ptr[0]));
        float4 vf1 = float4(as_type<uchar4>(vp_ptr[p_s3]));
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
            float vs = es[g] * vs_raw;
            o_bias[g] += es[g] * vb_raw;
            o[g][0] += vs * vf0.x;
            o[g][1] += vs * vf0.y;
            o[g][2] += vs * vf0.z;
            o[g][3] += vs * vf0.w;
            o[g][4] += vs * vf1.x;
            o[g][5] += vs * vf1.y;
            o[g][6] += vs * vf1.z;
            o[g][7] += vs * vf1.w;
        }
    } else if constexpr (BITS == 4 && PER_THREAD == 4) {
        uint w = vp_ptr[0] >> bit_start;
        float4 vf0 = float4(
            w & 0xFu, (w >> 4) & 0xFu, (w >> 8) & 0xFu, (w >> 12) & 0xFu
        );
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
            float vs = es[g] * vs_raw;
            o_bias[g] += es[g] * vb_raw;
            o[g][0] += vs * vf0.x;
            o[g][1] += vs * vf0.y;
            o[g][2] += vs * vf0.z;
            o[g][3] += vs * vf0.w;
        }
    } else if constexpr (BITS == 8 && PER_THREAD == 4) {
        float4 vf0 = float4(as_type<uchar4>(vp_ptr[0]));
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
            float vs = es[g] * vs_raw;
            o_bias[g] += es[g] * vb_raw;
            o[g][0] += vs * vf0.x;
            o[g][1] += vs * vf0.y;
            o[g][2] += vs * vf0.z;
            o[g][3] += vs * vf0.w;
        }
    } else if constexpr (PER_THREAD <= VALS_PER_WORD) {
        uint w = vp_ptr[0] >> bit_start;
        float vf[PER_THREAD];
        #pragma unroll
        for (int j = 0; j < PER_THREAD; ++j) {
            vf[j] = float((w >> (j * BITS)) & MASK);
        }
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
            float vs = es[g] * vs_raw;
            o_bias[g] += es[g] * vb_raw;
            #pragma unroll
            for (int j = 0; j < PER_THREAD; ++j) {
                o[g][j] += vs * vf[j];
            }
        }
    } else {
        constexpr int WORDS = PER_THREAD / VALS_PER_WORD;
        float vf[PER_THREAD];
        #pragma unroll
        for (int wi = 0; wi < WORDS; ++wi) {
            uint w = vp_ptr[long(wi) * p_s3];
            #pragma unroll
            for (int j = 0; j < VALS_PER_WORD; ++j) {
                vf[wi * VALS_PER_WORD + j] = float((w >> (j * BITS)) & MASK);
            }
        }
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
            float vs = es[g] * vs_raw;
            o_bias[g] += es[g] * vb_raw;
            #pragma unroll
            for (int j = 0; j < PER_THREAD; ++j) {
                o[g][j] += vs * vf[j];
            }
        }
    }
}
"""

_QSA_QUANTIZED_SPARSE_SPLIT_SOURCE = r"""
    uint q_group_idx = threadgroup_position_in_grid.y;
    uint split_idx = threadgroup_position_in_grid.z;
    uint lane = thread_index_in_simdgroup;

    constexpr int BD = 32;
    constexpr int PER_THREAD = D_SIZE / BD;
    constexpr int VALS_PER_WORD = 32 / BITS;
    constexpr float LOG2E = 1.4426950408889634f;

    thread float q[G_TILE][PER_THREAD];
    thread float q_sum[G_TILE];
    thread float o[G_TILE][PER_THREAD];
    thread float o_bias[G_TILE];
    thread float max_score[G_TILE];
    thread float sum_exp[G_TILE];

    int key_length = int(k_packed_shape[2]);
    int groups_per_kv = GQA_FACTOR / G_TILE;
    int kv_head_idx = int(q_group_idx) / groups_per_kv;
    int local_group = int(q_group_idx) - kv_head_idx * groups_per_kv;
    int q_head_base = kv_head_idx * GQA_FACTOR + local_group * G_TILE;
    int query_end = min(max(int(query_ends[0]), 0), key_length);
    int complete_blocks = query_end / BLOCK_SIZE;

    int d_start = int(lane) * PER_THREAD;
    int group_idx = d_start / GROUP_SIZE;

    float s = float(scale[0]) * LOG2E;
    #pragma unroll
    for (int g = 0; g < G_TILE; ++g) {
        long q_base = long(q_head_base + g) * long(D_SIZE) + long(d_start);
        float qs = 0.0f;
        #pragma unroll
        for (int i = 0; i < PER_THREAD; ++i) {
            float qi = s * static_cast<float>(queries[q_base + i]);
            q[g][i] = qi;
            qs += qi;
            o[g][i] = 0.0f;
        }
        q_sum[g] = qs;
        o_bias[g] = 0.0f;
        max_score[g] = -3.4028234663852886e38f;
        sum_exp[g] = 0.0f;
    }

    int word_start = d_start / VALS_PER_WORD;
    int bit_start = (d_start % VALS_PER_WORD) * BITS;

    long kp_s2 = k_packed_strides[2];
    long kp_s3 = k_packed_strides[3];
    const device uint* kp_base =
        k_packed + long(kv_head_idx) * k_packed_strides[1] +
        long(word_start) * kp_s3;
    long ks_s2 = k_scales_strides[2];
    const device S* ks_base =
        k_scales + long(kv_head_idx) * k_scales_strides[1] +
        long(group_idx) * k_scales_strides[3];
    long kb_s2 = k_biases_strides[2];
    const device S* kb_base =
        k_biases + long(kv_head_idx) * k_biases_strides[1] +
        long(group_idx) * k_biases_strides[3];

    long vp_s2 = v_packed_strides[2];
    long vp_s3 = v_packed_strides[3];
    const device uint* vp_base =
        v_packed + long(kv_head_idx) * v_packed_strides[1] +
        long(word_start) * vp_s3;
    long vs_s2 = v_scales_strides[2];
    const device S* vs_base =
        v_scales + long(kv_head_idx) * v_scales_strides[1] +
        long(group_idx) * v_scales_strides[3];
    long vb_s2 = v_biases_strides[2];
    const device S* vb_base =
        v_biases + long(kv_head_idx) * v_biases_strides[1] +
        long(group_idx) * v_biases_strides[3];

    int b_begin = (int(split_idx) * TOPK_BLOCKS) / NUM_SPLITS;
    int b_end = ((int(split_idx) + 1) * TOPK_BLOCKS) / NUM_SPLITS;
    int prev_block = (b_begin > 0 && b_begin < b_end)
        ? int(block_indices[b_begin - 1])
        : -1;

    for (int block_slot = b_begin; block_slot < b_end; ++block_slot) {
        int block_idx = int(block_indices[block_slot]);
        bool valid =
            (block_idx >= 0) && (block_idx < complete_blocks) &&
            (block_idx != prev_block);
        prev_block = block_idx;
        if (!valid) {
            continue;
        }

        long base_pos = long(block_idx) * long(BLOCK_SIZE);
        const device uint* kp = kp_base + base_pos * kp_s2;
        const device S* ksp = ks_base + base_pos * ks_s2;
        const device S* kbp = kb_base + base_pos * kb_s2;
        const device uint* vp = vp_base + base_pos * vp_s2;
        const device S* vsp = vs_base + base_pos * vs_s2;
        const device S* vbp = vb_base + base_pos * vb_s2;

        if constexpr (BLOCK_SIZE <= 8) {
            thread float b_scores[BLOCK_SIZE][G_TILE];
            #pragma unroll
            for (int bo = 0; bo < BLOCK_SIZE; ++bo) {
                qsa_quant_k_dot<BITS, PER_THREAD, G_TILE>(
                    kp,
                    kp_s3,
                    bit_start,
                    static_cast<float>(*ksp),
                    static_cast<float>(*kbp),
                    q,
                    q_sum,
                    b_scores[bo]
                );
                kp += kp_s2;
                ksp += ks_s2;
                kbp += kb_s2;
            }

            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                float bmax = max_score[g];
                #pragma unroll
                for (int bo = 0; bo < BLOCK_SIZE; ++bo) {
                    bmax = max(bmax, b_scores[bo][g]);
                }
                float fac = fast::exp2(max_score[g] - bmax);
                max_score[g] = bmax;
                sum_exp[g] *= fac;
                o_bias[g] *= fac;
                #pragma unroll
                for (int j = 0; j < PER_THREAD; ++j) {
                    o[g][j] *= fac;
                }
            }

            #pragma unroll
            for (int bo = 0; bo < BLOCK_SIZE; ++bo) {
                thread float es[G_TILE];
                #pragma unroll
                for (int g = 0; g < G_TILE; ++g) {
                    float e = fast::exp2(b_scores[bo][g] - max_score[g]);
                    es[g] = e;
                    sum_exp[g] += e;
                }
                qsa_quant_v_accum<BITS, PER_THREAD, G_TILE>(
                    vp,
                    vp_s3,
                    bit_start,
                    static_cast<float>(*vsp),
                    static_cast<float>(*vbp),
                    es,
                    o,
                    o_bias
                );
                vp += vp_s2;
                vsp += vs_s2;
                vbp += vb_s2;
            }
        } else {
            for (int bo = 0; bo < BLOCK_SIZE; ++bo) {
                thread float sc[G_TILE];
                qsa_quant_k_dot<BITS, PER_THREAD, G_TILE>(
                    kp,
                    kp_s3,
                    bit_start,
                    static_cast<float>(*ksp),
                    static_cast<float>(*kbp),
                    q,
                    q_sum,
                    sc
                );
                thread float es[G_TILE];
                #pragma unroll
                for (int g = 0; g < G_TILE; ++g) {
                    float nmax = max(max_score[g], sc[g]);
                    float fac = fast::exp2(max_score[g] - nmax);
                    float e = fast::exp2(sc[g] - nmax);
                    max_score[g] = nmax;
                    sum_exp[g] = sum_exp[g] * fac + e;
                    o_bias[g] *= fac;
                    #pragma unroll
                    for (int j = 0; j < PER_THREAD; ++j) {
                        o[g][j] *= fac;
                    }
                    es[g] = e;
                }
                qsa_quant_v_accum<BITS, PER_THREAD, G_TILE>(
                    vp,
                    vp_s3,
                    bit_start,
                    static_cast<float>(*vsp),
                    static_cast<float>(*vbp),
                    es,
                    o,
                    o_bias
                );
                kp += kp_s2;
                ksp += ks_s2;
                kbp += kb_s2;
                vp += vp_s2;
                vsp += vs_s2;
                vbp += vb_s2;
            }
        }
    }

    // Split 0 attends the incomplete tail block (< BLOCK_SIZE tokens).
    if (split_idx == 0) {
        int tail_start = complete_blocks * BLOCK_SIZE;
        for (int tail_pos = tail_start; tail_pos < query_end; ++tail_pos) {
            long pos = long(tail_pos);
            thread float sc[G_TILE];
            qsa_quant_k_dot<BITS, PER_THREAD, G_TILE>(
                kp_base + pos * kp_s2,
                kp_s3,
                bit_start,
                static_cast<float>(*(ks_base + pos * ks_s2)),
                static_cast<float>(*(kb_base + pos * kb_s2)),
                q,
                q_sum,
                sc
            );
            thread float es[G_TILE];
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                float nmax = max(max_score[g], sc[g]);
                float fac = fast::exp2(max_score[g] - nmax);
                float e = fast::exp2(sc[g] - nmax);
                max_score[g] = nmax;
                sum_exp[g] = sum_exp[g] * fac + e;
                o_bias[g] *= fac;
                #pragma unroll
                for (int j = 0; j < PER_THREAD; ++j) {
                    o[g][j] *= fac;
                }
                es[g] = e;
            }
            qsa_quant_v_accum<BITS, PER_THREAD, G_TILE>(
                vp_base + pos * vp_s2,
                vp_s3,
                bit_start,
                static_cast<float>(*(vs_base + pos * vs_s2)),
                static_cast<float>(*(vb_base + pos * vb_s2)),
                es,
                o,
                o_bias
            );
        }
    }

    #pragma unroll
    for (int g = 0; g < G_TILE; ++g) {
        long p_idx = long(q_head_base + g) * long(NUM_SPLITS) + long(split_idx);
        if (lane == 0) {
            part_m[p_idx] = max_score[g];
            part_l[p_idx] = sum_exp[g];
        }
        long po_base = p_idx * long(D_SIZE) + long(d_start);
        float ob = o_bias[g];
        #pragma unroll
        for (int i = 0; i < PER_THREAD; ++i) {
            part_o[po_base + i] = o[g][i] + ob;
        }
    }
"""

_QSA_QUANTIZED_SPARSE_MERGE_SOURCE = r"""
    static_assert(NUM_SPLITS <= 32, "merge requires <= 32 splits");
    uint q_head = threadgroup_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    constexpr int PER_THREAD = D_SIZE / 32;

    long ml_base = long(q_head) * long(NUM_SPLITS);
    float ll = (int(lane) < NUM_SPLITS) ? part_l[ml_base + lane] : 0.0f;
    float lm = (ll > 0.0f) ? part_m[ml_base + lane] : -3.4028234663852886e38f;
    float gmax = simd_max(lm);
    float lfac = (ll > 0.0f) ? fast::exp2(lm - gmax) : 0.0f;
    float total_l = simd_sum(ll * lfac);
    float inv_l = (total_l == 0.0f) ? 0.0f : (1.0f / total_l);

    int d_start = int(lane) * PER_THREAD;
    float acc[PER_THREAD];
    #pragma unroll
    for (int i = 0; i < PER_THREAD; ++i) {
        acc[i] = 0.0f;
    }

    for (int s = 0; s < NUM_SPLITS; ++s) {
        if (part_l[ml_base + s] <= 0.0f) {
            continue;
        }
        float fac = fast::exp2(part_m[ml_base + s] - gmax);
        long po_base = (ml_base + s) * long(D_SIZE) + long(d_start);
        #pragma unroll
        for (int i = 0; i < PER_THREAD; ++i) {
            acc[i] += part_o[po_base + i] * fac;
        }
    }

    long out_base = long(q_head) * long(D_SIZE) + long(d_start);
    #pragma unroll
    for (int i = 0; i < PER_THREAD; ++i) {
        out[out_base + i] = static_cast<T>(acc[i] * inv_l);
    }
"""


@lru_cache(maxsize=1)
def _qsa_quantized_sparse_kernels():
    split_kernel = mx.fast.metal_kernel(
        name="qwen4_exp_qsa_quantized_sparse_split",
        input_names=[
            "queries",
            "k_packed",
            "k_scales",
            "k_biases",
            "v_packed",
            "v_scales",
            "v_biases",
            "block_indices",
            "query_ends",
            "scale",
        ],
        output_names=["part_o", "part_m", "part_l"],
        header=_QSA_QUANTIZED_SPARSE_HEADER,
        source=_QSA_QUANTIZED_SPARSE_SPLIT_SOURCE,
        ensure_row_contiguous=False,
    )
    merge_kernel = mx.fast.metal_kernel(
        name="qwen4_exp_qsa_quantized_sparse_merge",
        input_names=["part_o", "part_m", "part_l"],
        output_names=["out"],
        header="#include <metal_simdgroup>\nusing namespace metal;\n",
        source=_QSA_QUANTIZED_SPARSE_MERGE_SOURCE,
        ensure_row_contiguous=True,
    )
    return split_kernel, merge_kernel


@lru_cache(maxsize=64)
def _qsa_quantized_scale_scalar(scale: float) -> mx.array:
    return mx.array([scale], dtype=mx.float32)


def _affine_quant_cache_params(cache) -> tuple[Optional[int], Optional[int]]:
    if (
        cache is not None
        and hasattr(cache, "bits")
        and hasattr(cache, "group_size")
        and not hasattr(cache, "decode_attention")
        and getattr(cache, "left_padding", None) is None
    ):
        return getattr(cache, "bits", None), getattr(cache, "group_size", None)
    return None, None


def _select_quantized_qsa_launch(
    q_heads: int, kv_heads: int, d_size: int, topk_blocks: int
) -> tuple[int, int]:
    gqa = q_heads // kv_heads
    if d_size <= 128:
        g_tile = 4 if gqa % 4 == 0 else (2 if gqa % 2 == 0 else 1)
    elif d_size <= 256:
        g_tile = 2 if gqa % 2 == 0 else 1
    else:
        g_tile = 1
    n_q_groups = q_heads // g_tile
    target_tgs = 128
    raw_splits = max(1, (target_tgs + n_q_groups - 1) // n_q_groups)
    num_splits = 1
    while num_splits < raw_splits and num_splits < 32:
        num_splits *= 2
    num_splits = min(num_splits, max(1, topk_blocks))
    return g_tile, num_splits


def qsa_quantized_sparse_attention(
    queries: mx.array,
    keys: tuple | list,
    values: tuple | list,
    block_indices: mx.array,
    query_ends: mx.array,
    *,
    cache,
    scale: float,
    block_size: int,
    _plan: Optional[QSAExecutionPlan] = None,
) -> mx.array:
    """Attend directly to QSA-selected quantized K/V blocks on Metal without gathering."""

    kv_bits, kv_group_size = _affine_quant_cache_params(cache)
    plan = _plan or select_qsa_execution_plan(
        queries,
        keys,
        values,
        block_indices,
        query_ends,
        block_size=block_size,
        causal=True,
        kv_bits=kv_bits,
        kv_group_size=kv_group_size,
    )
    if plan is not QSAExecutionPlan.INDEXED_QUANTIZED_DECODE:
        raise ValueError(
            "Indexed quantized QSA decode was called for an incompatible execution "
            f"plan: {plan.value}."
        )

    _, q_heads, _, d_size = map(int, queries.shape)
    kv_heads = int(keys[0].shape[1])
    group_size = d_size // int(keys[1].shape[3])
    topk_blocks = int(block_indices.shape[-1])
    gqa = q_heads // kv_heads
    g_tile, num_splits = _select_quantized_qsa_launch(
        q_heads, kv_heads, d_size, topk_blocks
    )

    queries = mx.contiguous(queries)
    sorted_blocks = mx.contiguous(mx.sort(block_indices.astype(mx.int32), axis=-1))
    query_ends = mx.contiguous(query_ends.astype(mx.int32))
    scale_array = _qsa_quantized_scale_scalar(float(scale))
    split_kernel, merge_kernel = _qsa_quantized_sparse_kernels()

    part_o, part_m, part_l = split_kernel(
        inputs=[
            queries,
            keys[0],
            keys[1],
            keys[2],
            values[0],
            values[1],
            values[2],
            sorted_blocks,
            query_ends,
            scale_array,
        ],
        template=[
            ("T", queries.dtype),
            ("S", keys[1].dtype),
            ("D_SIZE", d_size),
            ("BITS", int(kv_bits)),
            ("GROUP_SIZE", group_size),
            ("GQA_FACTOR", gqa),
            ("G_TILE", g_tile),
            ("NUM_SPLITS", num_splits),
            ("BLOCK_SIZE", int(block_size)),
            ("TOPK_BLOCKS", topk_blocks),
        ],
        grid=(32, q_heads // g_tile, num_splits),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (q_heads, num_splits, d_size),
            (q_heads, num_splits),
            (q_heads, num_splits),
        ],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    return merge_kernel(
        inputs=[part_o, part_m, part_l],
        template=[
            ("T", queries.dtype),
            ("D_SIZE", d_size),
            ("NUM_SPLITS", num_splits),
        ],
        grid=(32, q_heads, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[queries.shape],
        output_dtypes=[queries.dtype],
    )[0]


def dispatch_qsa_attention(
    queries: mx.array,
    keys: mx.array | tuple | list,
    values: mx.array | tuple | list,
    block_indices: mx.array,
    query_ends: mx.array,
    *,
    cache,
    scale: float,
    block_size: int,
    causal: bool,
    mask: Optional[mx.array],
    mask_factory: Callable[[], mx.array],
    allow_sparse_decode: bool = False,
) -> mx.array:
    """Dispatch one QSA invocation to indexed, indexed-quantized, or masked dense attention."""

    kv_bits, kv_group_size = _affine_quant_cache_params(cache)
    plan = select_qsa_execution_plan(
        queries,
        keys,
        values,
        block_indices,
        query_ends,
        block_size=block_size,
        causal=causal,
        allow_sparse_decode=allow_sparse_decode,
        kv_bits=kv_bits,
        kv_group_size=kv_group_size,
    )
    if plan is QSAExecutionPlan.INDEXED_SPARSE_PREFILL:
        return qsa_sparse_attention(
            queries,
            keys,
            values,
            block_indices,
            query_ends,
            scale=scale,
            block_size=block_size,
            _plan=plan,
        )
    if plan is QSAExecutionPlan.INDEXED_QUANTIZED_DECODE and mask is None:
        return qsa_quantized_sparse_attention(
            queries,
            keys,
            values,
            block_indices,
            query_ends,
            cache=cache,
            scale=scale,
            block_size=block_size,
            _plan=plan,
        )
    if mask is None:
        mask = mask_factory()
    return scaled_dot_product_attention(
        queries,
        keys,
        values,
        cache=cache,
        scale=scale,
        mask=mask,
    )
