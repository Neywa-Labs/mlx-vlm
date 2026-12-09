"""Indexed sparse attention kernel for Qwen Sparse Attention (QSA)."""

from enum import Enum
from functools import lru_cache
from typing import Callable, Optional

import mlx.core as mx

from ..base import scaled_dot_product_attention


class QSAExecutionPlan(str, Enum):
    """Concrete attention implementation selected for one QSA invocation."""

    INDEXED_SPARSE_PREFILL = "indexed_sparse_prefill"
    GATHERED_QUANTIZED_DECODE = "gathered_quantized_decode"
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
    // complete blocks. It contains at most BLOCK_SIZE - 1 tokens.
    int tail_start = (query_end / BLOCK_SIZE) * BLOCK_SIZE;
    int tail_pos = tail_start + int(simd_gid);
    bool valid_tail = tail_pos < query_end && tail_pos < key_length;
    if (valid_tail) {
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


def quantized_qsa_gather_min_length(head_dim: int, bits: int, token_budget: int) -> int:
    # Narrow heads read less dense KV per token. At D=128 the gather only
    # breaks even around 32K on an M5 Max with the default 2048-token budget.
    if head_dim <= 128:
        return 16 * token_budget
    return (6 if bits == 8 else 4) * token_budget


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
        if kv_bits not in (2, 3, 4, 6, 8):
            return QSAExecutionPlan.DENSE_UNSUPPORTED
        batch, q_heads, query_length, d_size = queries.shape
        k_batch, kv_heads, key_length, packed_d = map(int, keys[0].shape)
        n_groups = int(keys[1].shape[3])
        topk_blocks = int(block_indices.shape[-1])
        min_length = quantized_qsa_gather_min_length(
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
            and n_groups > 0
            and int(values[1].shape[3]) == n_groups
            and d_size % n_groups == 0
            and block_size > 0
            and topk_blocks > 0
            and block_indices.shape[:2] == (1, 1)
            and query_ends.shape == (1, 1)
            and key_length >= min_length
        ):
            return QSAExecutionPlan.GATHERED_QUANTIZED_DECODE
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


@lru_cache(maxsize=32)
def _qsa_gather_indices_fn(block_size: int, topk_blocks: int):
    @mx.compile
    def _build_indices(
        block_indices: mx.array, query_ends: mx.array, key_length: mx.array
    ):
        q_end = mx.minimum(query_ends[0, 0].astype(mx.int32), key_length)
        complete_blocks = q_end // block_size
        raw_blocks = block_indices[0, 0].astype(mx.int32)
        valid_b = (raw_blocks >= 0) & (raw_blocks < complete_blocks)
        safe_b = mx.where(valid_b, raw_blocks, complete_blocks)
        sorted_b = mx.sort(safe_b, axis=-1)
        b_valid = sorted_b < complete_blocks
        if topk_blocks > 1:
            is_dup = mx.concatenate(
                [mx.zeros((1,), dtype=mx.bool_), sorted_b[1:] == sorted_b[:-1]],
                axis=0,
            )
            b_valid = b_valid & ~is_dup

        block_pos = (
            sorted_b[:, None] * block_size
            + mx.arange(block_size, dtype=mx.int32)[None, :]
        ).reshape(-1)
        block_valid = mx.broadcast_to(
            b_valid[:, None], (topk_blocks, block_size)
        ).reshape(-1)

        if block_size > 1:
            tail_pos = complete_blocks * block_size + mx.arange(
                block_size - 1, dtype=mx.int32
            )
            tail_valid = tail_pos < q_end
            gather_pos = mx.concatenate([block_pos, tail_pos], axis=0)
            gather_valid = mx.concatenate([block_valid, tail_valid], axis=0)
        else:
            gather_pos = block_pos
            gather_valid = block_valid

        safe_pos = mx.where(gather_valid, gather_pos, 0)
        tiny_mask = gather_valid[None, None, None, :]
        return safe_pos, tiny_mask

    return _build_indices


def qsa_gathered_quantized_decode(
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
    """Gather only QSA-selected quantized K/V blocks plus incomplete tail for singleton decode.

    Assumes at least one valid selected block or incomplete tail token.
    """

    plan = _plan or select_qsa_execution_plan(
        queries,
        keys,
        values,
        block_indices,
        query_ends,
        block_size=block_size,
        causal=True,
        kv_bits=getattr(cache, "bits", None),
    )
    if plan is not QSAExecutionPlan.GATHERED_QUANTIZED_DECODE:
        raise ValueError(
            "Gathered quantized QSA decode was called for an incompatible execution "
            f"plan: {plan.value}."
        )

    key_length = int(keys[0].shape[2])
    topk_blocks = int(block_indices.shape[-1])
    safe_pos, tiny_mask = _qsa_gather_indices_fn(block_size, topk_blocks)(
        block_indices, query_ends, mx.array(key_length, dtype=mx.int32)
    )
    gathered_k = tuple(mx.take(arr, safe_pos, axis=2) for arr in keys)
    gathered_v = tuple(mx.take(arr, safe_pos, axis=2) for arr in values)
    return scaled_dot_product_attention(
        queries,
        gathered_k,
        gathered_v,
        cache=cache,
        scale=scale,
        mask=tiny_mask,
    )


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
    """Dispatch one QSA invocation to indexed, gathered-quantized, or masked dense attention."""

    kv_bits = (
        getattr(cache, "bits", None)
        if (
            cache is not None
            and hasattr(cache, "bits")
            and hasattr(cache, "group_size")
            and not hasattr(cache, "decode_attention")
            and getattr(cache, "left_padding", None) is None
        )
        else None
    )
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
    if plan is QSAExecutionPlan.GATHERED_QUANTIZED_DECODE and mask is None:
        return qsa_gathered_quantized_decode(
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
