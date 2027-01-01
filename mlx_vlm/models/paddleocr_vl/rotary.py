from functools import lru_cache

import mlx.core as mx


@lru_cache(maxsize=1)
def _rotary_kernel():
    return mx.fast.metal_kernel(
        name="paddleocr_vision_rotary",
        input_names=["x", "c", "s"],
        output_names=["q", "k", "v"],
        source="""
            const uint i = thread_position_in_grid.x;
            const uint d = i % HALF;
            const uint h = (i / HALF) % HEADS;
            const uint token = i / (HEADS * HALF);
            const uint seq = x_shape[1];
            const uint t = token % seq;
            const uint b = token / seq;
            const uint width = HEADS * 2 * HALF;
            const uint src = token * 3 * width + h * 2 * HALF + d;
            const uint dst = ((b * HEADS + h) * seq + t) * PAD + d;

            const float cs = c[t * HALF + d], sn = s[t * HALF + d];
            const float qa = x[src], qb = x[src + HALF];
            const float ka = x[src + width], kb = x[src + width + HALF];
            // Keep the rounded FP32 products of the MLX rotation before adding.
            volatile float qc = qa * cs, qs = qb * sn, qbc = qb * cs, qas = qa * sn;
            volatile float kc = ka * cs, ks = kb * sn, kbc = kb * cs, kas = ka * sn;
            q[dst] = T(qc - qs);
            q[dst + HALF] = T(qbc + qas);
            k[dst] = T(kc - ks);
            k[dst + HALF] = T(kbc + kas);
            v[dst] = x[src + 2 * width];
            v[dst + HALF] = x[src + 2 * width + HALF];
            if (d < PAD - 2 * HALF) {
                q[dst + 2 * HALF] = T(0);
                k[dst + 2 * HALF] = T(0);
                v[dst + 2 * HALF] = T(0);
            }
        """,
    )


def _fused_rotary_qkv(x, freqs):
    """Rotate packed BF16 Q/K directly into the padded 96-wide SDPA layout."""
    heads, half, output_dim = 16, 36, 96
    batch, seq, width = x.shape
    if (
        x.dtype != mx.bfloat16
        or freqs.dtype != mx.float32
        or width != 3 * heads * 2 * half
        or freqs.shape != (seq, half)
        or not 0 < x.size <= 2**32
    ):
        raise ValueError("Invalid packed QKV or rotary shape")
    q, k, v = _rotary_kernel()(
        inputs=[x, mx.cos(freqs), mx.sin(freqs)],
        template=[
            ("T", x.dtype),
            ("HEADS", heads),
            ("HALF", half),
            ("PAD", output_dim),
        ],
        grid=(batch * seq * heads * half, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(batch, heads, seq, output_dim)] * 3,
        output_dtypes=[x.dtype] * 3,
    )
    return q, k, v
