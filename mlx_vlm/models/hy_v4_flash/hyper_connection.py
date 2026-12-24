import mlx.core as mx

from ..hy_v4.hyper_connection import (
    IdentityHyperConnection as _BaseIdentityHyperConnection,
)
from ..hy_v4.hyper_connection import (
    IdentityHyperConnectionPre as _BaseIdentityHyperConnectionPre,
)
from ..hy_v4.hyper_connection import (
    IdentityHyperHead as _BaseIdentityHyperHead,
)
from ..hy_v4.hyper_connection import hc_expand


class IdentityHyperConnectionPre(_BaseIdentityHyperConnectionPre):
    """HY4.1-Flash hyper-connection with forced fp32 execution and +hc_eps on post."""

    def __call__(self, x: mx.array):
        residual = x.astype(mx.float32)
        normalized = mx.fast.rms_norm(residual.flatten(-2), None, self.norm_eps)
        mixes = normalized @ self.hc_fn.astype(mx.float32).T
        pre, post = mx.split(mixes, 2, axis=-1)
        pre_base, post_base = mx.split(self.hc_base.astype(mx.float32), 2, axis=-1)
        scale = self.hc_scale.astype(mx.float32)
        pre = mx.sigmoid(pre * scale[0] + pre_base) + self.hc_eps
        post = self.hc_magnitude * mx.sigmoid(post * scale[1] + post_base) + self.hc_eps
        collapsed = (pre[..., None] * residual).sum(axis=2).astype(x.dtype)
        return collapsed, post


class IdentityHyperConnection(_BaseIdentityHyperConnection):
    def __init__(self, config):
        super().__init__(config)
        self.hc_pre = IdentityHyperConnectionPre(config)


class IdentityHyperHead(_BaseIdentityHyperHead):
    def __call__(self, x: mx.array) -> mx.array:
        residual = x.astype(mx.float32)
        normalized = mx.fast.rms_norm(residual.flatten(-2), None, self.norm_eps)
        mixes = normalized @ self.hc_head_fn.astype(mx.float32).T
        pre = (
            mx.sigmoid(
                mixes * self.hc_head_scale.astype(mx.float32)
                + self.hc_head_base.astype(mx.float32)
            )
            + self.hc_eps
        )
        return (pre[..., None] * residual).sum(axis=2).astype(x.dtype)


__all__ = [
    "IdentityHyperConnection",
    "IdentityHyperConnectionPre",
    "IdentityHyperHead",
    "hc_expand",
]
