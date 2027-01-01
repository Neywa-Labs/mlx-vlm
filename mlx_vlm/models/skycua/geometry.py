"""Normalized [0, 999] / [0, 1] coordinate encoding and decoding."""

from __future__ import annotations

import math
from typing import Tuple

import mlx.core as mx


def encode_point(x: float, y: float, grid_hw: Tuple[int, int]) -> Tuple[int, int]:
    """Encode normalized [0, 1] (x, y) into (patch_idx, subpatch_offset_0_63)."""
    rows, cols = grid_hw
    if min(rows, cols) <= 0 or not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        raise ValueError(f"Invalid normalized point or grid: {(x, y)}, {grid_hw}")
    col, dx = divmod(min(8 * cols - 1, math.floor(8 * cols * x)), 8)
    row, dy = divmod(min(8 * rows - 1, math.floor(8 * rows * y)), 8)
    return row * cols + col, dy * 8 + dx


def decode_point(j: int, u: int, grid_hw: Tuple[int, int]) -> Tuple[float, float]:
    """Decode (patch_idx, offset_0_63) to normalized [0, 1] cell center (x, y)."""
    rows, cols = grid_hw
    if min(rows, cols) <= 0 or not (0 <= j < rows * cols and 0 <= u < 64):
        raise ValueError(f"Invalid patch={j}, offset={u}, grid={grid_hw}")
    return (j % cols + (u % 8 + 0.5) / 8.0) / cols, (j // cols + (u // 8 + 0.5) / 8.0) / rows


def decode_point_0_999(j: int, u: int, grid_hw: Tuple[int, int]) -> Tuple[float, float]:
    x, y = decode_point(j, u, grid_hw)
    return x * 999.0, y * 999.0


def decode_mx(j: mx.array, u: mx.array, grid_hw: Tuple[int, int]) -> mx.array:
    """MLX tensor version returning normalized (x, y) in [0, 1]."""
    rows, cols = grid_hw
    jf = j.astype(mx.float32)
    uf = u.astype(mx.float32)
    x = ((j % cols).astype(mx.float32) + ((u % 8).astype(mx.float32) + 0.5) / 8.0) / float(cols)
    y = ((j // cols).astype(mx.float32) + ((u // 8).astype(mx.float32) + 0.5) / 8.0) / float(rows)
    _ = jf, uf
    return mx.stack([x, y], axis=-1)


def decode_expectation_mx(
    j: mx.array, probabilities: mx.array, grid_hw: Tuple[int, int]
) -> mx.array:
    """Mean of 8x8 offset cell centers within patch j, in normalized (x, y) order."""
    rows, cols = grid_hw
    axis = (mx.arange(8, dtype=mx.float32) + 0.5) / 8.0
    joint = probabilities.astype(mx.float32).reshape(8, 8)
    dx = mx.sum(mx.sum(joint, axis=0) * axis)
    dy = mx.sum(mx.sum(joint, axis=1) * axis)
    x = ((j % cols).astype(mx.float32) + dx) / float(cols)
    y = ((j // cols).astype(mx.float32) + dy) / float(rows)
    return mx.stack([x, y], axis=-1)
