"""Pure-MLX refusal / uncertainty gate scores and runtime-8-v1 routing features."""

from __future__ import annotations

import math
import random
from typing import Iterable, Optional, Sequence, Tuple

import mlx.core as mx

GATE_FEATURE_NAMES: Tuple[str, ...] = (
    "op_prob",
    "op_entropy",
    "patch_prob",
    "patch_entropy",
    "is_loop",
    "loop_count_norm",
    "step_ratio",
    "screen_unchanged",
)
GATE_FEATURE_NAMES_V2 = GATE_FEATURE_NAMES + (
    "has_visible_plan",
    "plan_age_norm",
    "slow_budget_used_ratio",
)
GATE_FEATURE_NAMES_V3 = GATE_FEATURE_NAMES_V2 + (
    "proposes_terminal",
    "recent_slow_failure_rate",
    "steps_since_last_progress",
)
GATE_SCHEMAS = {
    "runtime-8-v1": GATE_FEATURE_NAMES,
    "runtime-11-v2": GATE_FEATURE_NAMES_V2,
    "runtime-14-v3": GATE_FEATURE_NAMES_V3,
}


def _xlogy_sum_neg(p: mx.array) -> mx.array:
    """Compute -sum(p * log(p)) safely without 0 * -inf NaNs."""
    safe_p = mx.where(p > 0, p, mx.ones_like(p))
    return -mx.sum(mx.where(p > 0, p * mx.log(safe_p), mx.zeros_like(p)), axis=-1)


def gate_scores(
    op_logits: mx.array,
    patch_logits_list: Sequence[mx.array] = (),
) -> Tuple[float, float]:
    """Match SkyCUA serving/policy.py gate_scores exactly.

    Returns (op_entropy_nats, uncertainty_score_in_0_1).
    """
    logits = op_logits.astype(mx.float32)
    p = mx.softmax(logits, axis=-1)
    entropy = _xlogy_sum_neg(p)
    sorted_p = mx.sort(p)
    best = sorted_p[-1]
    runner_up = sorted_p[-2] if sorted_p.shape[0] >= 2 else mx.array(0.0, dtype=mx.float32)
    finite_count = mx.maximum(mx.sum(mx.isfinite(logits).astype(mx.float32)), mx.array(2.0))
    score = mx.maximum(1.0 - (best - runner_up), entropy / mx.log(finite_count))
    for patch in patch_logits_list:
        ql = patch.astype(mx.float32)
        q = mx.softmax(ql, axis=-1)
        patch_ent = _xlogy_sum_neg(q)
        denom = math.log(max(2, int(ql.shape[-1])))
        score = mx.maximum(score, patch_ent / denom)
    score = mx.clip(score, 0.0, 1.0)
    mx.eval(entropy, score)
    return float(entropy.item()), float(score.item())


def normalized_spatial_entropy(patches: mx.array) -> float:
    """Maximum endpoint patch entropy as a fraction of log(grid_size)."""
    p = patches.astype(mx.float32)
    ent = _xlogy_sum_neg(p)
    denom = math.log(max(2, int(p.shape[-1])))
    val = mx.clip(mx.max(ent) / denom, 0.0, 1.0)
    mx.eval(val)
    return float(val.item())


def extract_gate_features(
    op_prob: float = 0.0,
    op_entropy: float = 0.0,
    patch_prob: float = 1.0,
    patch_entropy: float = 0.0,
    is_loop: float | bool = 0.0,
    loop_count_norm: float = 0.0,
    step_ratio: float = 0.0,
    screen_unchanged: float | bool = 0.0,
    *,
    loop_count: float | None = None,
    step_idx: float | None = None,
    max_steps: float = 25.0,
    loop_count_scale: float = 5.0,
) -> mx.array:
    """Return normalized 8-d float32 MLX vector matching SkyCUA runtime-8-v1."""

    def _finite(x: float, default: float = 0.0) -> float:
        x = float(x)
        return x if math.isfinite(x) else default

    def _prob(x: float) -> float:
        return max(0.0, min(1.0, _finite(x)))

    if loop_count is not None:
        loop_count_norm = _finite(loop_count) / max(float(loop_count_scale), 1e-6)
    if step_idx is not None:
        step_ratio = _finite(step_idx) / max(_finite(max_steps), 1e-6)

    values = [
        _prob(op_prob),
        max(0.0, _finite(op_entropy)),
        _prob(patch_prob),
        max(0.0, _finite(patch_entropy)),
        1.0 if bool(is_loop) else 0.0,
        max(0.0, min(1.0, _finite(loop_count_norm))),
        max(0.0, min(1.0, _finite(step_ratio))),
        1.0 if bool(screen_unchanged) else 0.0,
    ]
    return mx.array(values, dtype=mx.float32)


def repeated_action(history: Sequence, current) -> bool:
    """AA or ABAB detection, including the proposed current action."""
    return bool(
        history
        and (
            current == history[-1]
            or (
                len(history) >= 3
                and current == history[-2]
                and history[-1] == history[-3]
            )
        )
    )


def calibrated_threshold(scores: Iterable[float], target_rate: float) -> float:
    if not 0.0 < target_rate < 1.0:
        raise ValueError("Expected target_rate strictly between 0 and 1")
    values = sorted((float(s) for s in scores), reverse=True)
    if not values or not all(0.0 <= p <= 1.0 for p in values):
        raise ValueError("Expected nonempty finite probabilities in [0, 1]")
    k = max(1, round(target_rate * len(values)))
    count = min(
        (
            i
            for i in range(1, len(values) + 1)
            if i == len(values) or values[i] != values[i - 1]
        ),
        key=lambda i: abs(i - k),
    )
    if count == len(values):
        return values[-1]
    return (values[count - 1] + values[count]) / 2.0


def gate_trigger(
    probability: float,
    threshold: float,
    mode: str = "deterministic_gate",
    seed: int = 42,
    task: str = "",
    step: int = 0,
) -> bool:
    if mode == "sampled_gate":
        return random.Random(f"{seed}:{task}:{step}").random() < probability
    if mode not in ("deterministic_gate", "calibrated_deterministic_gate"):
        raise ValueError(f"Unknown gate evaluation mode: {mode}")
    return probability >= threshold


def should_escalate(
    *,
    entropy: Optional[float],
    uncertainty: Optional[float],
    threshold: float = 0.8,
    stall_detected: bool = False,
    verify_before_finish: bool = False,
    is_finished: bool = False,
    sticky_remaining: int = 0,
    escalations_remaining: float = math.inf,
    failure_kind: Optional[str] = None,
) -> Tuple[bool, str]:
    """Dual-speed routing decision matching SkyCUA LocalPolicy._probe."""
    if failure_kind:
        if escalations_remaining > 0:
            return True, failure_kind
        return False, failure_kind
    if verify_before_finish and is_finished:
        if escalations_remaining > 0:
            return True, "verify_finish"
        return False, "budget_exhausted"
    if escalations_remaining <= 0:
        return False, "budget_exhausted"
    if sticky_remaining > 0:
        return True, "sticky"
    if stall_detected:
        return True, "stall"
    score = uncertainty if uncertainty is not None else entropy
    if score is not None and (not math.isfinite(score) or score > threshold):
        return True, "uncertainty"
    return False, "fast_default"
