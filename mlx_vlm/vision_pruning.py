"""Training-free Pre-LLM visual token pruning for MLX-VLM.

Reduces prefill compute and KV-cache memory across all transformer layers by
physically pruning low-salience visual placeholder embeddings *after*
``model.get_input_embeddings()`` and *before* ``model.language_model()``.

Three selection strategies are supported:
- ``l2_span_floor`` (default): ranks visual tokens by their projected L2 norm
  ``||h_i||_2`` (VisionZip salience) while guaranteeing every contiguous visual
  span (each AnyRes tile, image, or video frame) retains at least
  ``min_span_ratio`` of its tokens so sparse regions are never starved.
- ``l2_global``: pure global Top-K by L2 norm across all visual tokens.
- ``uniform``: deterministic uniform stride subsampling within each span.

Non-visual text tokens (system/user prompt, tile headers, chat delimiters) are
always preserved verbatim in exact monotonic sequence order. When 2D/3D M-RoPE
``position_ids`` and ``rope_deltas`` are present (e.g., Qwen2-VL / Qwen2.5-VL),
``position_ids`` are sliced with the kept indices and ``rope_deltas`` are
shifted by ``+(orig_len - pruned_len)`` so decode-time ``cache.offset + delta``
remains continuous.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np

from . import apc as _apc
from .models.base import InputEmbeddingsFeatures

logger = logging.getLogger("mlx_vlm.vision_pruning")

PruningStrategy = Literal["l2_span_floor", "l2_global", "uniform"]
VALID_PRUNING_STRATEGIES = ("l2_span_floor", "l2_global", "uniform")
DEFAULT_PRUNING_STRATEGY: PruningStrategy = "l2_span_floor"
PositionMode = Literal["contiguous", "gapped"]
VALID_POSITION_MODES = ("contiguous", "gapped")
DEFAULT_POSITION_MODE: PositionMode = "gapped"
DEFAULT_MIN_SPAN_RATIO = 0.20
DEFAULT_MIN_VISUAL_TOKENS = 32


@dataclass(frozen=True)
class VisionPruningConfig:
    """Configuration for Pre-LLM visual token pruning."""

    keep_ratio: float = 1.0
    strategy: PruningStrategy = DEFAULT_PRUNING_STRATEGY
    min_span_ratio: float = DEFAULT_MIN_SPAN_RATIO
    min_visual_tokens: int = DEFAULT_MIN_VISUAL_TOKENS
    position_mode: PositionMode = DEFAULT_POSITION_MODE

    def __post_init__(self) -> None:
        if not (0.0 < self.keep_ratio <= 1.0):
            raise ValueError(
                f"vision_keep_ratio must be in (0.0, 1.0], got {self.keep_ratio!r}"
            )
        if self.strategy not in VALID_PRUNING_STRATEGIES:
            raise ValueError(
                f"vision_prune_strategy must be one of {VALID_PRUNING_STRATEGIES}, "
                f"got {self.strategy!r}"
            )
        if self.position_mode not in VALID_POSITION_MODES:
            raise ValueError(
                f"vision_prune_position_mode must be one of {VALID_POSITION_MODES}, "
                f"got {self.position_mode!r}"
            )
        if not (0.0 <= self.min_span_ratio <= 1.0):
            raise ValueError(
                f"vision_prune_min_span_ratio must be in [0.0, 1.0], "
                f"got {self.min_span_ratio!r}"
            )
        if self.min_visual_tokens < 1:
            raise ValueError(
                f"min_visual_tokens must be >= 1, got {self.min_visual_tokens!r}"
            )

    @property
    def enabled(self) -> bool:
        return self.keep_ratio < 1.0


@dataclass
class VisionPruningStats:
    """Telemetry recorded when visual token pruning runs on a prompt."""

    original_seq_len: int
    pruned_seq_len: int
    original_visual_tokens: int
    kept_visual_tokens: int
    dropped_visual_tokens: int
    num_spans: int
    orig_per_span: List[int]
    kept_per_span: List[int]
    strategy: str
    keep_ratio: float
    position_mode: str = DEFAULT_POSITION_MODE

    @property
    def actual_keep_ratio(self) -> float:
        if self.original_visual_tokens <= 0:
            return 1.0
        return self.kept_visual_tokens / self.original_visual_tokens

    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_seq_len": self.original_seq_len,
            "pruned_seq_len": self.pruned_seq_len,
            "original_visual_tokens": self.original_visual_tokens,
            "kept_visual_tokens": self.kept_visual_tokens,
            "dropped_visual_tokens": self.dropped_visual_tokens,
            "num_spans": self.num_spans,
            "orig_per_span": list(self.orig_per_span),
            "kept_per_span": list(self.kept_per_span),
            "strategy": self.strategy,
            "keep_ratio": self.keep_ratio,
            "position_mode": self.position_mode,
            "actual_keep_ratio": round(self.actual_keep_ratio, 4),
        }


def resolve_vision_pruning_config(
    vision_keep_ratio: Optional[float] = None,
    vision_prune_strategy: Optional[str] = None,
    vision_prune_min_span_ratio: Optional[float] = None,
    vision_prune_position_mode: Optional[str] = None,
) -> Optional[VisionPruningConfig]:
    """Build a validated VisionPruningConfig, or None when pruning is inactive."""
    if vision_keep_ratio is None:
        return None
    cfg = VisionPruningConfig(
        keep_ratio=float(vision_keep_ratio),
        strategy=(
            vision_prune_strategy
            if vision_prune_strategy is not None
            else DEFAULT_PRUNING_STRATEGY
        ),
        min_span_ratio=(
            float(vision_prune_min_span_ratio)
            if vision_prune_min_span_ratio is not None
            else DEFAULT_MIN_SPAN_RATIO
        ),
        position_mode=(
            vision_prune_position_mode
            if vision_prune_position_mode is not None
            else DEFAULT_POSITION_MODE
        ),
    )
    return cfg if cfg.enabled else None


def select_visual_indices_to_keep(
    salience: np.ndarray,
    spans: Sequence[Tuple[int, int]],
    config: VisionPruningConfig,
) -> Tuple[List[int], List[int]]:
    """Select global prompt positions to keep across contiguous visual spans.

    Args:
        salience: 1-D float array of length ``seq_len`` containing L2-norm
            scores (only entries inside ``spans`` are inspected).
        spans: Ordered non-overlapping ``(start, end)`` visual token spans.
        config: Validated ``VisionPruningConfig``.

    Returns:
        ``(kept_visual_positions, kept_per_span)`` where
        ``kept_visual_positions`` is strictly ascending.
    """
    total_vis = sum(end - start for start, end in spans)
    if total_vis == 0:
        return [], []

    target_keep = max(1, min(total_vis, int(round(total_vis * config.keep_ratio))))

    if config.strategy == "uniform":
        kept: List[int] = []
        kept_per_span: List[int] = []
        # Allocate target budget proportionally across spans (largest remainder)
        exact = [(end - start) * target_keep / total_vis for start, end in spans]
        alloc = [max(1, int(x)) for x in exact]
        # Reconcile rounding difference so sum(alloc) == target_keep
        diff = target_keep - sum(alloc)
        if diff > 0:
            order = sorted(
                range(len(spans)),
                key=lambda i: exact[i] - int(exact[i]),
                reverse=True,
            )
            for idx in order:
                if diff == 0:
                    break
                span_len = spans[idx][1] - spans[idx][0]
                if alloc[idx] < span_len:
                    alloc[idx] += 1
                    diff -= 1
        elif diff < 0:
            order = sorted(
                range(len(spans)),
                key=lambda i: alloc[i],
                reverse=True,
            )
            for idx in order:
                if diff == 0:
                    break
                if alloc[idx] > 1:
                    alloc[idx] -= 1
                    diff += 1

        for (start, end), k in zip(spans, alloc):
            span_len = end - start
            k = min(span_len, max(1, k))
            local = np.linspace(0, span_len - 1, num=k, dtype=np.int64)
            chosen = [start + int(i) for i in local]
            kept.extend(chosen)
            kept_per_span.append(len(chosen))
        return sorted(set(kept)), kept_per_span

    if config.strategy == "l2_global":
        all_pos = [p for start, end in spans for p in range(start, end)]
        scores = np.array([salience[p] for p in all_pos], dtype=np.float32)
        top_local = np.argpartition(scores, -target_keep)[-target_keep:]
        kept_set = {all_pos[int(i)] for i in top_local}
        kept_sorted = sorted(kept_set)
        kept_per_span = [
            sum(1 for p in range(start, end) if p in kept_set) for start, end in spans
        ]
        return kept_sorted, kept_per_span

    # Default: l2_span_floor
    # Step 1: guarantee each contiguous span retains a floor of highest-L2 tokens
    # so sparse AnyRes tiles / quiet video frames are never wiped out.
    kept_set = set()
    effective_floor_ratio = min(config.min_span_ratio, config.keep_ratio)
    for start, end in spans:
        span_len = end - start
        floor_k = max(1, min(span_len, int(round(span_len * effective_floor_ratio))))
        span_scores = salience[start:end]
        if floor_k >= span_len:
            chosen = range(start, end)
        else:
            top_local = np.argpartition(span_scores, -floor_k)[-floor_k:]
            chosen = (start + int(i) for i in top_local)
        kept_set.update(chosen)

    # Step 2: allocate remaining budget globally by L2 salience across remaining tokens
    remaining = target_keep - len(kept_set)
    if remaining > 0:
        pool = [
            p for start, end in spans for p in range(start, end) if p not in kept_set
        ]
        if pool:
            pool_scores = np.array([salience[p] for p in pool], dtype=np.float32)
            take = min(remaining, len(pool))
            if take >= len(pool):
                kept_set.update(pool)
            else:
                top_local = np.argpartition(pool_scores, -take)[-take:]
                kept_set.update(pool[int(i)] for i in top_local)

    kept_sorted = sorted(kept_set)
    kept_per_span = [
        sum(1 for p in range(start, end) if p in kept_set) for start, end in spans
    ]
    return kept_sorted, kept_per_span


def _slice_sequence_tensor(
    tensor: Any, keep_mx: mx.array, orig_len: int
) -> Any:
    """Slice a tensor whose sequence axis has length ``orig_len``."""
    if not isinstance(tensor, mx.array):
        return tensor
    if tensor.ndim == 2 and tensor.shape[1] == orig_len:
        return tensor[:, keep_mx]
    if tensor.ndim == 3 and tensor.shape[2] == orig_len:
        # e.g., Qwen2-VL / Qwen2.5-VL 3D M-RoPE position_ids: (3, batch, seq_len)
        return tensor[:, :, keep_mx]
    if tensor.ndim == 3 and tensor.shape[1] == orig_len:
        # e.g., per-token embeddings: (batch, seq_len, hidden)
        return tensor[:, keep_mx, :]
    if tensor.ndim == 1 and tensor.shape[0] == orig_len:
        return tensor[keep_mx]
    return tensor


def prune_visual_embeddings(
    input_ids: mx.array,
    embedding_output: InputEmbeddingsFeatures,
    model_config: Any,
    mask: Optional[mx.array] = None,
    config: Optional[VisionPruningConfig] = None,
    extra_kwargs: Optional[Dict[str, Any]] = None,
) -> Tuple[
    mx.array,
    InputEmbeddingsFeatures,
    Optional[mx.array],
    Dict[str, Any],
    Optional[VisionPruningStats],
]:
    """Physically prune low-salience visual embeddings before LLM prefill.

    Safe by default: if ``config`` is disabled, batch size != 1, there are too
    few visual tokens, or embeddings do not align with ``input_ids``, returns
    the inputs unchanged without error.
    """
    extra = dict(extra_kwargs) if extra_kwargs is not None else {}
    if config is None or not config.enabled:
        return input_ids, embedding_output, mask, extra, None

    inputs_embeds = embedding_output.inputs_embeds
    if inputs_embeds is None or inputs_embeds.ndim != 3:
        return input_ids, embedding_output, mask, extra, None

    # Models with custom 4D attention masks, deepstack visual residuals, or
    # cross-attention encoder states require model-specific mask rebuilding;
    # skip safely rather than risking silent shape mismatches.
    if (
        embedding_output.attention_mask_4d is not None
        or embedding_output.deepstack_visual_embeds is not None
        or embedding_output.cross_attention_states is not None
    ):
        logger.debug(
            "Skipping visual token pruning for architecture with custom 4D/deepstack/cross-attention states"
        )
        return input_ids, embedding_output, mask, extra, None

    batch_size, orig_len, _ = inputs_embeds.shape
    if batch_size != 1 or input_ids.ndim != 2 or input_ids.shape != (1, orig_len):
        logger.debug(
            "Skipping visual token pruning: requires batch=1 aligned embeddings "
            "(got input_ids=%s, inputs_embeds=%s)",
            tuple(input_ids.shape),
            tuple(inputs_embeds.shape),
        )
        return input_ids, embedding_output, mask, extra, None

    media_token_ids = _apc.multimodal_token_ids_from_config(model_config)
    dyn_img_id = extra.get("image_token_index")
    if dyn_img_id is not None:
        media_token_ids = set(media_token_ids) | {int(dyn_img_id)}
    if not media_token_ids:
        return input_ids, embedding_output, mask, extra, None

    ids_list = input_ids[0].tolist()
    spans = _apc.media_token_spans(ids_list, media_token_ids)
    orig_per_span = [end - start for start, end in spans]
    total_vis = sum(orig_per_span)
    if total_vis < config.min_visual_tokens:
        return input_ids, embedding_output, mask, extra, None

    # Compute projected visual token L2-norm salience ||h_i||_2 directly on MLX
    norms_mx = mx.linalg.norm(inputs_embeds[0].astype(mx.float32), axis=-1)
    mx.eval(norms_mx)
    salience = np.asarray(norms_mx, dtype=np.float32)

    kept_vis, kept_per_span = select_visual_indices_to_keep(salience, spans, config)
    if len(kept_vis) >= total_vis:
        return input_ids, embedding_output, mask, extra, None

    vis_pos_set = {p for start, end in spans for p in range(start, end)}
    kept_vis_set = set(kept_vis)
    keep_all = [
        p for p in range(orig_len) if (p not in vis_pos_set) or (p in kept_vis_set)
    ]
    pruned_len = len(keep_all)
    n_dropped = orig_len - pruned_len
    keep_mx = mx.array(keep_all, dtype=mx.int32)

    new_input_ids = input_ids[:, keep_mx]
    new_embeds = inputs_embeds[:, keep_mx, :]
    new_mask = _slice_sequence_tensor(mask, keep_mx, orig_len) if mask is not None else None

    # Align sequence-indexed fields inside InputEmbeddingsFeatures
    new_position_ids = embedding_output.position_ids
    new_rope_deltas = embedding_output.rope_deltas
    if new_position_ids is not None:
        new_position_ids = _slice_sequence_tensor(new_position_ids, keep_mx, orig_len)
        if new_rope_deltas is not None and isinstance(new_rope_deltas, mx.array):
            # Compensate for shorter KV cache offset after pruning so decode positions
            # (cache_offset + rope_deltas) remain continuous with original RoPE timeline.
            new_rope_deltas = new_rope_deltas + n_dropped
    elif config.position_mode == "gapped":
        # Implicit 1D RoPE model (e.g. SmolVLM/Idefics3, LLaVA, InternVL):
        # preserve exact original 1D gapped indices during prefill and shift
        # decode offset by +n_dropped so generation resumes at orig_len.
        new_position_ids = keep_mx[None, :]
        new_rope_deltas = mx.array([[n_dropped]], dtype=mx.int32)

    new_visual_pos_masks = embedding_output.visual_pos_masks
    if new_visual_pos_masks is not None:
        new_visual_pos_masks = _slice_sequence_tensor(
            new_visual_pos_masks, keep_mx, orig_len
        )

    new_embedding_output = replace(
        embedding_output,
        inputs_embeds=new_embeds,
        position_ids=new_position_ids,
        rope_deltas=new_rope_deltas,
        visual_pos_masks=new_visual_pos_masks,
    )

    # Also align explicit position_ids / rope_deltas in extra_kwargs if caller passed them
    if extra.get("position_ids") is not None:
        extra["position_ids"] = _slice_sequence_tensor(
            extra["position_ids"], keep_mx, orig_len
        )
    if extra.get("rope_deltas") is not None and isinstance(
        extra["rope_deltas"], mx.array
    ):
        extra["rope_deltas"] = extra["rope_deltas"] + n_dropped

    stats = VisionPruningStats(
        original_seq_len=orig_len,
        pruned_seq_len=pruned_len,
        original_visual_tokens=total_vis,
        kept_visual_tokens=len(kept_vis),
        dropped_visual_tokens=total_vis - len(kept_vis),
        num_spans=len(spans),
        orig_per_span=orig_per_span,
        kept_per_span=kept_per_span,
        strategy=config.strategy,
        keep_ratio=config.keep_ratio,
        position_mode=config.position_mode,
    )
    logger.info(
        "Visual token pruning (%s, keep_ratio=%.2f): %d -> %d visual tokens "
        "(seq %d -> %d, spans=%s -> %s)",
        config.strategy,
        config.keep_ratio,
        stats.original_visual_tokens,
        stats.kept_visual_tokens,
        stats.original_seq_len,
        stats.pruned_seq_len,
        stats.orig_per_span,
        stats.kept_per_span,
    )
    return new_input_ids, new_embedding_output, new_mask, extra, stats
