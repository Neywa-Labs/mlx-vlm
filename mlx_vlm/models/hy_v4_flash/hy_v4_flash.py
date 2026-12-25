from pathlib import Path
from typing import Dict, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from ..base import InputEmbeddingsFeatures, LanguageModelOutput, masked_scatter
from . import processing_hy_v4_flash  # noqa: F401
from .config import ModelConfig
from .engram import (
    HYV4FlashOffloadedEngramEmbedding,
    OffloadedEngramEmbedding,
    QuantizedEngramEmbedding,
)
from .language import LanguageModel
from .vision import VisionModel, sanitize_vision_weights


class Model(nn.Module):
    """Top-level HY4.1-Flash multimodal model (vision + text + SSD-offloaded Engram)."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.language_model = LanguageModel(config.text_config, config)
        self.vision_tower = (
            None
            if (config.skip_vision or config.vision_config is None)
            else VisionModel(config.vision_config)
        )
        self.model_path = config.model_path

    def _reject_vision_inputs(
        self,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        cached_image_features=None,
    ):
        if any(
            x is not None
            for x in (
                pixel_values,
                pixel_values_videos,
                image_grid_thw,
                video_grid_thw,
                cached_image_features,
            )
        ):
            raise NotImplementedError(
                "hy_v4_flash vision tower is disabled or omitted in text-only mode; "
                "image/video inputs are not supported."
            )

    def _encode_vision(self, pixel_values: mx.array, grid_thw) -> mx.array:
        if grid_thw is None:
            raise ValueError(
                "hy_v4_flash vision encoding requires `image_grid_thw` or `video_grid_thw`."
            )
        return self.vision_tower(pixel_values, grid_thw)

    def get_input_embeddings(
        self,
        input_ids: Optional[mx.array] = None,
        pixel_values: Optional[mx.array] = None,
        **kwargs,
    ) -> InputEmbeddingsFeatures:
        pixel_values_videos = kwargs.get("pixel_values_videos")
        image_grid_thw = kwargs.get("image_grid_thw")
        video_grid_thw = kwargs.get("video_grid_thw")
        mm_token_type_ids = kwargs.get("mm_token_type_ids")
        cached = kwargs.get("cached_image_features")
        mask = kwargs.get("mask")
        if mask is None:
            mask = kwargs.get("attention_mask")

        if self.vision_tower is None:
            self._reject_vision_inputs(
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                cached_image_features=cached,
            )

        inputs_embeds = self.language_model.model.embed_tokens(input_ids)

        has_vision = any(
            x is not None for x in (pixel_values, pixel_values_videos, cached)
        )
        if not has_vision:
            # On an APC/prefix-cache hit, dispatch.py primes full-prompt
            # position_ids/rope_deltas and trims input_ids to the text suffix
            # while leaving image_grid_thw/video_grid_thw/mm_token_type_ids in
            # kwargs. Preserve caller position metadata for offset slicing
            # instead of recomputing against the trimmed suffix.
            return InputEmbeddingsFeatures(
                inputs_embeds=inputs_embeds,
                position_ids=kwargs.get("position_ids"),
                rope_deltas=kwargs.get("rope_deltas"),
            )

        if cached is not None:
            visual_mask = (input_ids == self.config.image_token_id) | (
                input_ids == self.config.video_token_id
            )
            inputs_embeds = masked_scatter(
                inputs_embeds,
                mx.broadcast_to(visual_mask[..., None], inputs_embeds.shape),
                cached.astype(inputs_embeds.dtype),
            )
        else:
            if pixel_values is not None:
                image_features = self._encode_vision(pixel_values, image_grid_thw)
                image_mask = input_ids == self.config.image_token_id
                inputs_embeds = masked_scatter(
                    inputs_embeds,
                    mx.broadcast_to(image_mask[..., None], inputs_embeds.shape),
                    image_features.astype(inputs_embeds.dtype),
                )

            if pixel_values_videos is not None:
                video_features = self._encode_vision(
                    pixel_values_videos, video_grid_thw
                )
                video_mask = input_ids == self.config.video_token_id
                inputs_embeds = masked_scatter(
                    inputs_embeds,
                    mx.broadcast_to(video_mask[..., None], inputs_embeds.shape),
                    video_features.astype(inputs_embeds.dtype),
                )

        position_ids, rope_deltas = self.language_model.get_rope_index(
            input_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            attention_mask=mask,
            mm_token_type_ids=mm_token_type_ids,
        )
        return InputEmbeddingsFeatures(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            rope_deltas=rope_deltas,
        )

    def __call__(
        self,
        input_ids: Optional[mx.array] = None,
        pixel_values: Optional[mx.array] = None,
        mask: Optional[mx.array] = None,
        cache=None,
        **kwargs,
    ) -> LanguageModelOutput:
        pixel_values_videos = kwargs.pop("pixel_values_videos", None)
        image_grid_thw = kwargs.pop("image_grid_thw", None)
        video_grid_thw = kwargs.pop("video_grid_thw", None)
        mm_token_type_ids = kwargs.pop("mm_token_type_ids", None)
        cached_image_features = kwargs.pop("cached_image_features", None)

        if self.vision_tower is None:
            self._reject_vision_inputs(
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                cached_image_features=cached_image_features,
            )

        attn_mask = kwargs.pop("attention_mask", None)
        if mask is not None and attn_mask is not None:
            if mask.shape != attn_mask.shape or not bool(
                mx.array_equal(mask.astype(mx.bool_), attn_mask.astype(mx.bool_)).item()
            ):
                raise ValueError(
                    "Conflicting `mask` and `attention_mask` passed to hy_v4_flash.Model."
                )
        effective_mask = mask if mask is not None else attn_mask

        has_vision = any(
            x is not None
            for x in (
                pixel_values,
                pixel_values_videos,
                cached_image_features,
            )
        )
        if has_vision:
            features = self.get_input_embeddings(
                input_ids=input_ids,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                mm_token_type_ids=mm_token_type_ids,
                cached_image_features=cached_image_features,
                mask=effective_mask,
            )
            explicit_pos = kwargs.pop("position_ids", None)
            explicit_deltas = kwargs.pop("rope_deltas", None)
            kwargs.pop("inputs_embeds", None)
            return self.language_model(
                input_ids,
                cache=cache,
                inputs_embeds=features.inputs_embeds,
                attention_mask=effective_mask,
                position_ids=(
                    explicit_pos if explicit_pos is not None else features.position_ids
                ),
                rope_deltas=(
                    explicit_deltas
                    if explicit_deltas is not None
                    else features.rope_deltas
                ),
                **kwargs,
            )

        return self.language_model(
            input_ids,
            cache=cache,
            attention_mask=effective_mask,
            **kwargs,
        )

    @property
    def model_path(self):
        return getattr(self, "_model_path", None)

    @model_path.setter
    def model_path(self, value):
        self._model_path = value
        language_model = getattr(self, "language_model", None)
        if language_model is not None:
            for layer in language_model.layers:
                engram = getattr(layer, "engram_layer", None)
                if engram is None:
                    continue
                emb = engram.multi_head_embedding.embedding
                if isinstance(emb, OffloadedEngramEmbedding):
                    emb.restore_parameters()

    def _has_safetensors_on_disk(self, model_path) -> bool:
        if model_path is None:
            return False
        path = Path(model_path)
        return (path / "model.safetensors.index.json").exists() or (
            path / "model.safetensors"
        ).exists()

    def _install_engram_embeddings(self, weights: Dict[str, mx.array]) -> None:
        can_offload = self._has_safetensors_on_disk(self.config.model_path)
        for idx, layer in enumerate(self.language_model.layers):
            engram = getattr(layer, "engram_layer", None)
            if engram is None:
                continue
            prefix = (
                f"language_model.model.layers.{idx}.engram_layer."
                "multi_head_embedding.embedding"
            )
            packed = weights.get(f"{prefix}.weight")
            if packed is None:
                continue
            scales = weights.get(f"{prefix}.scales")
            biases = weights.get(f"{prefix}.biases")
            current_emb = engram.multi_head_embedding.embedding
            if scales is not None:
                dims = (
                    current_emb.weight.shape[1]
                    if not isinstance(current_emb, QuantizedEngramEmbedding)
                    else current_emb.weight.shape[1] * 32 // current_emb.bits
                )
                packed_w = (
                    packed.view(mx.uint32)
                    if packed.dtype in (mx.uint8, mx.int8)
                    else packed
                )
                bits = 32 * packed_w.shape[1] // dims
                group_size = dims // scales.shape[1]
                mode = (
                    f"mxfp{bits}"
                    if (biases is None and scales.dtype == mx.uint8)
                    else "affine"
                )
                engram.multi_head_embedding.embedding = QuantizedEngramEmbedding(
                    packed_w.shape[0],
                    dims,
                    group_size=group_size,
                    bits=bits,
                    scale_dtype=scales.dtype,
                    mode=mode,
                )
                weights[f"{prefix}.weight"] = packed_w

            if can_offload:
                source_emb = engram.multi_head_embedding.embedding
                names = tuple(source_emb.parameters())
                source_emb.load_weights(
                    [(name, weights[f"{prefix}.{name}"]) for name in names]
                )
                engram.multi_head_embedding.embedding = (
                    HYV4FlashOffloadedEngramEmbedding(
                        self.config.model_path,
                        prefix,
                        source_emb,
                        use_pread_nocache=self.config.engram_use_pread_nocache,
                    )
                )
                for name in names:
                    del weights[f"{prefix}.{name}"]

    def quantization_path_aliases(self, path: str) -> Tuple[str, ...]:
        """Map MLX runtime module paths back to raw/smt checkpoint quantization keys."""
        if path.startswith("vision_tower."):
            return ("vit." + path[len("vision_tower.") :],)
        rel = (
            path[len("language_model.") :]
            if path.startswith("language_model.")
            else path
        )
        aliases = []
        if ".switch_mlp." in rel:
            raw = rel.replace(".switch_mlp.", ".experts.")
            aliases.extend((raw, f"language_model.{raw}"))
        if rel.endswith(".self_attn.embed_q") or rel.endswith(".self_attn.unembed_out"):
            raw = rel.rsplit(".", 1)[0] + ".kv_b_proj"
            aliases.extend((raw, f"language_model.{raw}"))
        return tuple(aliases)

    def sanitize(self, weights: Dict[str, mx.array]) -> Dict[str, mx.array]:
        drop_vision = self.config.skip_vision or self.vision_tower is None
        lm_weights: Dict[str, mx.array] = {}
        vision_weights: Dict[str, mx.array] = {}

        for key, value in weights.items():
            if (
                key.startswith("model.dfly_layers.")
                or key.startswith("language_model.model.dfly_layers.")
                or key.startswith("model.mtp.")
                or key.startswith("language_model.model.mtp.")
                or key.startswith("mtp.")
            ):
                continue
            if (
                key.startswith("vit.")
                or key.startswith("vision_tower.")
                or key.startswith("model.vision_tower.")
            ):
                if not drop_vision:
                    vision_weights[key] = value
                continue
            if key.startswith("language_model."):
                lm_weights[key] = value
            elif key.startswith("model.") or key.startswith("lm_head."):
                lm_weights[f"language_model.{key}"] = value
            else:
                lm_weights[key] = value

        sanitized = self.language_model.sanitize(lm_weights)
        self._install_engram_embeddings(sanitized)
        if vision_weights and self.vision_tower is not None:
            sanitized.update(
                sanitize_vision_weights(vision_weights, self.config.vision_config)
            )
        return sanitized

    @property
    def layers(self):
        return self.language_model.layers

    @property
    def cast_predicate(self):
        return self.language_model.cast_predicate

    def make_cache(self):
        return self.language_model.make_cache()


__all__ = ["Model", "VisionModel"]
