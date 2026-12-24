from pathlib import Path
from typing import Dict, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from ..base import InputEmbeddingsFeatures, LanguageModelOutput
from .config import ModelConfig
from .engram import (
    HYV4FlashOffloadedEngramEmbedding,
    OffloadedEngramEmbedding,
    QuantizedEngramEmbedding,
)
from .language import LanguageModel


class Model(nn.Module):
    """Top-level HY4.1-Flash model wrapper (text-only + SSD-offloaded Engram)."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.language_model = LanguageModel(config.text_config)
        self.vision_tower = None
        self.model_path = config.model_path

    def _reject_vision_inputs(
        self,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
    ):
        if any(
            x is not None
            for x in (
                pixel_values,
                pixel_values_videos,
                image_grid_thw,
                video_grid_thw,
            )
        ):
            raise NotImplementedError(
                "hy_v4_flash vision tower is disabled or omitted in text-only mode; "
                "image/video inputs are not supported."
            )

    def get_input_embeddings(
        self,
        input_ids: Optional[mx.array] = None,
        pixel_values: Optional[mx.array] = None,
        **kwargs,
    ) -> InputEmbeddingsFeatures:
        self._reject_vision_inputs(
            pixel_values=pixel_values,
            pixel_values_videos=kwargs.get("pixel_values_videos"),
            image_grid_thw=kwargs.get("image_grid_thw"),
            video_grid_thw=kwargs.get("video_grid_thw"),
        )
        return InputEmbeddingsFeatures(
            inputs_embeds=self.language_model.model.embed_tokens(input_ids)
        )

    def __call__(
        self,
        input_ids: Optional[mx.array] = None,
        pixel_values: Optional[mx.array] = None,
        mask: Optional[mx.array] = None,
        cache=None,
        **kwargs,
    ) -> LanguageModelOutput:
        self._reject_vision_inputs(
            pixel_values=pixel_values,
            pixel_values_videos=kwargs.get("pixel_values_videos"),
            image_grid_thw=kwargs.get("image_grid_thw"),
            video_grid_thw=kwargs.get("video_grid_thw"),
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
        filtered = {}
        for key, value in weights.items():
            if (
                key.startswith("model.dfly_layers.")
                or key.startswith("language_model.model.dfly_layers.")
                or key.startswith("model.mtp.")
                or key.startswith("language_model.model.mtp.")
                or key.startswith("mtp.")
            ):
                continue
            if drop_vision and (
                key.startswith("vit.") or key.startswith("vision_tower.")
            ):
                continue
            if key.startswith("language_model."):
                filtered[key] = value
            elif key.startswith("model.") or key.startswith("lm_head."):
                filtered[f"language_model.{key}"] = value
            else:
                filtered[key] = value

        sanitized = self.language_model.sanitize(filtered)
        self._install_engram_embeddings(sanitized)
        return sanitized

    @property
    def layers(self):
        return self.language_model.layers

    @property
    def cast_predicate(self):
        return self.language_model.cast_predicate

    def make_cache(self):
        return self.language_model.make_cache()


__all__ = ["Model"]
