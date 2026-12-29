from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from ..base import InputEmbeddingsFeatures, masked_scatter
from ..qwen3_vl import Model as Qwen3VLModel
from ..qwen3_vl import processing_qwen3_vl  # noqa: F401
from .config import ModelConfig
from .language import LanguageModel
from .vision import VisionModel


def sanitize_key(key):
    if key.startswith("model.language_model.visual"):
        key = key.replace("model.language_model.visual", "vision_tower", 1)
    elif key.startswith("model.language_model"):
        key = key.replace("model.language_model", "language_model.model", 1)
    elif key.startswith("model.visual"):
        key = key.replace("model.visual", "vision_tower", 1)
    elif key.startswith("lm_head"):
        key = key.replace("lm_head", "language_model.lm_head", 1)
    return key


NORM_WEIGHT_SUFFIXES = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    "model.norm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
)


def should_shift_norm_weights(weights):
    has_mtp_weights = any("mtp." in key for key in weights)
    has_unsanitized_conv1d = any(
        "conv1d.weight" in key and value.shape[-1] != 1
        for key, value in weights.items()
    )
    return has_mtp_weights or has_unsanitized_conv1d


def should_offset_norm_weight(original_key, shift_norm_weights):
    return shift_norm_weights or not original_key.startswith("language_model.")


class Model(Qwen3VLModel):

    def __init__(self, config: ModelConfig):
        # only initialize nn.Module, skip the initialization of vision_tower and language_model in the parent class
        nn.Module.__init__(self)
        self.config = config
        self.vision_tower = VisionModel(config.vision_config)
        self.language_model = LanguageModel(config.text_config, config)

    def get_input_embeddings(
        self,
        input_ids: Optional[mx.array] = None,
        pixel_values: Optional[mx.array] = None,
        **kwargs,
    ):
        video_pixels = kwargs.get("pixel_values_videos")
        mask = kwargs.get("mask")
        inputs_embeds = self.language_model.model.embed_tokens(input_ids)
        if pixel_values is None and video_pixels is None:
            position_ids, rope_deltas = self.language_model.get_rope_index(
                input_ids, attention_mask=mask
            )
            return InputEmbeddingsFeatures(
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                rope_deltas=rope_deltas,
            )

        image_grid = kwargs.get("image_grid_thw")
        video_grid = kwargs.get("video_grid_thw")
        dtype = self.vision_tower.patch_embed.proj.weight.dtype
        image_mask = input_ids == self.config.image_token_index
        video_mask = input_ids == self.config.video_token_index
        if mask is not None:
            valid = mask.astype(mx.bool_)
            image_mask = image_mask & valid
            video_mask = video_mask & valid
        visual_mask = image_mask | video_mask

        # A caller may supply all visual rows in prompt order. An image-only
        # cache hit still needs the current video's features.
        features = kwargs.get("cached_image_features")
        separate_video = pixel_values is not None and video_pixels is not None
        if separate_video and features is not None:
            separate_video = (
                features.size != int(visual_mask.sum()) * inputs_embeds.shape[-1]
            )

        cache = kwargs.get("vision_cache")
        key = kwargs.get("_image_key")
        if features is None and cache is not None and key is not None:
            features = cache.get(key)
        if features is None:
            # Video-only callers may pass their patches via either pixel argument.
            pixels = pixel_values if pixel_values is not None else video_pixels
            grid = image_grid if image_grid is not None else video_grid
            features, _ = self.vision_tower(pixels.astype(dtype), grid)
            if cache is not None and key is not None:
                mx.eval(features)
                cache.put(key, features)

        token_mask = image_mask if separate_video else visual_mask
        inputs_embeds = masked_scatter(
            inputs_embeds,
            mx.broadcast_to(token_mask[..., None], inputs_embeds.shape),
            features,
        )
        if separate_video:
            video_features, _ = self.vision_tower(
                video_pixels.astype(dtype), video_grid
            )
            inputs_embeds = masked_scatter(
                inputs_embeds,
                mx.broadcast_to(video_mask[..., None], inputs_embeds.shape),
                video_features,
            )

        position_ids, rope_deltas = self.language_model.get_rope_index(
            input_ids, image_grid, video_grid, mask
        )
        return InputEmbeddingsFeatures(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            rope_deltas=rope_deltas,
        )

    def sanitize(self, weights):
        # The MTP draft shard is separate from the base model. Its presence
        # must not select the base model's RMSNorm loading convention.
        weights = {key: value for key, value in weights.items() if "mtp." not in key}
        shift_norm_weights = should_shift_norm_weights(weights)

        if self.config.text_config.tie_word_embeddings:
            weights.pop("lm_head.weight", None)

        sanitized_weights = {}
        for key, value in weights.items():
            original_key = key
            key = sanitize_key(key)

            if "conv1d.weight" in key and value.shape[-1] != 1:
                value = value.moveaxis(2, 1)
            # Qwen3.8 ships the Conv3d patch embed in PyTorch NCDHW order,
            # while MLX convolutions expect NDHWC. Guard on the trailing axis
            # so re-sanitizing already-converted weights is a no-op.
            if key.endswith("patch_embed.proj.weight") and value.ndim == 5:
                in_ch = self.config.vision_config.in_channels
                if value.shape[-1] != in_ch and value.shape[1] == in_ch:
                    value = value.transpose(0, 2, 3, 4, 1)
            if any(key.endswith(sfx) for sfx in NORM_WEIGHT_SUFFIXES):
                if value.ndim == 1 and should_offset_norm_weight(
                    original_key, shift_norm_weights
                ):
                    value += 1.0

            sanitized_weights[key] = value

        return sanitized_weights

    @property
    def quant_predicate(self):
        return self.language_model.quant_predicate

    @property
    def cast_predicate(self):
        return self.language_model.cast_predicate
