from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from ..base import InputEmbeddingsFeatures, masked_scatter
from ..llava_onevision.llava_onevision import get_anyres_image_grid_shape, unpad_image
from . import processing_llava_next  # noqa: F401
from .config import ModelConfig
from .language import LanguageModel
from .vision import VisionModel


class LlavaMultiModalProjector(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.linear_1 = nn.Linear(
            config.vision_config.hidden_size, config.text_config.hidden_size, bias=True
        )
        self.gelu = nn.GELU()
        self.linear_2 = nn.Linear(
            config.text_config.hidden_size, config.text_config.hidden_size, bias=True
        )

    def __call__(self, x: mx.array) -> mx.array:
        x = self.linear_1(x)
        x = self.gelu(x)
        x = self.linear_2(x)
        return x


class Model(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.vision_tower = VisionModel(config.vision_config)
        self.language_model = LanguageModel(config.text_config)
        embed_std = 1 / mx.sqrt(config.text_config.hidden_size)
        self.image_newline = (
            mx.random.normal((config.text_config.hidden_size,)) * embed_std
        )

        self.multi_modal_projector = LlavaMultiModalProjector(config)
        self.vision_feature_layer = config.vision_feature_layer
        self.vision_feature_select_strategy = config.vision_feature_select_strategy

    def get_image_features(self, pixel_values: mx.array, image_sizes) -> mx.array:
        """Encode the tiles and pack them into one row per image placeholder."""
        if image_sizes is None:
            raise ValueError("llava_next needs image_sizes to unpad image features")
        image_sizes = mx.array(image_sizes).reshape(-1, 2).tolist()

        vision_config = self.config.vision_config
        grids = [
            get_anyres_image_grid_shape(
                size, self.config.image_grid_pinpoints, vision_config.image_size
            )
            for size in image_sizes
        ]
        if pixel_values.ndim == 5:
            # The processor pads the tile axis to the batch maximum; drop the padding.
            pixel_values = mx.concatenate(
                [
                    pixels[: rows * cols + 1]
                    for pixels, (rows, cols) in zip(pixel_values, grids)
                ]
            )

        # Get the output hidden states from the vision model
        *_, hidden_states = self.vision_tower(
            pixel_values.transpose(0, 2, 3, 1), output_hidden_states=True
        )

        # Select the hidden states from the desired layer
        selected_image_feature = hidden_states[self.vision_feature_layer]

        if self.vision_feature_select_strategy == "default":
            selected_image_feature = selected_image_feature[:, 1:]
        elif self.vision_feature_select_strategy != "full":
            raise ValueError(
                "Unexpected feature selection strategy: "
                f"{self.vision_feature_select_strategy}"
            )

        # Pass image features through the multi-modal projector
        features = self.multi_modal_projector(selected_image_feature)

        # Each image is its base tile, then the unpadded grid with a newline per row
        side = vision_config.image_size // vision_config.patch_size
        packed = []
        start = 0
        for size, (rows, cols) in zip(image_sizes, grids):
            end = start + rows * cols + 1
            grid = features[start + 1 : end].reshape(rows, cols, side, side, -1)
            grid = grid.transpose(4, 0, 2, 1, 3).reshape(-1, rows * side, cols * side)
            grid = unpad_image(grid, size)
            newline = mx.broadcast_to(
                self.image_newline[:, None, None].astype(grid.dtype),
                (*grid.shape[:2], 1),
            )
            grid = mx.concatenate([grid, newline], axis=-1)
            packed += [features[start], grid.flatten(1).T]
            start = end
        return mx.concatenate(packed)

    def get_input_embeddings(
        self,
        input_ids: Optional[mx.array] = None,
        pixel_values: Optional[mx.array] = None,
        **kwargs,
    ):
        if pixel_values is None:
            return InputEmbeddingsFeatures(
                inputs_embeds=self.language_model.model.embed_tokens(input_ids)
            )

        # Get the input embeddings from the language model
        inputs_embeds = self.language_model.model.embed_tokens(input_ids)

        cached = kwargs.get("cached_image_features", None)
        if cached is not None:
            image_features = cached
        else:
            image_features = self.get_image_features(
                pixel_values, kwargs.get("image_sizes", None)
            )

        inputs_embeds = masked_scatter(
            inputs_embeds,
            (input_ids == self.config.image_token_index)[..., None],
            image_features.astype(inputs_embeds.dtype),
        )
        return InputEmbeddingsFeatures(inputs_embeds=inputs_embeds)

    @property
    def layers(self):
        return self.language_model.model.layers

    def __call__(
        self,
        input_ids: mx.array,
        pixel_values: mx.array,
        mask: mx.array,
        cache=None,
        **kwargs,
    ):

        input_embeddings_features = self.get_input_embeddings(
            input_ids, pixel_values, **kwargs
        )
        logits = self.language_model(
            input_ids,
            cache=cache,
            inputs_embeds=input_embeddings_features.inputs_embeds,
        )
        return logits
