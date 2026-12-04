"""Native MLX Molmo3, including image-conditioned grounding feedback."""

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..base import InputEmbeddingsFeatures, LanguageModelOutput
from ..cache import KVCache
from .config import ModelConfig
from .grounding import (
    GroundingMixin,
    GroundingState,
    ImageContext,
    MaskAffinity,
    MlpMerge,
    SubpatchConv,
)
from .language import TextModel
from .vision import Connector, SinusoidalPosEmbed, VisionModel


@dataclass
class Molmo3InputEmbeddings(InputEmbeddingsFeatures):
    image_context: object = None
    padding_mask: object = None
    prefill_context: object = None

    def to_dict(self):
        return {
            **super().to_dict(),
            "image_context": self.image_context,
            "padding_mask": self.padding_mask,
            "prefill_context": self.prefill_context,
        }


class PrefillContext:
    """Immutable prompt metadata, shared by successive chunks of one request."""

    def __init__(self, input_ids, config, image_context=None):
        ids = np.array(input_ids)
        vision = np.isin(ids, config.vision_token_ids)
        spans = np.cumsum(~vision | (ids == config.frame_start_token_id), axis=-1)
        spans = np.where(vision, spans, -1)
        self.spans = mx.array(spans)
        self.length = ids.shape[1]
        blocked = ((spans[:, :-1] >= 0) & (spans[:, :-1] == spans[:, 1:])).any(0)
        self.boundaries = np.flatnonzero(np.r_[False, ~blocked, True]).tolist()
        self.image_slots = np.full(ids.shape, -1, dtype=np.int32)
        if image_context is not None:
            image = (ids == config.image_patch_id) | (ids == config.image_low_res_id)
            valid = np.array((image_context.token_pooling >= 0).any(-1))
            self.image_slots[image] = np.nonzero(valid)[1]

    def mask(self, start, end, padding_mask=None):
        query = self.spans[:, start:end, None]
        key = self.spans[:, None, :end]
        same_image = (query >= 0) & (query == key)
        causal = mx.arange(end)[None, :] <= mx.arange(start, end)[:, None]
        allowed = causal | same_image
        if padding_mask is not None:
            allowed &= padding_mask[:, None, :end].astype(mx.bool_)
        return allowed[:, None]


@dataclass
class PrefillState:
    context: PrefillContext
    image_hidden: object = None


def bidirectional_mask(input_ids, config, padding_mask=None):
    context = PrefillContext(input_ids, config)
    return context.mask(0, context.length, padding_mask)


class Molmo3Core(nn.Module, GroundingMixin):
    def __init__(self, config):
        super().__init__()
        self.config = config
        v, a, t = config.vision_config, config.adapter_config, config.text_config
        dim = v.hidden_size * len(a.vision_feature_layer)
        q, s, loc = config.point_query_dims
        sub, n_locs = config.subpatch_hidden_size, config.subpatch_location_size**2
        self.transformer = TextModel(t)
        self.vit = VisionModel(config)
        self.connector = Connector(config)
        self.subpatch_pos_embed = SinusoidalPosEmbed(
            dim, config.patch_position_embedding_size
        )
        self.x_norm = nn.RMSNorm(t.hidden_size, eps=t.rms_norm_eps)
        self.subpatch_hidden = nn.Linear(dim, sub)
        self.subpatch_conv = SubpatchConv(dim, sub, config.subpatch_conv_kernel)
        self.mask_affinity = MaskAffinity(dim, n_locs)
        self.patch_k = nn.Linear(t.hidden_size, q)
        self.subpatch_loc_k = MlpMerge(sub, t.hidden_size, sub * 2, s + loc * n_locs)
        self.patch_q = nn.Linear(t.hidden_size, q)
        self.subpatch_q = nn.Linear(t.hidden_size, s)
        self.loc_q = nn.Linear(t.hidden_size, n_locs)
        self.mask_q = nn.Linear(t.hidden_size, q + s + loc)
        self.build_subpatch_embeddings = nn.Linear(sub, t.hidden_size)
        self.build_location_embeddings = nn.Embedding(n_locs, t.hidden_size)

    def encode_images(self, input_ids, pixels, pooling, positions):
        b, crops, n, dim = pixels.shape
        grid = self.config.vision_config.grid_size
        x = pixels.reshape(b * crops, n, dim)
        if x.dtype == mx.uint8:
            x = x.astype(mx.float32) / 255.0 * 2 - 1
        hidden = self.vit(x.astype(self.vit.patch_embedding.weight.dtype))
        features = mx.concatenate(
            [hidden[i] for i in self.config.adapter_config.vision_feature_layer], -1
        ).reshape(b, crops * n, -1)
        features = features + self.subpatch_pos_embed(
            mx.maximum(positions.reshape(b, crops * n, 3), 0)
        ).astype(features.dtype)
        weights = self.mask_affinity(features, grid)
        valid = pooling >= 0
        batch = mx.arange(b)[:, None, None]
        indices = mx.maximum(pooling, 0)
        conv = self.subpatch_conv(features, grid)[batch, indices] * valid[..., None]
        vit = features[batch, indices] * valid[..., None]
        rows = tuple(mx.array(x) for x in np.nonzero(np.array(valid.any(-1))))
        image_features = self.connector(vit[rows], valid[rows])
        return ImageContext(pooling, image_features, vit, conv, weights, input_ids)


class Model(nn.Module):
    # Cache replacement drops the per-request grounding feedback.
    supports_kv_quantization = False

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model = Molmo3Core(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    @property
    def language_model(self):
        return self

    @property
    def layers(self):
        return self.model.transformer.blocks

    def make_cache(self):
        return [KVCache() for _ in self.layers]

    @staticmethod
    def grounding(cache):
        state = getattr(cache[0], "_molmo3_grounding", None)
        return state.results if state is not None else []

    def get_input_embeddings(self, input_ids, pixel_values=None, mask=None, **kwargs):
        c = self.config
        ids = input_ids.astype(mx.int32)
        x = self.model.transformer.wte(
            mx.where(ids == c.image_low_res_id, c.image_patch_id, ids)
        )
        context = None
        if pixel_values is not None:
            pooling, positions = kwargs.get("token_pooling"), kwargs.get(
                "patch_pos_ids"
            )
            if pooling is None or positions is None:
                raise ValueError(
                    "Molmo3 images require token_pooling and patch_pos_ids"
                )
            context = self.model.encode_images(ids, pixel_values, pooling, positions)
            rows = tuple(
                mx.array(x)
                for x in np.nonzero(
                    np.array((ids == c.image_patch_id) | (ids == c.image_low_res_id))
                )
            )
            if len(rows[0]) != len(context.image_features):
                raise ValueError("Image token and feature counts do not match")
            x[rows] = context.image_features.astype(x.dtype)
        has_points = np.isin(np.array(ids), c.grounding_token_ids).any()
        if has_points:
            if context is None:
                raise ValueError("Grounding in the prompt requires images or video")
            x = self.model.add_input_point_feedback(
                x, ids, kwargs.get("input_point_ids"), context
            )
        padding = (
            mask
            if mask is not None and mask.ndim == 2
            else mx.ones(ids.shape, dtype=mx.int32)
        )
        positions = mx.maximum(mx.cumsum(padding, -1) - 1, 0)
        prefill = PrefillContext(ids, c, context)
        return Molmo3InputEmbeddings(
            inputs_embeds=x,
            position_ids=positions,
            image_context=context,
            padding_mask=padding,
            prefill_context=prefill,
            prefill_chunk_boundaries=prefill.boundaries,
        )

    def __call__(
        self,
        input_ids=None,
        pixel_values=None,
        mask=None,
        cache=None,
        inputs_embeds=None,
        attention_mask_4d=None,
        position_ids=None,
        image_context=None,
        padding_mask=None,
        prefill_context=None,
        logits_to_keep=0,
        **kwargs,
    ):
        if input_ids is None:
            input_ids = kwargs.pop("inputs", None)
        offset = cache[0].offset if cache else 0
        if isinstance(offset, mx.array):
            raise ValueError(
                "Molmo3 grounding requires an individual request cache; continuous batching is not supported"
            )
        state = getattr(cache[0], "_molmo3_grounding", None) if cache else None
        prefilling = offset == 0 or inputs_embeds is not None
        if offset == 0 and inputs_embeds is None:
            embeddings = self.get_input_embeddings(
                input_ids, pixel_values, mask=mask, **kwargs
            )
            inputs_embeds = embeddings.inputs_embeds
            attention_mask_4d = embeddings.attention_mask_4d
            position_ids = embeddings.position_ids
            image_context = embeddings.image_context
            padding_mask = embeddings.padding_mask
            prefill_context = embeddings.prefill_context
        elif inputs_embeds is None:
            ids = mx.where(
                input_ids == self.config.image_low_res_id,
                self.config.image_patch_id,
                input_ids,
            )
            inputs_embeds = self.model.transformer.wte(ids)
            if state is not None:
                if input_ids.shape[1] != 1:
                    raise ValueError("Grounded decoding requires one token per step")
                inputs_embeds = self.model.add_grounding_feedback(inputs_embeds, state)
        b, n, _ = inputs_embeds.shape
        end = offset + n
        if prefilling:
            progress = getattr(cache[0], "_molmo3_prefill", None) if cache else None
            if offset and (progress is None or progress.context is not prefill_context):
                raise ValueError(
                    "Molmo3 prefix-cache reuse is not supported; start a fresh prompt cache"
                )
            if prefill_context is None:
                ids = input_ids if input_ids is not None else mx.zeros((b, n), mx.int32)
                prefill_context = PrefillContext(ids, self.config, image_context)
            if end > prefill_context.length or end not in prefill_context.boundaries:
                raise ValueError(
                    "Molmo3 prefill must end outside a bidirectional visual span"
                )
            finished = end == prefill_context.length
            if not finished and not cache:
                raise ValueError("Chunked Molmo3 prefill requires a prompt cache")
            if offset == 0:
                progress = PrefillState(prefill_context)
                if image_context is not None:
                    progress.image_hidden = mx.zeros(
                        (
                            *image_context.token_pooling.shape[:2],
                            self.config.hidden_size,
                        ),
                        dtype=inputs_embeds.dtype,
                    )
                state = None
                if cache:
                    cache[0]._molmo3_grounding = None
                    cache[0]._molmo3_padding = padding_mask
                    cache[0]._molmo3_prefill = progress
            if (
                position_ids is not None
                and position_ids.shape[-1] == prefill_context.length
            ):
                position_ids = position_ids[:, offset:end]
            elif position_ids is None and padding_mask is not None:
                position_ids = mx.maximum(mx.cumsum(padding_mask, -1) - 1, 0)[
                    :, offset:end
                ]
            if attention_mask_4d is None:
                attention_mask_4d = prefill_context.mask(offset, end, padding_mask)
            elif attention_mask_4d.shape[-2] == prefill_context.length:
                attention_mask_4d = attention_mask_4d[..., offset:end, :end]
        elif cache and getattr(cache[0], "_molmo3_prefill", None) is not None:
            raise ValueError("Finish the current Molmo3 prefill before decoding")
        if position_ids is None:
            padding = getattr(cache[0], "_molmo3_padding", None) if cache else None
            pad_count = (padding == 0).sum(-1)[:, None] if padding is not None else 0
            position_ids = (
                mx.broadcast_to(mx.arange(offset, end)[None], (b, n)) - pad_count
            )
        if attention_mask_4d is None and n > 1:
            attention_mask_4d = (
                mx.arange(end)[None, :] <= mx.arange(offset, end)[:, None]
            )
        if (
            not prefilling
            and cache
            and getattr(cache[0], "_molmo3_padding", None) is not None
        ):
            padding = cache[0]._molmo3_padding
            keys = mx.concatenate(
                [
                    padding.astype(mx.bool_),
                    mx.ones((b, end - padding.shape[1]), dtype=mx.bool_),
                ],
                -1,
            )[:, None, None]
            attention_mask_4d = (
                keys if attention_mask_4d is None else attention_mask_4d & keys
            )
        hidden = self.model.transformer(
            inputs_embeds, position_ids, attention_mask_4d, cache
        )
        if prefilling:
            if image_context is not None:
                slots = prefill_context.image_slots[:, offset:end]
                rows = np.nonzero(slots >= 0)
                if len(rows[0]):
                    target = (mx.array(rows[0]), mx.array(slots[rows]))
                    progress.image_hidden[target] = hidden[
                        tuple(mx.array(x) for x in rows)
                    ]
                    if not finished:
                        # Keep only visual rows alive across chunk evaluations.
                        mx.eval(progress.image_hidden)
            if finished:
                if image_context is not None:
                    state = GroundingState(b)
                    state.image = self.model.build_image_cache(
                        progress.image_hidden, image_context
                    )
                    if cache:
                        cache[0]._molmo3_grounding = state
                if cache:
                    cache[0]._molmo3_prefill = None
        keep = hidden[:, -logits_to_keep:] if logits_to_keep else hidden
        logits = self.lm_head(self.model.transformer.ln_f(keep))
        if state is not None:
            logits = self.model.resolve_grounding(
                input_ids[:, -1], hidden[:, -1], logits, state
            )
        return LanguageModelOutput(logits=logits)

    @staticmethod
    def sanitize(weights):
        result = {}
        for name, value in weights.items():
            name = name.replace(
                "model.vit.transformer.resblocks.", "model.vit.resblocks."
            )
            # Source Conv2d uses OIHW; MLX uses OHWI. The shapes distinguish
            # original and already-converted weights, so reload is idempotent.
            if (
                name
                in (
                    "model.subpatch_conv.proj.weight",
                    "model.subpatch_conv.conv.weight",
                    "model.mask_affinity.conv.weight",
                )
                and value.ndim == 4
                and value.shape[2] == value.shape[3]
            ):
                value = value.transpose(0, 2, 3, 1)
            result[name] = value
        return result

    @staticmethod
    def quant_predicate(path, module):
        # Preserve the vision encoder, spatial heads, and special-token embeddings.
        return path.startswith("model.transformer.blocks.") or path == "lm_head"
