from dataclasses import replace

import mlx.core as mx
import mlx.nn as nn

from ..glm5_next.glm5_next import Model as Glm5NextModel
from ..glm5_next.vision import VisionModel as Glm5NextVisionModel
from ..switch_layers import EXPERT_WEIGHT_SUFFIXES
from .config import ModelConfig
from .language import LanguageModel


def prepare_weights(weights, config):
    """Preserve native E4M3 bytes and per-row E8M0 groups when splitting MLA."""
    output = {}
    next_token = f"model.language_model.layers.{config.num_hidden_layers}."
    for name, value in weights.items():
        if name.startswith(next_token):
            # The prediction head is separate from the autoregressive decoder.
            continue
        if name.startswith("model.visual."):
            name = "vision_tower." + name.removeprefix("model.visual.")
        elif name.startswith("model.language_model."):
            name = "language_model.model." + name.removeprefix("model.language_model.")
        elif name.startswith("lm_head."):
            name = "language_model." + name
        elif name.startswith("loop_region_gate_1_"):
            name = "language_model.model.loop_damp_gates." + name.removeprefix(
                "loop_region_gate_1_"
            )
        output[name] = value

    pack_mxfp8(output)
    for i in range(config.num_hidden_layers):
        prepare_layer(output, config, f"language_model.model.layers.{i}")
    return output


def pack_mxfp8(output):
    for key in list(output):
        if key.endswith(".weight_scale_inv"):
            prefix = key.removesuffix("weight_scale_inv")
            w = output[prefix + "weight"]
            scales = output.pop(key)
            if scales.dtype != mx.uint8 or scales.shape != (
                *w.shape[:-1],
                w.shape[-1] // 32,
            ):
                raise ValueError(f"Unexpected MXFP8 scales for {key}")
            output[prefix + "weight"] = w.view(mx.uint32)
            output[prefix + "scales"] = scales


def prepare_layer(output, config, base):
    """Split MLA and stack the experts for a target or prediction layer."""
    for suffix in EXPERT_WEIGHT_SUFFIXES:
        for projection in ("gate_proj", "up_proj", "down_proj"):
            ending = f"{projection}.{suffix}"
            if f"{base}.mlp.experts.0.{ending}" in output:
                output[f"{base}.mlp.switch_mlp.{ending}"] = mx.stack(
                    [
                        output.pop(f"{base}.mlp.experts.{expert}.{ending}")
                        for expert in range(config.n_routed_experts)
                    ]
                )
        key = f"{base}.self_attn.kv_b_proj.{suffix}"
        if key in output:
            kv = output.pop(key).reshape(
                config.num_attention_heads,
                config.qk_nope_head_dim + config.v_head_dim,
                -1,
            )
            k, v = mx.split(kv, [config.qk_nope_head_dim], axis=1)
            output[f"{base}.self_attn.k_proj.{suffix}"] = mx.contiguous(k)
            output[f"{base}.self_attn.v_proj.{suffix}"] = mx.contiguous(v)


class VisionModel(Glm5NextVisionModel):
    def __init__(self, config):
        # The shared vision MLP expects a numeric bound. Disable clipping for
        # GLM-5.4 without writing a non-finite value into the checkpoint config.
        if not config.swiglu_limit or config.swiglu_limit < 0:
            config = replace(config, swiglu_limit=float("inf"))
        super().__init__(config)
        self.merger.post_projection_norm.eps = config.rms_norm_eps


class Model(Glm5NextModel):
    def __init__(self, config: ModelConfig):
        nn.Module.__init__(self)
        self.config = config
        self.model_type = config.model_type
        self.vision_tower = VisionModel(config.vision_config)
        self.language_model = LanguageModel(config.text_config)

    def get_rope_index(
        self, input_ids, image_grid_thw=None, video_grid_thw=None, attention_mask=None
    ):
        merge = self.config.vision_config.spatial_merge_size
        images = iter(image_grid_thw.tolist() if image_grid_thw is not None else [])
        frames = iter(
            self._video_grid(video_grid_thw).tolist()
            if video_grid_thw is not None
            else []
        )
        masks = attention_mask.tolist() if attention_mask is not None else None
        rows, deltas = [], []
        for b, ids in enumerate(input_ids.tolist()):
            cursor = valid = i = 0
            positions = []
            in_video = False
            while i < len(ids):
                token = ids[i]
                if masks is not None and not masks[b][i]:
                    positions.append((0, 0, 0))
                    i += 1
                    continue
                if token == self.config.video_start_token_id:
                    in_video = True
                elif token == self.config.video_end_token_id:
                    in_video = False
                if token != self.config.image_token_id:
                    positions.append((cursor,) * 3)
                    cursor += 1
                    valid += 1
                    i += 1
                    continue
                grid = next(frames if in_video else images, None)
                if grid is None:
                    raise ValueError("Missing visual grid for GLM placeholders.")
                t, h, w = grid
                h, w = h // merge, w // merge
                count = t * h * w
                if not count or ids[i : i + count] != [token] * count:
                    raise ValueError(
                        "Visual grid does not match GLM placeholder sequence."
                    )
                positions.extend(
                    (cursor + z, cursor + y, cursor + x)
                    for z in range(t)
                    for y in range(h)
                    for x in range(w)
                )
                cursor += max(t, h, w)
                valid += count
                i += count
            rows.append(positions)
            deltas.append([cursor - valid])
        return mx.array(rows, dtype=mx.int32).transpose(2, 0, 1), mx.array(deltas)

    def get_input_embeddings(self, input_ids=None, pixel_values=None, **kwargs):
        features = super().get_input_embeddings(input_ids, pixel_values, **kwargs)
        image_grid = kwargs.get("image_grid_thw")
        video_grid = kwargs.get("video_grid_thw")
        if image_grid is not None or video_grid is not None:
            features.position_ids, features.rope_deltas = self.get_rope_index(
                input_ids, image_grid, video_grid, features.attention_mask
            )
        return features

    def __call__(self, input_ids, pixel_values=None, mask=None, cache=None, **kwargs):
        features = self.get_input_embeddings(
            input_ids, pixel_values, mask=mask, **kwargs
        )
        return self.language_model(
            input_ids,
            inputs_embeds=features.inputs_embeds,
            cache=cache,
            position_ids=kwargs.get("position_ids", features.position_ids),
            attention_mask=kwargs.get("attention_mask", features.attention_mask),
            logits_to_keep=kwargs.get("logits_to_keep", 0),
            return_hidden=kwargs.get("return_hidden", False),
            return_shared_kv=kwargs.get("return_shared_kv", False),
            skip_logits=kwargs.get("skip_logits", False),
        )

    def sanitize(self, weights):
        return self.vision_tower.sanitize(
            prepare_weights(weights, self.config.text_config)
        )

    @property
    def cast_predicate(self):
        return lambda path: not path.endswith("e_score_correction_bias")

    @property
    def quant_predicate(self):
        def predicate(path, module):
            return path.startswith(
                "language_model.model.layers."
            ) and not path.endswith((".gate", ".indexer.weights_proj"))

        return predicate
