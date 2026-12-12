"""Shared Qwen layers with the checkpoint's one-dimensional text RoPE."""

from ..qwen3_5.config import TextConfig as QwenTextConfig
from ..qwen3_5.language import Qwen3_5DecoderLayer
from ..qwen3_next.language import Qwen3NextAttention


class TextConfig(QwenTextConfig):
    @classmethod
    def from_dict(cls, config):
        config = dict(config)
        rope = dict(config.get("rope_parameters", {}))
        rope.setdefault("mrope_section", [11, 11, 10])
        config["rope_parameters"] = rope
        # The DiT backbone has no token embedding table.
        config.setdefault("vocab_size", 0)
        config.setdefault("model_type", "qwen3_5")
        return super().from_dict(config)

    @property
    def partial_rotary_factor(self):
        return self.rope_parameters["partial_rotary_factor"]

    @property
    def rope_theta(self):
        return self.rope_parameters["rope_theta"]

    @property
    def rope_scaling(self):
        return self.rope_parameters


class TextAttention(Qwen3NextAttention):
    def __call__(self, x, mask=None, cache=None, **kwargs):
        # Qwen3.5 forwards multimodal position metadata. Music uses the text
        # attention's absolute cache offset and ordinary partial RoPE instead.
        return super().__call__(x, mask=mask, cache=cache)


def use_text_attention(layer, args):
    if not layer.is_linear:
        layer.self_attn = TextAttention(args)
    return layer


def decoder_layer(args, index):
    return use_text_attention(Qwen3_5DecoderLayer(args, index), args)
