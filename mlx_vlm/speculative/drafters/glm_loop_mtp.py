"""GLM-5.4's native one-layer multi-token predictor."""

from dataclasses import dataclass, replace

import mlx.core as mx
import mlx.nn as nn

from ...fp8 import MLX_MXFP8_QUANTIZATION
from ...models.base import BaseModelConfig, create_attention_mask
from ...models.cache import KVCache
from ...models.glm_loop.config import TextConfig
from ...models.glm_loop.glm_loop import pack_mxfp8, prepare_layer
from ...models.glm_loop.language import DecoderLayer, RotaryEmbedding
from .glm5_next_mtp.split import Glm5NextMTPSplitter
from .mtp_base import AutoregressiveMTPDraftModel


@dataclass
class ModelConfig(BaseModelConfig):
    text_config: TextConfig
    model_type: str = "glm_loop_mtp"
    block_size: int = 2
    tie_word_embeddings: bool = False

    def __post_init__(self):
        if isinstance(self.text_config, dict):
            self.text_config = TextConfig.from_dict(self.text_config)


class Model(AutoregressiveMTPDraftModel):
    supports_continuous_batching = False
    requires_full_prompt_hidden = True

    def __init__(self, config):
        super().__init__(config)
        c = config.text_config
        self.enorm = nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.hnorm = nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.eh_proj = nn.Linear(2 * c.hidden_size, c.hidden_size, bias=False)
        self.shared_head_norm = nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        # The predictor follows the physical coda, outside both loop visits.
        layer = replace(
            c,
            num_hidden_layers=c.num_hidden_layers + 1,
            loop_coda_layers=c.loop_coda_layers + 1,
            mlp_layer_types=[*c.mlp_layer_types, "sparse"],
            indexer_types=[*c.indexer_types, "full"],
        )
        self.mtp_block = DecoderLayer(layer, c.num_hidden_layers)
        self.rotary = RotaryEmbedding(c)

    def validate_target_compatibility(self, target_model):
        target = getattr(target_model, "language_model", target_model)
        if target.model_type not in ("glm_loop", "glm_loop_text") or (
            target.config.vocab_size != self.config.text_config.vocab_size
        ):
            raise ValueError("GLM-5.4 MTP requires a matching GLM loop target.")

    def make_cache(self):
        return [KVCache(), KVCache()]

    def set_shared_kv(self, shared_kv_states, kv_offset, **kwargs):
        super().set_shared_kv(shared_kv_states, kv_offset, **kwargs)
        if self._cache[0].offset == 0:
            self._prompt_positions = shared_kv_states.get("position_ids")

    def _forward_hidden(self, token_embed, hidden, tokens, cache):
        length = tokens.shape[1]
        positions = self._position_ids(length)
        positions = mx.broadcast_to(positions[None], (3, *tokens.shape))
        prompt = getattr(self, "_prompt_positions", None)
        if prompt is not None and not cache[0].offset:
            positions = prompt[..., -length:]
            self._next_position = positions[:, :, -1].max(axis=0) + 1 - length
            self._prompt_positions = None
        token_embed = mx.where(positions[0, ..., None] == 0, 0, token_embed)
        h = self.eh_proj(
            mx.concatenate([self.enorm(token_embed), self.hnorm(hidden)], axis=-1)
        )
        mask = create_attention_mask(h, cache[0], return_array=True)
        h, _, _ = self.mtp_block(
            h, self.rotary(positions, h.dtype), mask, None, cache, None
        )
        h = self.shared_head_norm(h)
        return h, h


class GlmLoopMTPSplitter(Glm5NextMTPSplitter):
    output_model_type = "glm_loop_mtp"
    draft_model_cls = Model

    def run_sanitize(self, tensors, text_config):
        pack_mxfp8(tensors)
        prepare_layer(tensors, TextConfig.from_dict(text_config), "mtp_block")
        return tensors

    def quantization_from_source(self, tensors, source_config):
        if any(
            k.endswith(".scales") and v.dtype == mx.uint8 for k, v in tensors.items()
        ):
            return dict(MLX_MXFP8_QUANTIZATION)
        return super().quantization_from_source(tensors, source_config)
