"""Nanbeige's shared-weight decoder passes using the common Llama blocks."""

import mlx.nn as nn

from ..base import create_attention_mask
from ..cache import KVCache
from ..llama.language import LanguageModel as LlamaLanguageModel
from ..llama.language import LlamaModel


class NanbeigeModel(LlamaModel):
    def __call__(
        self,
        inputs,
        cache=None,
        input_embeddings=None,
        capture_layer_ids=None,
        hidden_sink=None,
    ):
        h = self.embed_tokens(inputs) if input_embeddings is None else input_embeddings
        count = len(self.layers) * self.args.num_loops
        if cache is None:
            cache = [None] * count
        elif len(cache) != count:
            raise ValueError(
                f"Nanbeige requires {count} cache entries, got {len(cache)}"
            )

        capture = set(capture_layer_ids or [])
        for loop in range(self.args.num_loops):
            start = loop * len(self.layers)
            mask = create_attention_mask(h, cache[start])
            for index, layer in enumerate(self.layers, start):
                h = layer(h, mask, cache[index])
                if index in capture:
                    hidden_sink.append(h)
            if not self.args.skip_loop_final_norm:
                h = self.norm(h)

        return self.norm(h) if self.args.skip_loop_final_norm else h


class LanguageModel(LlamaLanguageModel):
    def __init__(self, args):
        nn.Module.__init__(self)
        self.args = self.config = args
        self.model_type = args.model_type
        self.model = NanbeigeModel(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    @property
    def layers(self):
        # Expose execution order without registering duplicate parameters.
        return self.model.layers * self.args.num_loops

    def make_cache(self):
        # Each visit needs its own history even though layer weights are shared.
        return [KVCache() for _ in self.layers]
