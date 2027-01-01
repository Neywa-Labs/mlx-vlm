import mlx.nn as nn

from ..llama.llama import Model as LlamaModel
from .config import ModelConfig
from .language import LanguageModel


class Model(LlamaModel):
    def __init__(self, config: ModelConfig):
        nn.Module.__init__(self)
        self.config = config
        self.model_type = config.model_type
        self.language_model = LanguageModel(config)

    def __call__(self, input_ids, pixel_values=None, mask=None, cache=None, **kwargs):
        return self.language_model(input_ids, cache=cache, mask=mask, **kwargs)

    def make_cache(self):
        return self.language_model.make_cache()

    @staticmethod
    def quant_predicate(path, module):
        # Keep the loop controller, state interpolation and GDP gates in full precision.
        return path.endswith(("embed_tokens", "lm_head")) or (
            ".mixer." in path and not path.endswith((".a_proj", ".b_proj", ".z_proj"))
        )
