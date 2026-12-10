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

    def make_cache(self):
        return self.language_model.make_cache()
