from ..base import install_auto_processor_patch
from ..glm5_next.processing import Glm5NextImageProcessor as ImageProcessor
from ..glm5_next.processing import Glm5NextProcessor
from .config import ModelConfig, TextConfig, VisionConfig
from .glm_loop import Model, VisionModel
from .language import LanguageModel

install_auto_processor_patch("glm_loop", Glm5NextProcessor)

__all__ = [
    "ImageProcessor",
    "LanguageModel",
    "Model",
    "ModelConfig",
    "TextConfig",
    "VisionConfig",
    "VisionModel",
]
