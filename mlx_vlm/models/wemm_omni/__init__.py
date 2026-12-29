from ..base import install_auto_processor_patch
from .audio import WeMMAudioTower
from .config import AudioConfig, ModelConfig, QFormerConfig, TextConfig, VisionConfig
from .model import Model, pool_embedding, sanitize_wemm_key
from .processing_wemm_omni import WeMMOmniProcessor

install_auto_processor_patch("wemm_omni", WeMMOmniProcessor)

__all__ = [
    "AudioConfig",
    "Model",
    "ModelConfig",
    "QFormerConfig",
    "TextConfig",
    "VisionConfig",
    "WeMMAudioTower",
    "WeMMOmniProcessor",
    "pool_embedding",
    "sanitize_wemm_key",
]
