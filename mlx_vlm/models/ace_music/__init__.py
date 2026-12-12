"""Native MLX text-to-music generation with ACE Music V1 Flash."""

from .config import MODEL_ID, LoopConfig
from .pipeline import Model

__all__ = ["MODEL_ID", "LoopConfig", "Model"]
