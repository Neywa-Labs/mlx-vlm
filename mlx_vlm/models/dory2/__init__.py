from transformers import PreTrainedTokenizerFast

from ..base import install_auto_processor_patch
from .config import ModelConfig
from .dory2 import Model

# AutoConfig validation rejects Dory's standalone "mlp" layer type.
install_auto_processor_patch("dory2", PreTrainedTokenizerFast)

__all__ = ["Model", "ModelConfig"]
