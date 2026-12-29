from dataclasses import dataclass, field
from typing import Dict, List

from ..embedding_gemma2.config import ModelConfig as EmbeddingGemma2Config


@dataclass
class ModelConfig(EmbeddingGemma2Config):
    model_type: str = "gemma_video_classifier"
    # One label per row of `action_head` and `action_text`.
    actions: List[str] = field(default_factory=list)
    num_frames: int = 4
    text_prompt: str = "task: classification | query: "
    # Softmax scale of written options and temperature of the trained action head.
    choice_scale: float = 92.5
    action_temperature: float = 0.6
    # Logistic calibration of `bool`: cosine, margin over the action bank, bias, and
    # the text cosine above which an action says the same as the statement.
    bool_calibration: Dict[str, float] = field(
        default_factory=lambda: {
            "cosine": 12.6982,
            "margin": 23.2837,
            "bias": -8.2074,
            "same_meaning": 0.85,
        }
    )
