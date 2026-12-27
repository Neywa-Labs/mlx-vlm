"""Speech synthesis training on the speech recognition runtime.

The rows, per-utterance batching and next-token objective are the ones ASR
uses (``asr.runtime``); synthesis only adds ``flow`` for models that generate
continuous latents. Models carry the interface ``tts.models.normalize_model``
attaches.
"""

import mlx.core as mx

from mlx_vlm.trainer.asr.runtime import OBJECTIVES
from mlx_vlm.trainer.asr.runtime import make_task as speech_task
from mlx_vlm.trainer.losses.cross_entropy import codebook_cross_entropy


def flow_objective(model, example):
    """Velocity regression on latents, plus any stop or control token loss.

    ``forward_logits`` noises its own targets and returns ``(prediction,
    target)`` with a trailing feature axis, optionally followed by
    ``(logits, labels)`` for tokens trained with cross-entropy.
    """
    prediction, target, *tokens = model.forward_logits(**example)
    error = mx.square(prediction.astype(mx.float32) - target.astype(mx.float32))
    frames = mx.array(error[..., 0].size, dtype=mx.int32)
    loss = flow_loss = error.mean()
    metrics = {"weight": frames, "num_frames": frames, "flow_loss": flow_loss}
    if tokens:
        token_loss, values = codebook_cross_entropy(*tokens)
        loss = loss + token_loss
        metrics.update(token_loss=token_loss, token_accuracy=values["token_accuracy"])
    return loss, metrics


def make_task(model, args, processing_class=None, dataset_config=None):
    """Bind the model's own preprocessing to the objective it trains with."""
    objectives = {**OBJECTIVES, "flow": flow_objective}
    return speech_task(model, args, processing_class, dataset_config, objectives)
