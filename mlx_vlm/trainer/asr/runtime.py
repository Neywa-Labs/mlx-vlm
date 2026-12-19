"""Speech training over the shared engine (recognition here, synthesis in tts).

Models carry the interface ``asr.models.normalize_model`` attaches:
``prepare_example(audio, text, language)``, ``forward_logits(**inputs)`` and
``training_objective`` ("sft" or "ctc"). Each utterance runs through the model
alone, so batches do not introduce extra audio padding.
"""

import hashlib
import tempfile
from collections.abc import Mapping
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from mlx_vlm.trainer.common.task import TrainingTask
from mlx_vlm.trainer.common.utils import (
    enable_model_gradient_checkpointing,
    iterate_batch_indices,
    save_trainable_weights,
)
from mlx_vlm.trainer.datasets.loading import CacheDataset
from mlx_vlm.trainer.losses.cross_entropy import codebook_cross_entropy
from mlx_vlm.trainer.losses.ctc import ctc_loss
from mlx_vlm.trainer.vlm.cross_entropy.runtime import _logits_from_output


def _arrays(example) -> dict:
    return {
        key: value if isinstance(value, mx.array) else mx.array(value)
        for key, value in example.items()
    }


def audio_file(record: Mapping) -> str:
    """Return a local file for an undecoded Hugging Face ``Audio`` record."""
    path = record.get("path")
    if path and Path(path).is_file():
        return path
    if record.get("bytes") is None:
        raise ValueError("Audio records need a local path or bytes.")
    digest = hashlib.sha1(record["bytes"]).hexdigest()
    target = Path(tempfile.gettempdir(), "mlx_vlm_asr", digest)
    target = target.with_suffix(Path(path or "").suffix or ".wav")
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(record["bytes"])
    return str(target)


class ASRDataset:
    """Rows ``{"audio": path, "text": str}`` with an optional ``language``.

    Relative audio paths resolve against the folder the split was loaded from.
    A Hugging Face ``Audio`` column is read as files, so each model's loader
    resamples them; decoded arrays would keep the dataset's sample rate.
    """

    def __init__(self, rows, model, language: str = "en"):
        if type(getattr(rows, "features", {}).get("audio")).__name__ == "Audio":
            from datasets import Audio

            rows = rows.cast_column("audio", Audio(decode=False))
        self.rows, self.model, self.language = rows, model, language
        self.base_path = getattr(rows, "base_path", None)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        audio = row["audio"]
        if isinstance(audio, Mapping):
            audio = audio_file(audio)
        elif self.base_path is not None and isinstance(audio, str):
            audio = str(Path(self.base_path) / audio)
        language = row.get("language") or self.language
        example = _arrays(self.model.prepare_example(audio, row["text"], language))
        mx.eval(example)
        return example

    def __len__(self) -> int:
        return len(self.rows)


def iterate_examples(
    dataset, train=False, seed=None, *, batch_size: int, preprocess=None
):
    """Yield lists of single examples, sharded across ranks."""
    world = mx.distributed.init()
    for indices in iterate_batch_indices(
        len(dataset),
        batch_size,
        # Utterances are never padded together, so grouping by length buys nothing.
        length_key=lambda index: 0,
        train=train,
        rank=world.rank(),
        world_size=world.size(),
        seed=seed,
    ):
        batch = [_arrays(dataset[index]) for index in indices]
        if train and preprocess is not None:
            batch = [preprocess(example) for example in batch]
        yield batch


def sft_objective(model, example, *, loss_fn=codebook_cross_entropy):
    """Next-token cross-entropy; prompts and audio placeholders are never targets.

    ``forward_logits`` sees the whole sequence and its logits at t score token
    t + 1. Tokens may be frames of K codebooks (ids [T, K], logits
    [1, T, K, V] or one [1, T, V_k] per codebook). A model that aligns its own
    targets, such as masked prediction, returns ``(logits, labels)``.
    """
    ids = example["input_ids"][None]
    inputs = {
        k: v for k, v in example.items() if k not in ("input_ids", "completion_mask")
    }
    output = model.forward_logits(input_ids=ids, **inputs)
    if isinstance(output, tuple):
        logits, labels = output
    else:
        mask = example["completion_mask"][None].astype(mx.bool_)
        mask = mask.reshape(mask.shape + (1,) * (ids.ndim - mask.ndim))
        labels = mx.where(mask, ids, -100)[:, 1:]
        logits = (
            [head[:, :-1] for head in output]
            if isinstance(output, list)
            else _logits_from_output(output)[:, :-1]
        )
    if isinstance(logits, list):
        return loss_fn([head.astype(mx.float32) for head in logits], labels)
    return loss_fn(logits.astype(mx.float32), labels)


def ctc_objective(model, example):
    """CTC between the model's frame logits and the transcript labels."""
    inputs = {key: value for key, value in example.items() if key != "labels"}
    logits = _logits_from_output(model.forward_logits(**inputs))
    return ctc_loss(logits, example["labels"][None], blank_id=model.blank_id)


def per_example(loss, frozen_norms=()):
    """Average a single-utterance loss over a batch; counts add, rates are weighted."""

    def batched(model, batch):
        # The engine calls model.train() at startup and after validation.
        # Frozen BatchNorm statistics are not part of adapter checkpoints.
        for norm in frozen_norms:
            norm.eval()
        total, weight, metrics = 0.0, 0.0, {}
        for example in batch:
            value, values = loss(model, example)
            share = values["weight"].astype(mx.float32)
            total, weight = total + value * share, weight + share
            for key, item in values.items():
                summed = key == "weight" or key.startswith("num_")
                metrics[key] = metrics.get(key, 0) + (item if summed else item * share)
        for key in metrics:
            if key != "weight" and not key.startswith("num_"):
                metrics[key] = metrics[key] / mx.maximum(weight, 1)
        return total / mx.maximum(weight, 1), metrics

    return batched


OBJECTIVES = {"sft": sft_objective, "ctc": ctc_objective}


def make_task(
    model, args, processing_class=None, dataset_config=None, objectives=OBJECTIVES
):
    """Bind the model's own preprocessing to the objective it trains with."""
    language = getattr(dataset_config, "language", None) or "en"
    loss = objectives[model.training_objective]
    frozen_norms = [
        layer
        for layer in model.modules()
        if isinstance(layer, nn.BatchNorm) and not layer.trainable_parameters()
    ]
    family = getattr(model, "_asr_family", None)
    preprocess = None
    if args.compile and hasattr(family, "compiled_preprocessor"):
        preprocess = family.compiled_preprocessor(model)

    def sft_value_and_grad(model, compiled):
        # Some mlx-audio encoders read lengths or offsets on the host.
        # Trace the tensor loss separately and still differentiate the
        # entire forward pass, including a trainable audio encoder.
        loss_fn = codebook_cross_entropy
        loss_fn = mx.compile(loss_fn) if compiled else loss_fn
        objective = partial(sft_objective, loss_fn=loss_fn)
        return nn.value_and_grad(model, per_example(objective, frozen_norms))

    return TrainingTask(
        loss=per_example(loss, frozen_norms),
        value_and_grad_factory=(
            sft_value_and_grad
            if preprocess is None and getattr(family, "compile_loss_only", False)
            else None
        ),
        batches=partial(
            iterate_examples, batch_size=args.batch_size, preprocess=preprocess
        ),
        prepare_dataset=lambda rows: CacheDataset(
            ASRDataset(rows, model, language), max_size=args.cache_size, process=False
        ),
        checkpoint=enable_model_gradient_checkpointing,
        save_weights=save_trainable_weights,
        unit="tokens",
    )
