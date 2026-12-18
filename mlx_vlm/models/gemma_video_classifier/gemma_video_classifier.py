from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..base import install_auto_processor_patch
from ..embedding_gemma2 import EmbeddingGemma2Processor
from ..embedding_gemma2 import Model as EmbeddingGemma2
from ..pooling import normalize_embeddings


def sample_frames(path, count):
    """Read `count` frames spread between 5% and 95% of a video, as in training."""
    import cv2
    from PIL import Image

    capture = cv2.VideoCapture(str(path))
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        last = max(total * 0.95 - 1, 0)
        frames = []
        for index in np.linspace(total * 0.05, last, count).round().astype(int):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            if ok:
                frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    finally:
        capture.release()
    if not frames:
        raise ValueError(f"Could not read any frame from {path}")
    return frames


class Model(EmbeddingGemma2):
    decision_types = ("choice", "bool", "noul")
    decision_media = ("images", "videos")

    def __init__(self, config):
        super().__init__(config)
        width = config.text_config.embedding_dim
        self.action_head = nn.Linear(width, len(config.actions))
        self.action_text = mx.zeros((len(config.actions), width))

    def embed_media(self, processor, images=None, videos=None):
        """Embed one clip. Several images are read as its frames, in order."""
        from PIL import Image

        from ...utils import load_image

        if images is not None and videos is not None:
            raise ValueError("Pass either images or videos, not both")
        if videos is not None:
            if isinstance(videos, (list, tuple)) and videos:
                # A list of frames is one clip; otherwise it lists videos.
                if not isinstance(videos[0], Image.Image):
                    if len(videos) != 1:
                        raise ValueError("Decisions read one video at a time")
                    videos = videos[0]
            if isinstance(videos, (str, Path)):
                videos = sample_frames(videos, self.config.num_frames)
            frames = videos
        else:
            frames = images if isinstance(images, (list, tuple)) else [images]
            frames = [
                frame if isinstance(frame, Image.Image) else load_image(frame)
                for frame in frames
                if frame is not None
            ]
        if not len(frames):
            raise ValueError("This model needs images or a video")
        if len(frames) == 1:
            inputs = processor(images=[frames[0]], return_tensors="mlx")
        else:
            clip = np.stack([np.asarray(frame.convert("RGB")) for frame in frames])
            inputs = processor(
                videos=[clip], do_sample_frames=False, return_tensors="mlx"
            )
        embedding = self(**inputs).text_embeds[0].astype(mx.float32)
        return embedding, int(inputs["input_ids"].size)

    def embed_text(self, processor, phrases):
        inputs = processor.tokenizer(
            [self.config.text_prompt + phrase for phrase in phrases],
            padding=True,
            return_tensors="np",
        )
        output = self(mx.array(inputs["input_ids"]), mx.array(inputs["attention_mask"]))
        return output.text_embeds.astype(mx.float32), int(
            inputs["attention_mask"].sum()
        )

    def classify(self, processor, images=None, videos=None, top_k=5):
        """Most likely actions of the trained head, as (label, probability) pairs."""
        embedding, _ = self.embed_media(processor, images, videos)
        logits = self.action_head(embedding) / self.config.action_temperature
        scores = np.array(mx.softmax(logits.astype(mx.float32)))
        order = np.argsort(-scores)[:top_k]
        return [(self.config.actions[i], round(float(scores[i]), 4)) for i in order]

    def _choice(self, processor, embedding, criteria):
        if not isinstance(criteria, dict):
            criteria = dict.fromkeys(criteria)
        options, tokens = self.embed_text(
            processor, [text or label for label, text in criteria.items()]
        )
        scores = mx.softmax(options @ embedding * self.config.choice_scale).tolist()
        labels = list(criteria)
        return {
            "type": "choice",
            "value": labels[int(np.argmax(scores))],
            "probabilities": {l: round(p, 4) for l, p in zip(labels, scores)},
            "metadata": {},
        }, tokens

    def _bool(self, processor, embedding, statement):
        if not isinstance(statement, str) or not statement:
            raise ValueError("bool needs the statement to check in instructions")
        text, tokens = self.embed_text(processor, [statement])
        bank = normalize_embeddings(self.action_text.astype(mx.float32))
        calibration = self.config.bool_calibration
        cosine = text[0] @ embedding
        # Compare with the other actions, not with those that say the same.
        same = bank @ text[0] > calibration["same_meaning"]
        rival = mx.where(same, -mx.inf, bank @ embedding).max()
        margin = mx.where(mx.isinf(rival), 0.0, cosine - rival)
        probability = mx.sigmoid(
            calibration["cosine"] * cosine
            + calibration["margin"] * margin
            + calibration["bias"]
        ).item()
        return {
            "type": "bool",
            "value": probability >= 0.5,
            "probability": round(probability, 4),
            "metadata": {},
        }, tokens

    def predict(self, processor, state, questions, images=None, videos=None):
        if state is not None:
            raise ValueError("This model reads images or a video, not a text state")
        embedding, tokens = self.embed_media(processor, images, videos)
        answers = {}
        for name, question in questions.items():
            if question["type"] == "choice":
                answer, used = self._choice(processor, embedding, question["criteria"])
            else:
                answer, used = self._bool(
                    processor, embedding, question.get("instructions")
                )
            answers[name] = answer
            tokens += used
        return {
            "model": "gemma_video_classifier",
            "answers": answers,
            "usage": {"input_tokens": tokens, "output_tokens": 0},
        }


install_auto_processor_patch("gemma_video_classifier", EmbeddingGemma2Processor)
