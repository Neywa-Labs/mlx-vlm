# Gemma-video-classifier-1 decisions on MLX

Checkpoint: [Z3NN001/Gemma-video-classifier-1-mlx-vlm](https://huggingface.co/Z3NN001/Gemma-video-classifier-1-mlx-vlm).

```python
from mlx_vlm import load, predict

model, processor = load("Z3NN001/Gemma-video-classifier-1-mlx-vlm")
result = predict(model, processor, None, {
    "kind": {"type": "choice", "criteria": ["a sport", "playing music", "cooking"]},
    "horse": {"type": "bool", "instructions": "a person riding a horse"},
}, videos=["clip.mp4"])
print(result["answers"]["kind"]["value"])

# The trained head: 735 actions from UCF101 and Kinetics-700
print(model.classify(processor, videos=["clip.mp4"], top_k=5))
```

From the command line:

```sh
python -m mlx_vlm decide --model Z3NN001/Gemma-video-classifier-1-mlx-vlm \
  --video clip.mp4 \
  --questions '{"horse":{"type":"bool","instructions":"a person riding a horse"}}'
```

The model is a bidirectional encoder, not a generator: EmbeddingGemma 2 (vision
and text, without its audio tower) with mean pooling, a linear head over 735
actions, and calibrated readouts. A video is read as four frames spread between
5% and 95% of its length. The clip is encoded once and shared by all questions.

- `choice` compares the clip with each option, or with its description when
  `criteria` is a mapping, and returns calibrated probabilities. The options are
  the whole question: `instructions` is not read. One option always wins, so add
  one for "none of these" if that can happen.
- `bool` returns the probability that the statement in `instructions` describes
  the clip. Write a statement ("a person riding a horse"), not a question.
  `noul` is an alias. `criteria` is not read.
- `score` is not supported.

`images` takes one image, or several as the frames of one clip in order, so
`/v1/decisions` can judge a video sent as frames. There is no text state: `state`
must be `None`.

On held-out clips the action head reaches 92.2% top-1 on UCF101 and 60.0% on
Kinetics-700.
