# WeMM-Omni Embedding

Native MLX support for [aiohow/WeMM-Embedding-Omni-9B-MLX](https://huggingface.co/aiohow/WeMM-Embedding-Omni-9B-MLX), a unified multimodal embedding model. A Qwen3.5 hybrid-attention text tower, a Qwen3-VL vision tower, and a Whisper audio encoder with a BERT-style Q-Former all project into one 4096-dimensional embedding space.

Each forward pass returns a normalized 4096-dimensional vector (`text_embeds`) for cosine similarity. The `<embedding>` token at the end of the prompt is the pooling position.

## Text, image, and audio retrieval

```python
import mlx.core as mx
from PIL import Image

from mlx_vlm import load
from mlx_vlm.utils import prepare_inputs

model, processor = load(
    "aiohow/WeMM-Embedding-Omni-9B-MLX", trust_remote_code=True
)

text_inputs = prepare_inputs(processor, prompts=["a photo of a cat"])
image_inputs = prepare_inputs(
    processor, images=[Image.open("cat.png")], prompts=["<image>"]
)
audio_inputs = prepare_inputs(
    processor, audio=["speech.wav"], prompts=["transcribe the speech"]
)

texts = model(**text_inputs)
images = model(**image_inputs)
audio = model(**audio_inputs)
mx.eval(texts, images, audio)
```

`processor.process()` is also usable directly for batched raw inputs:
`processor.process(["a photo of a cat"], images=[...], audio=[...])`.

Prompts are wrapped in the exported embedding template (one user turn, no
generation prompt, trailing `<embedding>`), so pass raw text; do not apply a
chat template yourself. Media markers are placed before the text and expanded
to per-patch placeholder tokens, matching the upstream processor.

## Notes

- Weight keys carry an upstream `model.language_model.` prefix from the
  export; `Model.sanitize()` remaps them at load time.
- The text and vision towers reuse `mlx_vlm.models.qwen3_5` (the vision
  tower is the Qwen3-VL-style ViT re-exported by that package); the audio
  tower and Q-Former live in `audio.py`.
- Video with an audio track is processed jointly (`use_audio_in_video`);
  silent video is not supported yet.
- Quantized variants: `-8bit` and `-6bit` repos carry the same architecture
  with 8-bit / 6-bit quantized weights.
