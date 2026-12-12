# ACE Music V1 Flash

Native MLX inference for [ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)
on Apple silicon. A looped Qwen3.5 language model generates a plan, an optional ABC
score, and 25 music tokens per second. The diffusion model and spectral decoder
produce 48 kHz stereo audio. Lyrics are optional; an empty lyric produces an
instrumental.

## Install and download

From this checkout:

```sh
pip install -e '.[music]'
```

Loading downloads the native `lm/`, `dit/`, and `decoder/` components into the
Hugging Face cache (about 10.5 GB). A local snapshot directory can also be used.
The original BF16 checkpoint is supported directly, without running conversion or
executing remote Python code. The loader quantizes the LM and both DiT text
encoders to 8 bits in memory by default. The diffusion backbone stays in BF16 and
the audio decoder uses FP16. Use `--weight-bits 4` to reduce memory or
`--weight-bits 16` to keep the LM and text encoders in BF16.

To download separately, including the optional upstream draft weights:

```sh
hf download ACE-Music/ACE-Music-V1-Flash \
  --include 'config.json' 'LICENSE*' 'README.md' 'lm/*' 'dit/*' 'decoder/*' 'drafter/*'
```

## CLI

```sh
python -m mlx_vlm generate_audio \
  --model ACE-Music/ACE-Music-V1-Flash \
  --prompt "Warm acoustic guitar, brushed drums, and a gentle piano melody" \
  --duration 30 --seed 42 \
  --output outputs/acoustic.wav --verbose
```

The equivalent generic command is `python -m mlx_vlm generate --output-modality audio`.
The CLI recognizes the ACE Music checkpoint and routes it to the music pipeline;
existing omni-model speech generation continues to use the speech pipeline.
For the upstream decoder's recommended direct-convolution path, prefix the command
with `MLX_CONV_WINOGRAD=0`. Both the default convolution path and this path have been
exercised on an M3 Ultra.
Add `--lyrics-file lyrics.txt` (UTF-8) or `--lyrics "..."` for vocals. The planner
usually selects the vocal language; `--language en` overrides it. The optional
language identifier is used when the plan does not specify a language.

Additional controls:

- `--duration`: 1–600 seconds, default 30. This is a token ceiling; the model can
  finish sooner. Duration is rounded down to the 25 Hz music-token grid.
- `--steps`: AB3 solver intervals, default 15 (16 model evaluations).
- `--guidance`: diffusion guidance scale, default 1.0.
- `--loop-depth`: 1, 2, or 3 recurrent visits; default 2 from the checkpoint.
- `--generate-score`: generate an ABC score before the music tokens.
- `--score-file score.abc`: condition music on a supplied ABC score.
- `--metadata-output result.json`: save the plan, score, conditions, music tokens,
  seed, and elapsed generation time.
- `--output`: WAV or FLAC. WAV is written as 16-bit PCM, with clipping at full scale.

## Python

```python
from mlx_vlm.generate import (
    MusicGenerationRequest,
    generate_music,
    load_music_generation_model,
    stream_generate_music,
)

model = load_music_generation_model("ACE-Music/ACE-Music-V1-Flash", bits=8)
request = MusicGenerationRequest(
    prompt="A mellow jazz trio with upright bass, piano, and brushed drums",
    duration=30,
    seed=42,
)
result = generate_music(model, request, output_path="outputs/jazz.wav")
print(result.audio.shape, result.sample_rate, result.duration)
```

`result.audio` is an MLX float32 array shaped `[samples, 2]`, before file-output
clipping. For playback as windows become available:

```python
for chunk in stream_generate_music(model, request):
    # Each chunk follows the preceding chunk with no gaps or duplicate samples.
    print(chunk.start_sample, chunk.audio.shape, chunk.sample_rate)
```

Generation runs sequentially on one GPU. Music tokens are decoded autoregressively
with MLX-VLM’s shared generation loop and Flash's sampling recipe (count-based
repetition penalty, top-k followed by top-p with stable boundary ties). The first diffusion window contains up to 30.72
seconds; later windows overlap by 10.24 seconds, retaining a locked latent prefix
and crossfading decoded audio. The API supports one active request per model;
close the iterator to cancel generation before reusing the model.

The language model, text encoders, and DiT reuse MLX-VLM’s Qwen layers, recurrent
kernels, and caches. No `mlx-lm` dependency is required.

## Validation

Checked on an Apple M3 Ultra with MLX 0.32.5, using checkpoint
revision `5d871e92f030e22ff9f2f8b1c61c78ffc7de6549` and the upstream code revision
linked below:

- 8-bit LM logits matched upstream exactly over 15 aligned token positions at
  each of depths 1, 2, and 3, including chunked prefill and subsequent cached steps
  (0/45 argmax disagreements).
- BF16 DiT latents with 8-bit text encoders matched exactly for a 64-frame,
  fixed-noise, three-interval AB3 comparison at guidance 1.0.
- The FP16 decoder matched exactly for those latents (122,880 stereo samples),
  with `MLX_CONV_WINOGRAD=0`.
- The public CLI produced a 35-second 8-bit instrumental WAV across two diffusion
  windows, and an 8-second 4-bit FLAC using lyrics and a generated ABC score,
  with `mlx-lm` imports blocked in both runs.

These are component parity and execution checks; they do not establish perceptual
quality across prompts or identical sampled songs between different runtimes.

## Scope and implementation

This port includes the LM's orthogonal loop injection, independent caches for
logical layer visits, stage-specific vocabulary and repetition penalties, both
text encoders, the bidirectional DiT with its required six-layer refiner, AB3
sampling, and the chunked spectral decoder. The original weights remain unchanged.
Do not save the expanded LM parameter tree: it contains multiple paths to shared
physical layers.

DSpark acceleration, audio-cover encoding, and the upstream service/UI are not
integrated. The `drafter/` weights are optional and are not loaded by this API.
The standard text/VLM `load()` and `generate()` functions are not the music entry
points; use the audio-generation functions above.

The MLX inference components are adapted from the
[upstream implementation](https://github.com/ACE-Music/ACE-Music-V1-Flash/tree/54cc0996633b726a1d01c7cec9e05816ef9b758e)
under Apache-2.0; see [NOTICE](NOTICE) and [the code license](LICENSE-APACHE-2.0.txt).
The checkpoint carries the separate ACE Music V1 Flash Community License.
