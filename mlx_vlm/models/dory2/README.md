# NVIDIA Nemotron Labs Dory 2.0 4B

[Dory 2.0](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16)
is an English text model with 14 input layers, 24 shared layers and 14 output
layers. The shared block runs four times by default. Each pass has its own
convolution, Gated DeltaProduct and attention history.

## Generate from the original checkpoint

```python
from mlx_vlm import generate, load

model, tokenizer = load("nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16")
prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": "What is 7 + 5? Answer with the number only."}],
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
print(generate(model, tokenizer, prompt, max_tokens=20, temperature=0).text)
```

Set `model.config.n_recurrent_loops` to an integer from 1 to 4 before
generation. Start with a fresh cache when changing the loop count. The
implementation supports per-loop caching. Last-loop KV sharing and
self-speculative decoding are unavailable.

## Convert to MLX

```sh
python -m mlx_vlm convert --hf-path nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 \
    --mlx-path ./dory2-4bit --dtype bfloat16 -q --q-bits 4 --q-group-size 64
```

Load the result with `load("./dory2-4bit")`. Quantization covers the
embeddings, language head, attention projections and
feed-forward matrices. Loop conditioning, adapters, state updates, Gated
DeltaProduct gates, convolution and normalization stay in the source precision.

The [preconverted checkpoints](https://huggingface.co/collections/nativ-community/nvidia-nemotron-labs-dory-20-4b-6b2be0360a494d177565c216)
include a standalone implementation for older MLX-VLM releases. To use the
native model, download a local copy and remove the `model_file` entry from
its `config.json`. Leaving that entry in place requires `trust_remote_code=True`
and runs the bundled `dory2.py`.

The original weights and tokenizer use [OpenMDW 1.1](https://openmdw.ai/license/1-1/).
