# Qwen4

Native MLX support for dense Qwen4 and Qwen4-MoE, including text, image, and
video inputs. The supported checkpoint types are `qwen4`, `qwen4_moe`,
`qwen4_text`, and `qwen4_moe_text`.

Both variants combine Gated DeltaNet, Qwen Sparse Attention (QSA), and gated
residual streams. Dense Qwen4 uses a standard gated MLP. Qwen4-MoE uses routed
and shared experts, with optional per-layer n-gram embeddings (PLE). The
implementation reuses the Qwen4-Exp attention, recurrent cache, residual,
and PLE components and the Qwen3-VL image/video processor.

Convert a compatible checkpoint directory, then run generation:

```bash
python -m mlx_vlm.convert \
  --hf-path /path/to/qwen4-checkpoint \
  --mlx-path ./qwen4-4bit -q --q-bits 4 --q-group-size 64

python -m mlx_vlm.generate --model ./qwen4-4bit \
  --prompt "Describe this image." --image image.jpg --max-tokens 128
```

For text-only checkpoints, omit `--image`. The usual Python `load` and
`generate` APIs work with the same converted directory. Original sharded and
Transformers runtime-format PLE checkpoints are both accepted.

Validation uses small randomly initialized Transformers checkpoints with
active sparse selection and PLE, including cached decoding, greedy token
agreement, image/video forwards, tied embeddings, and quantized reloads.
Released Qwen4 weights were not publicly available during this port, so
real-checkpoint output quality remains unverified.

The reference architecture is in the Apache-2.0-licensed
[Transformers Qwen4](https://github.com/huggingface/transformers/tree/main/src/transformers/models/qwen4)
and [Qwen4-MoE](https://github.com/huggingface/transformers/tree/main/src/transformers/models/qwen4_moe)
implementations.
