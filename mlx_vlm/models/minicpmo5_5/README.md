# MiniCPM-o 5.5

[openbmb/MiniCPM-o-5_5](https://huggingface.co/openbmb/MiniCPM-o-5_5) takes text, images and audio, and answers with text or speech. The language model is
a 35B mixture of experts with 3B active (Qwen3.5-MoE family). Vision is that of MiniCPM-V 4.7; audio and speech come from MiniCPM-o 4.5.

The processor is ported in-tree, so `--trust-remote-code` is not required.

This port works one turn at a time. The live two-way mode of the original (listening while it speaks, tool calls during speech) is not included.

## Convert

```sh
mlx_vlm.convert --hf-path openbmb/MiniCPM-o-5_5 --mlx-path MiniCPM-o-5_5-4bit -q --q-bits 4
```

## Images and audio

```sh
mlx_vlm.generate --model MiniCPM-o-5_5-4bit --image photo.jpg --prompt "What is in this picture?" --max-tokens 200
mlx_vlm.generate --model MiniCPM-o-5_5-4bit --audio question.wav --prompt "Write down exactly what is said." --max-tokens 200
```

## Speech output

Needs `mlx-audio>=0.4.8`. The reference recording sets the voice.

```python
from mlx_vlm import load
from mlx_vlm.generate import generate_audio
from mlx_vlm.prompt_utils import apply_chat_template

model, processor = load("MiniCPM-o-5_5-4bit")
prompt = apply_chat_template(processor, model.config, "In one sentence: why do cats purr?", use_tts_template=True)
result = generate_audio(model, processor, prompt, ref_audio_path="voice.wav", output_audio_path="answer.wav", max_tokens=200)
print(result.text)
```
