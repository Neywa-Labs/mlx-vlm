# Qwen4 chat processing

The native Qwen4 processor loads the checkpoint's `tiktoken.model` and tokenizer configuration locally. The CLI and server preserve the token boundaries between chat delimiters, message text and tool arguments. For images and videos, the processor expands each placeholder using the grid produced during preprocessing.

From Python, call `processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="mlx")` to get model-ready inputs. With `return_dict=False`, the IDs contain one placeholder per visual and can be passed to `processor(input_ids=ids, images=..., videos=...)`. A root or explicitly selected Jinja template takes precedence. The `tokenizer-compat` subdirectory supplies a template for checkpoints that use a conventional Transformers tokenizer.

The chat encoder and tokenizer adapt the [Qwen4 checkpoint implementation](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/tree/1818a053e7a73515b84be7661dd628c4db7e375f), distributed under the [Apache License 2.0](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/LICENSE).

The offline chat tests verify rendered prompts against that checkpoint. Set `QWEN4_PROCESSOR_SNAPSHOT` to a local copy of the pinned tokenizer and processor files when running `pytest mlx_vlm/tests/test_qwen4_chat.py` to check its exact token IDs as well. Model weights are optional for these tests.
