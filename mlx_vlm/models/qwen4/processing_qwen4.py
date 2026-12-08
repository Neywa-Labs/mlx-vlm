from pathlib import Path

from transformers import PreTrainedTokenizerBase

from ..base import load_chat_template
from ..qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor


class Qwen4Processor(Qwen3VLProcessor):
    @property
    def supports_native_chat_template(self):
        # Checkpoint tokenizers can override HF's Jinja-only implementation.
        method = getattr(self.tokenizer, "apply_chat_template", None)
        return callable(method) and (
            getattr(method, "__func__", method)
            is not PreTrainedTokenizerBase.apply_chat_template
        )

    @property
    def tool_parser_type(self):
        # The native Python encoder uses Qwen's XML tool-call format. Jinja
        # templates continue to select their parser through the registry.
        if (
            self.chat_template is None
            and getattr(self.tokenizer, "chat_template", None) is None
            and self.supports_native_chat_template
        ):
            return "qwen3_coder"
        return None

    def apply_chat_template(
        self,
        conversation,
        chat_template=None,
        tokenize=False,
        add_generation_prompt=False,
        **kwargs,
    ):
        if chat_template is None and self.chat_template is None:
            chat_template = getattr(self.tokenizer, "chat_template", None)
        if (
            chat_template is not None
            or self.chat_template is not None
            or not self.supports_native_chat_template
        ):
            return super().apply_chat_template(
                conversation,
                chat_template=chat_template,
                tokenize=tokenize,
                add_generation_prompt=add_generation_prompt,
                **kwargs,
            )
        # Some converted checkpoints only ship the tokenizer's Python encoder,
        # without the tokenizer-compat Jinja template.
        if tokenize:
            conversations = (
                conversation
                if conversation and isinstance(conversation[0], (list, tuple))
                else [conversation]
            )
            for messages in conversations:
                for message in messages:
                    content = message.get("content")
                    if isinstance(content, list) and any(
                        isinstance(block, dict)
                        and block.get("type")
                        in (
                            "image",
                            "image_url",
                            "video",
                            "video_url",
                            "audio",
                            "audio_url",
                        )
                        and any(key != "type" for key in block)
                        for block in content
                    ):
                        raise ValueError(
                            "The native Qwen4 chat encoder does not preprocess media. "
                            "For images or videos, use tokenize=False, then "
                            "prepare_inputs to preprocess the media. "
                            "Audio preprocessing is not supported by this processor."
                        )
        return self.tokenizer.apply_chat_template(
            conversation,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        processor = super().from_pretrained(pretrained_model_name_or_path, **kwargs)
        if processor.chat_template is None:
            # Official Qwen4 checkpoints keep the Jinja template for string-based
            # generation in tokenizer-compat, beside the native chat encoder.
            load_chat_template(
                processor.tokenizer,
                Path(pretrained_model_name_or_path) / "tokenizer-compat",
            )
            processor.chat_template = processor.tokenizer.chat_template
        return processor
