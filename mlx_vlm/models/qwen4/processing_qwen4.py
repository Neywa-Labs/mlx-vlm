from pathlib import Path

from ..base import load_chat_template
from ..qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor

# Marks checkpoints rendered by the tokenizer's Python chat encoder.
_NATIVE_CHAT_TEMPLATE = "<qwen4-native-python-chat-renderer>"


class Qwen4Processor(Qwen3VLProcessor):
    @property
    def tool_parser_type(self):
        # The native encoder emits <function=...><parameter=...> tool calls.
        return "qwen3_coder" if self.chat_template == _NATIVE_CHAT_TEMPLATE else None

    def apply_chat_template(self, conversation, *args, **kwargs):
        if self.chat_template != _NATIVE_CHAT_TEMPLATE:
            return super().apply_chat_template(conversation, *args, **kwargs)
        kwargs.pop("chat_template", None)
        return self.tokenizer.apply_chat_template(conversation, *args, **kwargs)

    def save_pretrained(self, *args, **kwargs):
        if self.chat_template != _NATIVE_CHAT_TEMPLATE:
            return super().save_pretrained(*args, **kwargs)
        self.chat_template = None
        try:
            return super().save_pretrained(*args, **kwargs)
        finally:
            self.chat_template = _NATIVE_CHAT_TEMPLATE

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
        if processor.chat_template is None:
            # Conversions without tokenizer-compat only ship the native encoder.
            processor.chat_template = _NATIVE_CHAT_TEMPLATE
        return processor
