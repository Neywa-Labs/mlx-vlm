"""Torch-free Qwen4 tiktoken vocabulary loader for Transformers.

Adapted from Qwen4 (Apache-2.0), checkpoint revision 1818a053.
https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp
"""

from __future__ import annotations

import os
from pathlib import Path
from shutil import copyfile
from typing import cast

from tokenizers import AddedToken
from transformers.convert_slow_tokenizer import bytes_to_unicode
from transformers.tokenization_utils import PreTrainedTokenizer

from ...prompt_utils import PreparedChatPrompt
from .encoding_qwen4 import Qwen4ChatEncoder


class Qwen4Tokenizer(PreTrainedTokenizer):
    """Qwen3.8 BPE plus Qwen4's Python-rendered message encoding protocol."""

    vocab_files_names = {"vocab_file": "tiktoken.model"}
    model_input_names = ["input_ids", "attention_mask"]

    # 248044 base tokens + 276 special/reserved slots = config vocab_size.
    num_reserved_special_tokens = 276

    pat_str = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
        r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
        r"|\p{N}"
        r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    )

    def __init__(
        self,
        vocab_file: str,
        bos_token: str | AddedToken | None = None,
        eos_token: str | AddedToken | None = "<|im_end|>",
        unk_token: str | AddedToken | None = None,
        pad_token: str | AddedToken | None = "<|endoftext|>",
        additional_special_tokens: list[str] | None = None,
        added_tokens_decoder: dict | None = None,
        **kwargs,
    ):
        import tiktoken
        from tiktoken.load import load_tiktoken_bpe

        if not os.path.isfile(vocab_file):
            raise ValueError(f"missing vocabulary file: {vocab_file}")

        known_specials: dict[int, str] = {}
        for token_id, token in (added_tokens_decoder or {}).items():
            content = token.content if hasattr(token, "content") else str(token)
            known_specials[int(token_id)] = content

        self.vocab_file = vocab_file
        mergeable_ranks = load_tiktoken_bpe(vocab_file)
        self.num_base_tokens = len(mergeable_ranks)
        first_special = self.num_base_tokens
        final_vocab_size = first_special + self.num_reserved_special_tokens
        self.special_tokens: dict[str, int] = {
            known_specials.get(token_id, f"<|reserved_token_{token_id}|>"): token_id
            for token_id in range(first_special, final_vocab_size)
        }

        self.model = tiktoken.Encoding(
            name=Path(vocab_file).name,
            pat_str=kwargs.get("pretokenize_regex", self.pat_str),
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        self.n_words = self.model.n_vocab

        self.bos_id = (
            self.special_tokens.get(str(bos_token)) if bos_token is not None else None
        )
        self.eos_id = (
            self.special_tokens.get(str(eos_token)) if eos_token is not None else None
        )
        self.pad_id = (
            self.special_tokens.get(str(pad_token)) if pad_token is not None else None
        )
        self.unk_id = (
            self.special_tokens.get(str(unk_token)) if unk_token is not None else None
        )

        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {value: key for key, value in self.byte_encoder.items()}
        self.decoder: dict[int, str] = {}
        for token_id in range(self.n_words):
            raw = self.model.decode_single_token_bytes(token_id)
            self.decoder[token_id] = "".join(self.byte_encoder[byte] for byte in raw)
        self.encoder = {token: token_id for token_id, token in self.decoder.items()}

        super().__init__(
            bos_token=bos_token,
            eos_token=eos_token,
            unk_token=unk_token,
            pad_token=pad_token,
            additional_special_tokens=additional_special_tokens,
            added_tokens_decoder=added_tokens_decoder,
            **kwargs,
        )

    def _encode_text_piece(self, text: str, *, allow_special: bool) -> list[int]:
        if allow_special:
            return self.model.encode(text, allowed_special="all")
        else:
            return self.model.encode(text, disallowed_special=())

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        return self._encode_text_piece(text, allow_special=allow_special)

    def encode(
        self, text: str, allow_special_tokens: bool = True, **kwargs
    ) -> list[int]:
        if not kwargs:
            return self._encode_text_piece(text, allow_special=allow_special_tokens)
        if allow_special_tokens:
            return super().encode(text, **kwargs)

        # Encode literal text first; HF then handles padding, truncation and tensors.
        ids = self._encode_text_piece(text, allow_special=False)
        text_pair = kwargs.pop("text_pair", None)
        pair_ids = None
        if text_pair is not None:
            pair_ids = self._encode_text_piece(text_pair, allow_special=False)

        kwargs.setdefault("truncation", None)  # Match HF encode's default.
        return self.prepare_for_model(
            ids, pair_ids=pair_ids, prepend_batch_axis=True, **kwargs
        )["input_ids"]

    def decode(self, token_ids: int | list[int], **kwargs) -> str:
        if kwargs:
            return super().decode(token_ids, **kwargs)
        values = [token_ids] if isinstance(token_ids, int) else token_ids
        return self.model.decode(cast(list[int], values))

    @property
    def vocab_size(self) -> int:
        return self.n_words

    def get_vocab(self) -> dict[str, int]:
        return dict(self.encoder)

    def _tokenize(self, text: str, **kwargs) -> list[str]:
        return [
            self.decoder[token_id]
            for token_id in self._encode_text_piece(text, allow_special=True)
        ]

    def _convert_token_to_id(self, token: str) -> int | None:
        return self.encoder.get(token, self.unk_id)

    def _convert_id_to_token(self, index: int) -> str | None:
        return self.decoder.get(index)

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        text = "".join(tokens)
        return bytearray(self.byte_decoder[character] for character in text).decode(
            "utf-8", "replace"
        )

    @staticmethod
    def clean_up_tokenization(out_string: str) -> str:
        return out_string

    def save_vocabulary(
        self,
        save_directory: str,
        filename_prefix: str | None = None,
    ) -> tuple[str]:
        if not os.path.isdir(save_directory):
            raise ValueError(f"vocabulary path must be a directory: {save_directory}")
        filename = (f"{filename_prefix}-" if filename_prefix else "") + "tiktoken.model"
        destination = os.path.join(save_directory, filename)
        if os.path.abspath(self.vocab_file) != os.path.abspath(destination):
            copyfile(self.vocab_file, destination)
        return (destination,)

    def encode_chat(self, messages, tools=None, add_generation_prompt=False, **kwargs):
        encoder = Qwen4ChatEncoder()
        options = {
            k: kwargs[k]
            for k in ("enable_thinking", "reasoning_effort", "preserve_thinking")
            if k in kwargs
        }
        segments = encoder.encode(
            messages, tools, add_generation_prompt=add_generation_prompt, **options
        )
        return PreparedChatPrompt(
            tuple((s.text, s.allow_special) for s in segments), self.tokenize_segment
        )

    def pad_chat_ids(self, rows, options, *, batched=True):
        if options.get("truncation") and options.get("max_length") is not None:
            rows = [row[: options["max_length"]] for row in rows]
        inputs = self.pad(
            [{"input_ids": row} for row in rows],
            padding=options.get("padding", False),
            max_length=options.get("max_length") if options.get("padding") else None,
            padding_side=options.get("padding_side"),
            return_attention_mask=True,
            return_tensors=options.get("return_tensors"),
        )
        if not batched and options.get("return_tensors") is None:
            return {k: v[0] for k, v in inputs.items()}
        return inputs

    def apply_chat_template(self, conversation, *args, **kwargs):
        if (
            self.chat_template is not None
            or kwargs.get("chat_template") is not None
            or (args and isinstance(args[0], str))
        ):
            return super().apply_chat_template(conversation, *args, **kwargs)
        return self._apply_native_chat_template(conversation, *args, **kwargs)

    def _apply_native_chat_template(
        self,
        conversation,
        tools=None,
        add_generation_prompt=True,
        tokenize=False,
        return_dict=False,
        **kwargs,
    ):
        batched = bool(conversation and isinstance(conversation[0], (list, tuple)))
        messages = conversation if batched else [conversation]
        prompts = [
            self.encode_chat(row, tools, add_generation_prompt, **kwargs)
            for row in messages
        ]
        if not tokenize:
            return [p.text for p in prompts] if batched else prompts[0].text
        result = self.pad_chat_ids(
            [p.input_ids for p in prompts], kwargs, batched=batched or return_dict
        )
        return result if return_dict else result["input_ids"]
