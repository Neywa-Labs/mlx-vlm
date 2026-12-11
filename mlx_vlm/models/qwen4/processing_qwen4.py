from copy import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from transformers.feature_extraction_utils import BatchFeature
from transformers.models.auto.tokenization_auto import get_tokenizer_config

from ..base import load_chat_template, to_mlx
from ..qwen3_vl.processing_qwen3_vl import (
    Qwen3VLProcessor,
    _flatten_images,
    _video_group_timestamps,
)
from .encoding_qwen4 import Qwen4ChatEncoder
from .tokenization_qwen4 import Qwen4Tokenizer


class Qwen4Processor(Qwen3VLProcessor):
    """Prepare native Qwen4 chat IDs and their matching visual features."""

    @classmethod
    def _load_tokenizer(cls, path, **kwargs):
        config = get_tokenizer_config(path, **kwargs)
        if config.get("tokenizer_class") == "Qwen4Tokenizer":
            return Qwen4Tokenizer.from_pretrained(path, **kwargs)
        return super()._load_tokenizer(path, **kwargs)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        # Resolve config, ranks and templates at one revision for Hub callers.
        # The vision components read their configuration from this same directory.
        subfolder = kwargs.pop("subfolder", "") or ""
        if not Path(pretrained_model_name_or_path).is_dir():
            from huggingface_hub import snapshot_download

            prefix = f"{subfolder}/" if subfolder else ""
            patterns = ["*.json", "*.model", "*.jinja", "*.txt"]
            if kwargs.get("trust_remote_code"):
                patterns.append("*.py")
            snapshot = snapshot_download(
                str(pretrained_model_name_or_path),
                allow_patterns=[prefix + pattern for pattern in patterns],
                **{
                    key: kwargs[key]
                    for key in (
                        "revision",
                        "cache_dir",
                        "local_files_only",
                        "force_download",
                        "token",
                    )
                    if key in kwargs
                },
            )
            pretrained_model_name_or_path = snapshot
        pretrained_model_name_or_path = Path(pretrained_model_name_or_path) / subfolder
        processor = super().from_pretrained(pretrained_model_name_or_path, **kwargs)
        if processor.chat_template is None and not isinstance(
            processor.tokenizer, Qwen4Tokenizer
        ):
            load_chat_template(
                processor.tokenizer,
                Path(pretrained_model_name_or_path) / "tokenizer-compat",
            )
            processor.chat_template = processor.tokenizer.chat_template
        return processor

    @property
    def uses_native_chat_encoder(self):
        return (
            isinstance(self.tokenizer, Qwen4Tokenizer)
            and self.chat_template is None
            and self.tokenizer.chat_template is None
        )

    @property
    def model_input_names(self):
        return list(
            dict.fromkeys(
                super().model_input_names
                + getattr(self.video_processor, "model_input_names", [])
            )
        )

    @property
    def tool_parser_type(self):
        return "qwen3_coder" if self.uses_native_chat_encoder else None

    def chat_messages(self, prompt, num_images, num_audios, videos):
        """Preserve content blocks and attach any separately supplied CLI media."""
        items = prompt if isinstance(prompt, list) else [prompt]
        messages = []
        for item in items:
            if isinstance(item, str):
                messages.append({"role": "user", "content": item})
            elif isinstance(item, dict):
                messages.append(dict(item))
            else:
                messages.append({"role": item.role, "content": item.content})
        # The server can supply media separately from normalized content blocks.
        counts = {
            "image": num_images,
            "audio": num_audios,
            "video": len(self._video_batch(videos)) if videos is not None else 0,
        }
        aliases = {
            "input_image": "image",
            "input_video": "video",
            "input_audio": "audio",
            "input_text": "text",
            "output_text": "text",
        }
        for m in messages:
            if not isinstance(m.get("content"), list):
                continue
            parts = []
            for part in m["content"]:
                if isinstance(part, dict):
                    kind = part.get("type")
                    if kind in aliases:
                        kind = aliases[kind]
                        part = {**part, "type": kind}
                    media = kind.removesuffix("_url") if isinstance(kind, str) else kind
                    if media in counts:
                        counts[media] -= 1
                parts.append(part)
            m["content"] = parts
        last_user = next((m for m in reversed(messages) if m["role"] == "user"), None)
        if last_user is not None and any(n > 0 for n in counts.values()):
            content = last_user.get("content", "")
            if not isinstance(content, list):
                content = [{"type": "text", "text": content}]
            last_user["content"] = [
                {"type": kind} for kind, count in counts.items() for _ in range(count)
            ] + content
        return messages

    def apply_chat_template(self, conversation, chat_template=None, *args, **kwargs):
        if chat_template is not None or not self.uses_native_chat_encoder:
            if self.chat_template is None and self.tokenizer.chat_template is not None:
                tools = args[0] if args else kwargs.get("tools")
                chat_template = self.tokenizer.get_chat_template(chat_template, tools)
            return super().apply_chat_template(
                conversation, chat_template, *args, **kwargs
            )
        return self._apply_native_chat_template(conversation, *args, **kwargs)

    def _apply_native_chat_template(
        self,
        conversation,
        tools=None,
        documents=None,
        add_generation_prompt=False,
        continue_final_message=False,
        return_assistant_tokens_mask=False,
        tokenize=False,
        return_tensors=None,
        return_dict=False,
        load_audio_from_video=False,
        processor_kwargs=None,
        **kwargs,
    ):
        if continue_final_message or return_assistant_tokens_mask:
            raise NotImplementedError(
                "Native Qwen4 chat does not support continue_final_message or return_assistant_tokens_mask."
            )
        batched = bool(conversation and isinstance(conversation[0], (list, tuple)))
        conversations = conversation if batched else [conversation]
        prompts = [
            self.tokenizer.encode_chat(messages, tools, add_generation_prompt, **kwargs)
            for messages in conversations
        ]
        if not tokenize:
            return [p.text for p in prompts] if batched else prompts[0].text

        options = {**kwargs, **(processor_kwargs or {})}
        if not return_dict:
            return self.tokenizer.pad_chat_ids(
                [p.input_ids for p in prompts],
                {
                    **options,
                    **options.get("text_kwargs", {}),
                    "return_tensors": return_tensors,
                },
                batched=batched,
            )["input_ids"]

        images, videos = [], []
        for messages in conversations:
            imgs, vids = self.collect_visuals(
                messages, preserve_thinking=kwargs.get("preserve_thinking", True)
            )
            images.extend(imgs)
            videos.extend(vids)

        for key in (
            "tools",
            "enable_thinking",
            "reasoning_effort",
            "preserve_thinking",
            "processor_kwargs",
            "return_dict",
        ):
            options.pop(key, None)
        images = options.pop("images", images)
        videos = options.pop("videos", videos)
        options.setdefault("padding_side", self.tokenizer.padding_side)
        options.setdefault("padding", False)
        options.setdefault("return_metadata", True)
        return self.prepare_encoded_inputs(
            [p.input_ids for p in prompts],
            images,
            videos,
            return_tensors=return_tensors,
            **options,
        )

    def normalize_messages(self, conversation, *, preserve_thinking=True):
        return Qwen4ChatEncoder().normalize_messages(
            conversation, preserve_thinking=preserve_thinking
        )

    def collect_visuals(self, conversation, *, preserve_thinking=True):
        # Match the encoder's ordering of tool results when collecting payloads.
        images, videos = [], []
        for msg in self.normalize_messages(
            conversation, preserve_thinking=preserve_thinking
        ):
            if not isinstance(msg.get("content"), list):
                continue
            for part in msg["content"]:
                if not isinstance(part, dict):
                    continue
                kind = part.get("type")
                if kind in ("audio", "audio_url"):
                    raise ValueError("Qwen4 audio preprocessing is unsupported.")
                if kind not in ("image", "image_url", "video", "video_url"):
                    continue
                is_image = kind in ("image", "image_url")
                keys = (
                    ("image", "image_url", "url", "path", "base64")
                    if is_image
                    else ("video", "video_url", "url", "path")
                )
                value = next((part[k] for k in keys if k in part), None)
                if isinstance(value, dict):
                    value = value.get("url")
                if value is not None:
                    if (
                        isinstance(value, str)
                        and value == part.get("base64")
                        and not value.startswith("data:")
                    ):
                        value = "data:image/png;base64," + value
                    (images if is_image else videos).append(value)
        return images, videos

    def __call__(
        self,
        images=None,
        text=None,
        videos=None,
        fps=None,
        video_metadata=None,
        *,
        input_ids=None,
        **kwargs,
    ):
        if input_ids is None and self.uses_native_chat_encoder:
            if text is None:
                raise ValueError("Qwen4 requires text or input_ids.")
            texts = text if isinstance(text, (list, tuple)) else [text]
            input_ids = [self.tokenizer.encode(item) for item in texts]
        if input_ids is None:
            return super().__call__(
                images=images,
                text=text,
                videos=videos,
                fps=fps,
                video_metadata=video_metadata,
                **kwargs,
            )
        rows = input_ids.tolist() if hasattr(input_ids, "tolist") else input_ids
        if rows and isinstance(rows[0], int):
            rows = [rows]
        kwargs.setdefault("return_tensors", None)
        return self.prepare_encoded_inputs(
            rows, images, videos, fps=fps, video_metadata=video_metadata, **kwargs
        )

    @staticmethod
    def _vision_component(component, options):
        # The shared NumPy processors keep these settings on the instance.
        # Per-request overrides must be isolated across server workers.
        settings = {
            key: options[key]
            for key in (
                "do_resize",
                "do_rescale",
                "rescale_factor",
                "do_normalize",
                "image_mean",
                "image_std",
                "do_convert_rgb",
                "min_pixels",
                "max_pixels",
            )
            if key in options
        }
        size = options.get("size") or {}
        for key, bound in (
            ("shortest_edge", "min_pixels"),
            ("longest_edge", "max_pixels"),
        ):
            if key in size:
                settings.setdefault(bound, size[key])
        if settings:
            component = copy(component)
            for key, value in settings.items():
                setattr(component, key, value)
        return component

    def _video_batch(self, group):
        if getattr(group, "ndim", None) == 5:
            return list(group)
        if not isinstance(group, (list, tuple)):
            return [group]
        if group and self.video_processor._is_video_frame(group[0]):
            return [list(group)]
        return [video for item in group for video in self._video_batch(item)]

    def _prepare_videos(self, videos, metadata, fps, options):
        from ...utils import VideoMetadata, VideoSampling, load_video

        videos = self._video_batch(videos)
        if metadata is not None and len(metadata) != len(videos):
            raise ValueError("Supply one video_metadata entry per video.")
        if isinstance(fps, (list, tuple)) and len(fps) != len(videos):
            raise ValueError("Supply one fps value per video.")

        nframes = options.get("nframes")
        if options.get("num_frames") is not None:
            if fps is not None or nframes is not None:
                raise ValueError("Specify only one of num_frames, nframes or fps.")
            nframes = options["num_frames"]
        minimum = options.get("min_frames") or self.video_processor.min_frames
        maximum = options.get("max_frames") or self.video_processor.max_frames

        def sample_indices(source, fps, max_frames):
            total = source.total_num_frames
            if not options.get("do_sample_frames", True):
                return np.arange(total)
            target = nframes or min(
                max(int(total * fps / source.fps), minimum), max_frames, total
            )
            if target < 1:
                raise ValueError("A Qwen4 video must contain at least one frame.")
            return np.linspace(0, total - 1, target).round().astype(int)

        arrays, sampled_metadata = [], []
        for i, video in enumerate(videos):
            rate = (
                fps[i] if isinstance(fps, (tuple, list)) else fps
            ) or self.video_processor.fps
            if isinstance(video, (str, Path)):
                frames, info = load_video(
                    str(video),
                    VideoSampling(fps=rate, max_frames=maximum),
                    frame_sampler=sample_indices,
                )
            else:
                frames = self.video_processor._prepare_video(video)
                info = metadata[i] if metadata is not None else None
                if isinstance(info, dict):
                    info = SimpleNamespace(**info)
                source_fps = getattr(info, "fps", None) or 24
                indices = getattr(info, "frames_indices", None)
                source_total = getattr(info, "total_num_frames", None)
                if indices is None:
                    indices = list(range(len(frames)))
                if len(indices) != len(frames):
                    raise ValueError(
                        "Video frame indices must match the supplied frame count."
                    )
                # Frames supplied with source indices may already be sampled.
                source = VideoMetadata(len(frames), source_fps, list(indices))
                selected = sample_indices(source, rate, maximum)
                frames = frames[selected]
                info = VideoMetadata(
                    source_total or len(indices),
                    source_fps,
                    [int(indices[j]) for j in selected],
                    width=frames.shape[-1],
                    height=frames.shape[-2],
                )
            arrays.append(frames)
            sampled_metadata.append(info)
        component = self._vision_component(self.video_processor, options)
        return (
            component(arrays, video_metadata=sampled_metadata, **options),
            sampled_metadata,
        )

    def prepare_encoded_inputs(
        self,
        rows,
        images=None,
        videos=None,
        video_metadata=None,
        fps=None,
        return_tensors="mlx",
        resize_shape=None,
        **kwargs,
    ):
        from ...utils import process_image

        text_options = kwargs.pop("text_kwargs", {})
        image_options = kwargs.pop("images_kwargs", {})
        video_options = kwargs.pop("videos_kwargs", {})
        text_options = {**kwargs, **text_options}
        image_options = {**kwargs, **image_options}
        video_options = {**kwargs, **video_options}
        video_metadata = video_options.pop("video_metadata", video_metadata)
        fps = video_options.pop("fps", fps)
        features = {}
        if images is not None and not (
            isinstance(images, (list, tuple)) and not images
        ):
            images = [
                process_image(
                    str(im) if isinstance(im, Path) else im,
                    resize_shape,
                    self.image_processor,
                )
                for im in _flatten_images(images)
            ]
            component = self._vision_component(self.image_processor, image_options)
            features.update(component(images, **image_options))
        if videos is not None and not (
            isinstance(videos, (list, tuple)) and not videos
        ):
            video_inputs, video_metadata = self._prepare_videos(
                videos, video_metadata, fps, video_options
            )
            features.update(video_inputs)
        image_runs = []
        for grid in features.get("image_grid_thw", ()):
            count = int(grid.prod()) // self.image_processor.merge_size**2
            image_runs.append([self.image_token_id] * count)
        video_runs = []
        for i, (frames, height, width) in enumerate(features.get("video_grid_thw", ())):
            rate = fps[i] if isinstance(fps, (tuple, list)) else fps
            timestamps = _video_group_timestamps(
                int(frames),
                self.video_processor.temporal_patch_size,
                rate or self.video_processor.fps,
                video_metadata[i] if video_metadata else None,
            )
            count = int(height * width) // self.video_processor.merge_size**2
            replacement = "".join(
                f"<{t:.1f} seconds>{self.vision_start_token}"
                + self.video_token * count
                + self.vision_end_token
                for t in timestamps
            )
            video_runs.append(
                self.tokenizer.tokenize_segment(replacement, allow_special=True)
            )

        replacements = {}
        for token, runs in (
            (self.image_token_id, image_runs),
            (self.video_token_id, video_runs),
        ):
            if sum(row.count(token) for row in rows) != len(runs):
                raise ValueError(
                    "Qwen4 vision placeholders must match the supplied media."
                )
            replacements[token] = iter(runs)
        expanded = []
        for row in rows:
            ids = []
            for token in row:
                if token in replacements:
                    ids.extend(next(replacements[token]))
                else:
                    ids.append(token)
            if (
                text_options.get("truncation")
                and text_options.get("max_length") is not None
            ):
                if any(t in replacements for t in ids[text_options["max_length"] :]):
                    raise ValueError("Qwen4 truncation would remove vision tokens.")
            expanded.append(ids)
        batch = dict(self.tokenizer.pad_chat_ids(expanded, text_options))
        if text_options.get("return_mm_token_type_ids", True):
            batch["mm_token_type_ids"] = [
                [
                    (
                        1
                        if t == self.image_token_id
                        else 2 if t == self.video_token_id else 0
                    )
                    for t in row
                ]
                for row in batch["input_ids"]
            ]
        data = {**batch, **features}
        batch = (
            BatchFeature(to_mlx(data))
            if return_tensors == "mlx"
            else BatchFeature(data, tensor_type=return_tensors)
        )
        if (
            video_options.get("return_metadata", return_tensors != "mlx")
            and video_metadata is not None
        ):
            batch["video_metadata"] = video_metadata
        return batch
