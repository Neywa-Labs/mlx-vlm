"""Prompt and output formatting shared by Muse Glimmer and Muse Spark."""

import re

_USER_CHANNEL_RE = re.compile(r"to\s*=\s*user\s*<\|message\|>")
_CHANNEL_END_RE = re.compile(r"<\|(?:eom|return|end)\|>")
_CHANNEL_MARKER_RE = re.compile(r"<\|[^>]*\|>")


def _extract_final_channel(text: str) -> str:
    matches = list(_USER_CHANNEL_RE.finditer(text))
    if not matches:
        return text
    body = text[matches[-1].end() :]
    body = _CHANNEL_END_RE.split(body, maxsplit=1)[0]
    body = _CHANNEL_MARKER_RE.sub("", body)
    return body.strip()


def expand_media(prompts, marker, replacements):
    count = sum(prompt.count(marker) for prompt in prompts)
    if count != len(replacements):
        raise ValueError(
            f"The text has {count} {marker} placeholders for {len(replacements)} inputs."
        )
    replacements = iter(replacements)
    expanded = []
    for prompt in prompts:
        parts = prompt.split(marker)
        expanded.append(
            parts[0] + "".join(next(replacements) + part for part in parts[1:])
        )
    return expanded


def video_replacements(marker, processor, video_inputs, compression_ratio=1):
    merge = processor.merge_size**2 * compression_ratio
    replacements = []
    for (_, height, width), times in zip(
        video_inputs["video_grid_thw"], video_inputs.pop("timestamps")
    ):
        tokens = marker * int(height * width // merge)
        groups = [
            processor.frame_timestamp_format.format(timestamp=t) + tokens for t in times
        ]
        replacements.append(
            "<|vid_start|>" + "<|vid_frame_separator|>".join(groups) + "<|vid_end|>"
        )
    return replacements
