"""Checkpoint layout and loop configuration for ACE Music V1 Flash."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

MODEL_ID = "ACE-Music/ACE-Music-V1-Flash"
MODEL_TYPE = "ace-music-v1-flash"
MISSING_REFINER = (
    "The DiT checkpoint is missing the required refiner in layers 18–23. "
    "Download the complete ACE-Music/ACE-Music-V1-Flash dit/ directory."
)


@dataclass(frozen=True)
class LoopConfig:
    layout: tuple[int, int, int] = (8, 8, 8)
    depth: int = 2
    injection: str = "orthoinj"
    ortho_eps: float | None = 1e-6

    def __post_init__(self):
        if self.depth not in (1, 2, 3):
            raise ValueError("loop_depth must be 1, 2 or 3")
        if len(self.layout) != 3 or any(
            type(n) is not int or n <= 0 for n in self.layout
        ):
            raise ValueError("Loop layout must have three positive layer counts")
        if self.injection not in ("orthoinj", "additive"):
            raise ValueError(f"Unsupported loop injection: {self.injection}")
        if self.injection == "orthoinj" and (
            self.ortho_eps is None
            or not math.isfinite(self.ortho_eps)
            or self.ortho_eps <= 0
        ):
            raise ValueError("ortho_eps must be finite and positive")

    @classmethod
    def load(cls, directory, *, depth=None):
        data = json.loads((Path(directory) / "config.json").read_text())
        return cls(
            layout=tuple(data["layout"]),
            depth=data["depth"] if depth is None else depth,
            injection=data.get("injection", "additive"),
            ortho_eps=(
                data["ortho_eps"] if data.get("injection") == "orthoinj" else None
            ),
        )


def resolve_model(model=MODEL_ID, *, revision=None, include_drafter=False):
    """Download only native BF16 components; accept the unmodified HF snapshot."""
    path = Path(model).expanduser()
    if not path.is_dir():
        from huggingface_hub import snapshot_download

        patterns = [
            "config.json",
            "LICENSE*",
            "README.md",
            "lm/*",
            "dit/*",
            "decoder/*",
        ]
        if include_drafter:
            patterns.append("drafter/*")
        path = Path(
            snapshot_download(str(model), revision=revision, allow_patterns=patterns)
        )
    config = json.loads((path / "config.json").read_text())
    if config.get("model") != MODEL_TYPE:
        raise ValueError(f"{path} is not an ACE Music V1 Flash checkpoint")
    required = (
        "lm/config.json",
        "lm/model.safetensors",
        "lm/loop/config.json",
        "lm/loop/weights.safetensors",
        "lm/tokenizer.json",
        "dit/config.json",
        "dit/weights.safetensors",
        "dit/tokenizer/tokenizer.json",
        "decoder/config.json",
        "decoder/weights.safetensors",
    )
    missing = [name for name in required if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Incomplete ACE Music checkpoint: {', '.join(missing)}"
        )
    return path
