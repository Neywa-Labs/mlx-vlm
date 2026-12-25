"""Image, video, and multimodal processor for HY4.1-Flash (`hy_v4_flash`).

Matches the upstream `tencent/Hy4.1-flash` (`HYV4FlashProcessor` /
`HYV4VLImageProcessorPil` / `HYV4VLVideoProcessor`) preprocessing contracts
without requiring PyTorch or torchvision.
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
from transformers.feature_extraction_utils import BatchFeature
from transformers.image_processing_utils import ImageProcessingMixin
from transformers.processing_utils import ProcessorMixin

from ..base import install_auto_processor_patch, load_chat_template, to_mlx

# Defaults matching `tencent/Hy4.1-flash/processor_config.json`.
DEFAULT_IMAGE_MEAN = (0.5, 0.5, 0.5)
DEFAULT_IMAGE_STD = (0.5, 0.5, 0.5)
DEFAULT_IMAGE_MIN_PIXELS = 4096
DEFAULT_IMAGE_MAX_PIXELS = 4194304  # 2048 * 2048
DEFAULT_VIDEO_MIN_PIXELS = 16384
DEFAULT_VIDEO_MAX_PIXELS = 61440000
DEFAULT_VIDEO_MAX_IMAGE_SIZE = 1024 * 1024
DEFAULT_PATCH_SIZE = 16
DEFAULT_MERGE_SIZE = 2
DEFAULT_TEMPORAL_PATCH_SIZE = 1

_IMAGE_PROCESSOR_KWARGS = {
    "min_pixels",
    "max_pixels",
    "size",
    "do_resize",
    "do_rescale",
    "do_normalize",
    "do_convert_rgb",
    "patch_size",
    "merge_size",
    "temporal_patch_size",
}

_VIDEO_PROCESSOR_KWARGS = {
    "video_min_pixels",
    "video_max_pixels",
    "max_image_size",
    "fps",
    "video_metadata",
}


def smart_resize(
    height: int,
    width: int,
    factor: int = 32,
    min_pixels: int = DEFAULT_IMAGE_MIN_PIXELS,
    max_pixels: int = DEFAULT_IMAGE_MAX_PIXELS,
) -> Tuple[int, int]:
    """Rescale image dimensions to multiples of ``factor`` within ``[min_pixels, max_pixels]``."""
    if height <= 0 or width <= 0 or factor <= 0:
        raise ValueError(
            f"Image dimensions and factor must be positive, got ({height}, {width}, {factor})."
        )
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"Absolute aspect ratio must be smaller than 200, got "
            f"{max(height, width) / min(height, width)}"
        )

    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)

    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor

    return int(h_bar), int(w_bar)


def smart_resize_video(
    frame_height: int,
    frame_width: int,
    num_frames: int,
    *,
    factor: int = 32,
    max_pixels: int = DEFAULT_VIDEO_MAX_PIXELS,
    max_image_size: int = DEFAULT_VIDEO_MAX_IMAGE_SIZE,
) -> Tuple[int, int]:
    """Return the largest aligned ``(height, width)`` fitting per-frame and clip token budgets.

    Matches upstream ``HYV4VLVideoProcessor.smart_resize``: never upscales,
    bounds each frame by ``max_image_size``, and bounds total visual tokens
    ``num_frames * rows * (cols + 1)`` by ``max_pixels // (factor * factor)``.
    """
    if (
        min(
            num_frames,
            frame_height,
            frame_width,
            factor,
            max_pixels,
            max_image_size,
        )
        <= 0
    ):
        raise ValueError(
            "Video dimensions, resize factor, and pixel budgets must be positive."
        )
    if max(frame_height, frame_width) / min(frame_height, frame_width) > 200:
        raise ValueError(
            f"Absolute aspect ratio must be smaller than 200, got "
            f"{max(frame_height, frame_width) / min(frame_height, frame_width)}"
        )
    max_rows = max(1, frame_height // factor)
    max_cols = max(1, frame_width // factor)
    visual_budget = max_pixels // (factor * factor)
    for rows in range(max_rows, 0, -1):
        low_cols = 1 if rows == 1 else max(1, frame_width * rows // frame_height)
        high_cols = min(
            max_cols, max(1, -(-frame_width * (rows + 1) // frame_height) - 1)
        )
        budget_cols = (
            visual_budget // (num_frames * rows) - 1 if visual_budget > 0 else 0
        )
        cap_cols = max_image_size // (factor * factor * rows)
        cols = min(high_cols, budget_cols, cap_cols)
        if cols >= low_cols:
            return int(rows * factor), int(cols * factor)
    return int(factor), int(factor)


def _to_pil_rgb(
    frame: Union[Image.Image, np.ndarray], do_convert_rgb: bool
) -> Image.Image:
    if isinstance(frame, Image.Image):
        return (
            frame.convert("RGB") if (do_convert_rgb and frame.mode != "RGB") else frame
        )
    arr = np.asarray(frame)
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        if (
            np.issubdtype(arr.dtype, np.floating)
            and arr.size > 0
            and float(arr.max()) <= 1.0
        ):
            arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    return img.convert("RGB") if (do_convert_rgb and img.mode != "RGB") else img


def _flatten_images(images: Any) -> List[Union[Image.Image, np.ndarray]]:
    if isinstance(images, (Image.Image, np.ndarray)):
        return [images]
    if isinstance(images, (list, tuple)):
        flat: List[Union[Image.Image, np.ndarray]] = []
        for item in images:
            if isinstance(item, (list, tuple)):
                flat.extend(_flatten_images(item))
            else:
                flat.append(item)
        return flat
    return [images]


def _normalize_video_list(videos: Any) -> List[List[Union[Image.Image, np.ndarray]]]:
    """Normalize a single video or list of videos into a list of frame lists."""
    if isinstance(videos, np.ndarray):
        if videos.ndim == 4:
            return [[videos[i] for i in range(videos.shape[0])]]
        if videos.ndim == 5:
            return [
                [videos[b, i] for i in range(videos.shape[1])]
                for b in range(videos.shape[0])
            ]
        raise ValueError(f"Unsupported video ndarray shape: {tuple(videos.shape)}")

    if isinstance(videos, (list, tuple)):
        if len(videos) == 0:
            return []
        first = videos[0]
        # Single video passed as list of PIL images or 3D frame arrays.
        if isinstance(first, Image.Image) or (
            isinstance(first, np.ndarray) and first.ndim == 3
        ):
            return [list(videos)]
        out: List[List[Union[Image.Image, np.ndarray]]] = []
        for v in videos:
            if isinstance(v, np.ndarray) and v.ndim == 4:
                out.append([v[i] for i in range(v.shape[0])])
            elif isinstance(v, (list, tuple)):
                out.append(list(v))
            else:
                raise ValueError(f"Unsupported video entry type: {type(v).__name__}")
        return out

    raise ValueError(f"Unsupported videos input type: {type(videos).__name__}")


def _patchify_frame_chw(
    img_chw: np.ndarray,
    patch_size: int,
    merge_size: int,
    temporal_patch_size: int,
) -> Tuple[np.ndarray, int, int]:
    """Patchify a single `(C, H, W)` float32 array in row-major patch order."""
    channel, resized_height, resized_width = img_chw.shape
    grid_h = resized_height // patch_size
    grid_w = resized_width // patch_size

    patches = img_chw.reshape(
        channel,
        grid_h // merge_size,
        merge_size,
        patch_size,
        grid_w // merge_size,
        merge_size,
        patch_size,
    )
    # Row-major patch layout matching upstream HYV4VLImageProcessorPil.patchify
    patches = np.transpose(patches, (1, 2, 4, 5, 0, 3, 6))
    patches = np.broadcast_to(
        patches[:, :, :, :, :, None, :, :],
        (*patches.shape[:5], temporal_patch_size, *patches.shape[5:]),
    )
    flatten_patches = patches.reshape(
        grid_h * grid_w,
        channel * temporal_patch_size * patch_size * patch_size,
    )
    return flatten_patches, grid_h, grid_w


class HYV4FlashImageProcessor(ImageProcessingMixin):
    """Dynamic-resolution image processor matching `tencent/Hy4.1-flash`."""

    model_input_names = ["pixel_values", "image_grid_thw"]

    def __init__(
        self,
        min_pixels: int = DEFAULT_IMAGE_MIN_PIXELS,
        max_pixels: int = DEFAULT_IMAGE_MAX_PIXELS,
        patch_size: int = DEFAULT_PATCH_SIZE,
        temporal_patch_size: int = DEFAULT_TEMPORAL_PATCH_SIZE,
        merge_size: int = DEFAULT_MERGE_SIZE,
        image_mean: Sequence[float] = DEFAULT_IMAGE_MEAN,
        image_std: Sequence[float] = DEFAULT_IMAGE_STD,
        do_resize: bool = True,
        do_rescale: bool = True,
        rescale_factor: float = 1.0 / 255.0,
        do_normalize: bool = True,
        do_convert_rgb: bool = True,
        size: Optional[Dict[str, int]] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if size is not None:
            min_pixels = int(size.get("shortest_edge", min_pixels))
            max_pixels = int(size.get("longest_edge", max_pixels))
        self.min_pixels = int(min_pixels)
        self.max_pixels = int(max_pixels)
        self.size = {"shortest_edge": self.min_pixels, "longest_edge": self.max_pixels}
        self.patch_size = int(patch_size)
        self.temporal_patch_size = int(temporal_patch_size)
        self.merge_size = int(merge_size)
        self.image_mean = tuple(float(x) for x in image_mean)
        self.image_std = tuple(float(x) for x in image_std)
        self.do_resize = bool(do_resize)
        self.do_rescale = bool(do_rescale)
        self.rescale_factor = float(rescale_factor)
        self.do_normalize = bool(do_normalize)
        self.do_convert_rgb = bool(do_convert_rgb)

    def _resolve_bounds(self, kwargs: dict) -> Tuple[int, int]:
        size = kwargs.get("size")
        min_pixels = self.min_pixels
        max_pixels = self.max_pixels
        if isinstance(size, dict):
            if size.get("shortest_edge") is not None:
                min_pixels = int(size["shortest_edge"])
            if size.get("longest_edge") is not None:
                max_pixels = int(size["longest_edge"])
        if kwargs.get("min_pixels") is not None:
            min_pixels = int(kwargs["min_pixels"])
        if kwargs.get("max_pixels") is not None:
            max_pixels = int(kwargs["max_pixels"])
        return min_pixels, max_pixels

    def get_number_of_image_patches(
        self,
        height: int,
        width: int,
        images_kwargs: Optional[dict] = None,
    ) -> Tuple[int, int]:
        kw = images_kwargs or {}
        min_pixels, max_pixels = self._resolve_bounds(kw)
        patch_size = int(kw.get("patch_size", self.patch_size))
        merge_size = int(kw.get("merge_size", self.merge_size))
        resized_h, resized_w = smart_resize(
            height,
            width,
            factor=patch_size * merge_size,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        return resized_h // patch_size, resized_w // patch_size

    def num_image_tokens(self, height: int, width: int, **overrides) -> int:
        merge_size = int(overrides.get("merge_size", self.merge_size))
        grid_h, grid_w = self.get_number_of_image_patches(height, width, overrides)
        return (grid_h // merge_size) * (grid_w // merge_size + 1)

    def _preprocess_single(
        self,
        image: Union[Image.Image, np.ndarray],
        *,
        do_resize: bool,
        min_pixels: int,
        max_pixels: int,
        do_rescale: bool,
        do_normalize: bool,
        do_convert_rgb: bool,
        patch_size: int,
        merge_size: int,
        temporal_patch_size: int,
    ) -> Tuple[np.ndarray, List[int]]:
        pil_img = _to_pil_rgb(image, do_convert_rgb=do_convert_rgb)
        width, height = pil_img.size
        factor = patch_size * merge_size

        if do_resize:
            resized_h, resized_w = smart_resize(
                height,
                width,
                factor=factor,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
            )
            if (resized_w, resized_h) != (width, height):
                # Matches upstream HYV4VLImageProcessorPil.resize (PIL BICUBIC).
                pil_img = pil_img.resize(
                    (resized_w, resized_h), Image.Resampling.BICUBIC
                )
        elif height % factor != 0 or width % factor != 0:
            raise ValueError(
                f"Image size {(height, width)} must be divisible by patch_size * merge_size = {factor} "
                "when do_resize=False."
            )

        arr = np.asarray(pil_img, dtype=np.float32)
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=-1)
        if do_rescale:
            arr = arr * self.rescale_factor
        if do_normalize:
            mean = np.asarray(self.image_mean, dtype=np.float32).reshape(1, 1, -1)
            std = np.asarray(self.image_std, dtype=np.float32).reshape(1, 1, -1)
            arr = (arr - mean) / std

        img_chw = np.transpose(arr, (2, 0, 1))
        patches, grid_h, grid_w = _patchify_frame_chw(
            img_chw,
            patch_size=patch_size,
            merge_size=merge_size,
            temporal_patch_size=temporal_patch_size,
        )
        return patches, [1, grid_h, grid_w]

    def preprocess(
        self,
        images: Any,
        return_tensors: Optional[str] = None,
        **kwargs,
    ) -> BatchFeature:
        flat_images = _flatten_images(images)
        min_pixels, max_pixels = self._resolve_bounds(kwargs)
        do_resize = bool(kwargs.get("do_resize", self.do_resize))
        do_rescale = bool(kwargs.get("do_rescale", self.do_rescale))
        do_normalize = bool(kwargs.get("do_normalize", self.do_normalize))
        do_convert_rgb = bool(kwargs.get("do_convert_rgb", self.do_convert_rgb))
        patch_size = int(kwargs.get("patch_size", self.patch_size))
        merge_size = int(kwargs.get("merge_size", self.merge_size))
        temporal_patch_size = int(
            kwargs.get("temporal_patch_size", self.temporal_patch_size)
        )

        all_patches = []
        all_grids = []
        for img in flat_images:
            patches, grid_thw = self._preprocess_single(
                img,
                do_resize=do_resize,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
                do_rescale=do_rescale,
                do_normalize=do_normalize,
                do_convert_rgb=do_convert_rgb,
                patch_size=patch_size,
                merge_size=merge_size,
                temporal_patch_size=temporal_patch_size,
            )
            all_patches.append(patches)
            all_grids.append(grid_thw)

        data = {
            "pixel_values": np.concatenate(all_patches, axis=0),
            "image_grid_thw": np.asarray(all_grids, dtype=np.int64),
        }
        if return_tensors == "mlx":
            return BatchFeature(data=to_mlx(data))
        return BatchFeature(data=data, tensor_type=return_tensors)

    def __call__(self, images: Any, **kwargs) -> BatchFeature:
        return self.preprocess(images, **kwargs)


class HYV4FlashVideoProcessor:
    """Pure-NumPy/PIL video processor matching upstream `HYV4VLVideoProcessor`."""

    model_input_names = ["pixel_values_videos", "video_grid_thw"]

    def __init__(
        self,
        min_pixels: int = DEFAULT_VIDEO_MIN_PIXELS,
        max_pixels: int = DEFAULT_VIDEO_MAX_PIXELS,
        max_image_size: Union[int, Dict[str, int]] = DEFAULT_VIDEO_MAX_IMAGE_SIZE,
        patch_size: int = DEFAULT_PATCH_SIZE,
        temporal_patch_size: int = DEFAULT_TEMPORAL_PATCH_SIZE,
        merge_size: int = DEFAULT_MERGE_SIZE,
        image_mean: Sequence[float] = DEFAULT_IMAGE_MEAN,
        image_std: Sequence[float] = DEFAULT_IMAGE_STD,
        do_resize: bool = True,
        do_rescale: bool = True,
        rescale_factor: float = 1.0 / 255.0,
        do_normalize: bool = True,
        do_convert_rgb: bool = True,
        fps: float = 2.0,
        min_frames: int = 2,
        max_frames: int = 2048,
        size: Optional[Dict[str, int]] = None,
        **kwargs,
    ):
        if size is not None:
            min_pixels = int(size.get("shortest_edge", min_pixels))
            max_pixels = int(size.get("longest_edge", max_pixels))
        if isinstance(max_image_size, dict):
            max_image_size = int(
                max_image_size.get("longest_edge", DEFAULT_VIDEO_MAX_IMAGE_SIZE)
            )
        else:
            max_image_size = int(max_image_size)
            if max_image_size <= 8192:
                max_image_size = max_image_size * max_image_size

        self.min_pixels = int(min_pixels)
        self.max_pixels = int(max_pixels)
        self.size = {"shortest_edge": self.min_pixels, "longest_edge": self.max_pixels}
        self.max_image_size = max_image_size
        self.patch_size = int(patch_size)
        self.temporal_patch_size = int(temporal_patch_size)
        self.merge_size = int(merge_size)
        self.image_mean = tuple(float(x) for x in image_mean)
        self.image_std = tuple(float(x) for x in image_std)
        self.do_resize = bool(do_resize)
        self.do_rescale = bool(do_rescale)
        self.rescale_factor = float(rescale_factor)
        self.do_normalize = bool(do_normalize)
        self.do_convert_rgb = bool(do_convert_rgb)
        self.fps = float(fps)
        self.min_frames = int(min_frames)
        self.max_frames = int(max_frames)

    def _preprocess_single(
        self,
        frames: List[Union[Image.Image, np.ndarray]],
        *,
        do_resize: bool,
        max_pixels: int,
        max_image_size: int,
        patch_size: int,
        merge_size: int,
        temporal_patch_size: int,
    ) -> Tuple[np.ndarray, List[int]]:
        if not frames:
            raise ValueError("Cannot preprocess an empty video clip.")

        pil_frames = [
            _to_pil_rgb(f, do_convert_rgb=self.do_convert_rgb) for f in frames
        ]
        num_frames = len(pil_frames)
        width, height = pil_frames[0].size
        factor = patch_size * merge_size

        if do_resize:
            target_h, target_w = smart_resize_video(
                height,
                width,
                num_frames,
                factor=factor,
                max_pixels=max_pixels,
                max_image_size=max_image_size,
            )
        else:
            target_h, target_w = height, width
            if target_h % factor != 0 or target_w % factor != 0:
                raise ValueError(
                    f"Video frame size {(target_h, target_w)} must be divisible by "
                    f"patch_size * merge_size = {factor} when do_resize=False."
                )

        mean = np.asarray(self.image_mean, dtype=np.float32).reshape(1, 1, -1)
        std = np.asarray(self.image_std, dtype=np.float32).reshape(1, 1, -1)

        chw_frames = []
        for img in pil_frames:
            if img.size != (target_w, target_h):
                img = img.resize((target_w, target_h), Image.Resampling.BICUBIC)
            arr = np.asarray(img, dtype=np.float32)
            if self.do_rescale:
                arr = arr * self.rescale_factor
            if self.do_normalize:
                arr = (arr - mean) / std
            chw_frames.append(np.transpose(arr, (2, 0, 1)))

        video_tchw = np.stack(chw_frames, axis=0)  # (T, C, H, W)
        pad = -num_frames % temporal_patch_size
        if pad:
            video_tchw = np.concatenate(
                [video_tchw, np.repeat(video_tchw[-1:], pad, axis=0)], axis=0
            )
            num_frames += pad

        grid_t = num_frames // temporal_patch_size
        grid_h = target_h // patch_size
        grid_w = target_w // patch_size
        channel = video_tchw.shape[1]

        patches = video_tchw.reshape(
            grid_t,
            temporal_patch_size,
            channel,
            grid_h // merge_size,
            merge_size,
            patch_size,
            grid_w // merge_size,
            merge_size,
            patch_size,
        )
        # Matches upstream HYV4VLVideoProcessor.patchify permutation:
        # (grid_t, gh//m, m, gw//m, m, C, tp, ph, pw)
        patches = np.transpose(patches, (0, 3, 4, 6, 7, 2, 1, 5, 8))
        flatten_patches = patches.reshape(
            grid_t * grid_h * grid_w,
            channel * temporal_patch_size * patch_size * patch_size,
        )
        return flatten_patches, [grid_t, grid_h, grid_w]

    def preprocess(
        self,
        videos: Any,
        return_tensors: Optional[str] = None,
        **kwargs,
    ) -> BatchFeature:
        video_list = _normalize_video_list(videos)
        do_resize = bool(kwargs.get("do_resize", self.do_resize))
        max_pixels = int(kwargs.get("max_pixels", self.max_pixels))
        max_image_size = kwargs.get("max_image_size", self.max_image_size)
        if isinstance(max_image_size, dict):
            max_image_size = int(
                max_image_size.get("longest_edge", self.max_image_size)
            )
        else:
            max_image_size = int(max_image_size)
            if max_image_size <= 8192:
                max_image_size = max_image_size * max_image_size
        patch_size = int(kwargs.get("patch_size", self.patch_size))
        merge_size = int(kwargs.get("merge_size", self.merge_size))
        temporal_patch_size = int(
            kwargs.get("temporal_patch_size", self.temporal_patch_size)
        )

        all_patches = []
        all_grids = []
        for frames in video_list:
            patches, grid_thw = self._preprocess_single(
                frames,
                do_resize=do_resize,
                max_pixels=max_pixels,
                max_image_size=max_image_size,
                patch_size=patch_size,
                merge_size=merge_size,
                temporal_patch_size=temporal_patch_size,
            )
            all_patches.append(patches)
            all_grids.append(grid_thw)

        data = {
            "pixel_values_videos": np.concatenate(all_patches, axis=0),
            "video_grid_thw": np.asarray(all_grids, dtype=np.int64),
        }
        if return_tensors == "mlx":
            return BatchFeature(data=to_mlx(data))
        return BatchFeature(data=data, tensor_type=return_tensors)

    def __call__(self, videos: Any, **kwargs) -> BatchFeature:
        return self.preprocess(videos, **kwargs)


def _load_processor_json(model_path: Union[str, Path], filename: str) -> Optional[dict]:
    path = Path(model_path)
    if path.is_dir():
        target = path / filename
        if target.is_file():
            return json.loads(target.read_text(encoding="utf-8"))
        return None
    try:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(str(model_path), filename)
        return json.loads(Path(downloaded).read_text(encoding="utf-8"))
    except Exception:
        return None


def _extract_image_processor_kwargs(proc_cfg: dict) -> dict:
    raw = proc_cfg.get("image_processor") or {}
    out: Dict[str, Any] = {}
    for key in (
        "min_pixels",
        "max_pixels",
        "size",
        "patch_size",
        "temporal_patch_size",
        "merge_size",
        "image_mean",
        "image_std",
        "do_resize",
        "do_rescale",
        "rescale_factor",
        "do_normalize",
        "do_convert_rgb",
    ):
        if key in raw and raw[key] is not None:
            out[key] = raw[key]
    return out


def _extract_video_processor_kwargs(proc_cfg: dict) -> dict:
    raw = proc_cfg.get("video_processor") or {}
    out: Dict[str, Any] = {}
    for key in (
        "min_pixels",
        "max_pixels",
        "size",
        "patch_size",
        "temporal_patch_size",
        "merge_size",
        "image_mean",
        "image_std",
        "do_resize",
        "do_rescale",
        "rescale_factor",
        "do_normalize",
        "do_convert_rgb",
        "fps",
        "min_frames",
        "max_frames",
    ):
        if key in raw and raw[key] is not None:
            out[key] = raw[key]
    if "max_image_size" in raw and raw["max_image_size"] is not None:
        out["max_image_size"] = raw["max_image_size"]
    elif "video_max_image_size" in raw and raw["video_max_image_size"] is not None:
        out["max_image_size"] = raw["video_max_image_size"]
    return out


class HYV4FlashProcessor(ProcessorMixin):
    """Multimodal processor for HY4.1-Flash (text + images + videos)."""

    attributes = ["image_processor", "tokenizer", "video_processor"]
    valid_kwargs = ["chat_template"]
    image_processor_class = "AutoImageProcessor"
    tokenizer_class = "AutoTokenizer"
    video_processor_class = "AutoVideoProcessor"
    return_mm_token_type_ids = True

    IMAGE_START_TOKEN = "<｜hy_image▁start:opensource｜>"
    IMAGE_TOKEN = "<｜hy_image▁pad:opensource｜>"
    IMAGE_NEWLINE_TOKEN = "<｜hy_image▁newline:opensource｜>"
    IMAGE_END_TOKEN = "<｜hy_image▁end:opensource｜>"
    VIDEO_START_TOKEN = "<｜hy_video▁start:opensource｜>"
    VIDEO_TOKEN = "<｜hy_video▁pad:opensource｜>"
    VIDEO_END_TOKEN = "<｜hy_video▁end:opensource｜>"

    def check_argument_for_proper_class(self, argument_name, argument):
        return type(argument)

    def __init__(
        self,
        image_processor=None,
        tokenizer=None,
        video_processor=None,
        chat_template=None,
        **kwargs,
    ):
        if image_processor is None:
            image_processor = HYV4FlashImageProcessor()
        if video_processor is None:
            video_processor = HYV4FlashVideoProcessor()

        self.image_start_token = (
            getattr(tokenizer, "image_start_token", None) or self.IMAGE_START_TOKEN
        )
        self.image_token = getattr(tokenizer, "image_token", None) or self.IMAGE_TOKEN
        self.image_newline_token = (
            getattr(tokenizer, "image_newline_token", None) or self.IMAGE_NEWLINE_TOKEN
        )
        self.image_end_token = (
            getattr(tokenizer, "image_end_token", None) or self.IMAGE_END_TOKEN
        )
        self.video_start_token = (
            getattr(tokenizer, "video_start_token", None) or self.VIDEO_START_TOKEN
        )
        self.video_token = getattr(tokenizer, "video_token", None) or self.VIDEO_TOKEN
        self.video_end_token = (
            getattr(tokenizer, "video_end_token", None) or self.VIDEO_END_TOKEN
        )

        self.image_token_id = self._resolve_token_id(
            tokenizer, "image_token_id", self.image_token
        )
        self.video_token_id = self._resolve_token_id(
            tokenizer, "video_token_id", self.video_token
        )

        super().__init__(
            image_processor,
            tokenizer,
            video_processor,
            chat_template=chat_template,
        )

    @staticmethod
    def _resolve_token_id(tokenizer, attr: str, token: str) -> Optional[int]:
        if tokenizer is None:
            return None
        val = getattr(tokenizer, attr, None)
        if val is not None:
            return int(val)
        tid = tokenizer.convert_tokens_to_ids(token)
        if isinstance(tid, int) and tid >= 0:
            return tid
        return None

    @staticmethod
    def _num_frame_tokens(grid_h: int, grid_w: int, merge_size: int) -> int:
        # One extra newline token per merged row.
        return (int(grid_h) // int(merge_size)) * (int(grid_w) // int(merge_size) + 1)

    def __call__(
        self,
        images=None,
        text: Optional[Union[str, List[str]]] = None,
        videos=None,
        fps=None,
        video_metadata=None,
        **kwargs,
    ) -> BatchFeature:
        image_inputs: Dict[str, Any] = {}
        video_inputs: Dict[str, Any] = {}

        image_kwargs = {
            k: kwargs.pop(k) for k in list(kwargs) if k in _IMAGE_PROCESSOR_KWARGS
        }
        video_kwargs = {
            k: kwargs.pop(k) for k in list(kwargs) if k in _VIDEO_PROCESSOR_KWARGS
        }

        image_grid_thw = None
        if images is not None:
            image_inputs = dict(self.image_processor(images=images, **image_kwargs))
            image_grid_thw = image_inputs["image_grid_thw"]

        video_grid_thw = None
        if videos is not None:
            vp_kwargs = {}
            if "video_max_pixels" in video_kwargs:
                vp_kwargs["max_pixels"] = video_kwargs["video_max_pixels"]
            if "max_image_size" in video_kwargs:
                vp_kwargs["max_image_size"] = video_kwargs["max_image_size"]
            video_inputs = dict(self.video_processor(videos=videos, **vp_kwargs))
            video_grid_thw = video_inputs["video_grid_thw"]

        if text is None:
            text_list = [""]
        elif isinstance(text, str):
            text_list = [text]
        else:
            text_list = list(text)

        placeholder = "<|hy_v4_flash_placeholder|>"

        if image_grid_thw is not None:
            merge_size = self.image_processor.merge_size
            idx = 0
            for i in range(len(text_list)):
                while self.image_token in text_list[i]:
                    if idx >= len(image_grid_thw):
                        raise ValueError(
                            f"More image placeholders in prompt than images provided ({len(image_grid_thw)})."
                        )
                    grid_t, grid_h, grid_w = image_grid_thw[idx]
                    n_toks = int(grid_t) * self._num_frame_tokens(
                        grid_h, grid_w, merge_size
                    )
                    text_list[i] = text_list[i].replace(
                        self.image_token, placeholder * n_toks, 1
                    )
                    idx += 1
                text_list[i] = text_list[i].replace(placeholder, self.image_token)
            if idx != len(image_grid_thw):
                raise ValueError(
                    f"Provided {len(image_grid_thw)} images, but prompt contained only "
                    f"{idx} image placeholders ({self.image_token!r})."
                )

        if video_grid_thw is not None:
            merge_size = self.video_processor.merge_size
            idx = 0
            for i in range(len(text_list)):
                while self.video_token in text_list[i]:
                    if idx >= len(video_grid_thw):
                        raise ValueError(
                            f"More video placeholders in prompt than videos provided ({len(video_grid_thw)})."
                        )
                    grid_t, grid_h, grid_w = video_grid_thw[idx]
                    n_toks = int(grid_t) * self._num_frame_tokens(
                        grid_h, grid_w, merge_size
                    )
                    text_list[i] = text_list[i].replace(
                        self.video_token, placeholder * n_toks, 1
                    )
                    idx += 1
                text_list[i] = text_list[i].replace(placeholder, self.video_token)
            if idx != len(video_grid_thw):
                raise ValueError(
                    f"Provided {len(video_grid_thw)} videos, but prompt contained only "
                    f"{idx} video placeholders ({self.video_token!r})."
                )

        return_tensors = kwargs.pop("return_tensors", None)
        return_mm_token_type_ids = kwargs.pop("return_mm_token_type_ids", True)
        text_inputs = dict(self.tokenizer(text_list, **kwargs))

        if return_mm_token_type_ids:
            ids_np = np.asarray(text_inputs["input_ids"])
            mm_types = np.zeros_like(ids_np, dtype=np.int32)
            if self.image_token_id is not None:
                mm_types[ids_np == self.image_token_id] = 1
            if self.video_token_id is not None:
                mm_types[ids_np == self.video_token_id] = 2
            text_inputs["mm_token_type_ids"] = mm_types

        data = {**text_inputs, **image_inputs, **video_inputs}
        if return_tensors == "mlx":
            return BatchFeature(data=to_mlx(data))
        return BatchFeature(data=data, tensor_type=return_tensors)

    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)

    def decode(self, *args, **kwargs):
        return self.tokenizer.decode(*args, **kwargs)

    @property
    def model_input_names(self):
        tokenizer_names = (
            list(self.tokenizer.model_input_names) if self.tokenizer is not None else []
        )
        return list(
            dict.fromkeys(
                tokenizer_names
                + list(self.image_processor.model_input_names)
                + list(self.video_processor.model_input_names)
                + ["mm_token_type_ids"]
            )
        )

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        from transformers import AutoTokenizer

        kwargs.pop("use_fast", None)
        tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path, **kwargs
        )
        load_chat_template(tokenizer, pretrained_model_name_or_path)

        proc_cfg = (
            _load_processor_json(pretrained_model_name_or_path, "processor_config.json")
            or {}
        )
        image_kwargs = _extract_image_processor_kwargs(proc_cfg)
        video_kwargs = _extract_video_processor_kwargs(proc_cfg)

        # Fallback to config.json vision_config when processor_config.json is absent.
        if not image_kwargs or not video_kwargs:
            model_cfg = (
                _load_processor_json(pretrained_model_name_or_path, "config.json") or {}
            )
            vc = model_cfg.get("vision_config") or {}
            if "patch_size" in vc:
                image_kwargs.setdefault("patch_size", vc["patch_size"])
                video_kwargs.setdefault("patch_size", vc["patch_size"])
            if "spatial_merge_size" in vc:
                image_kwargs.setdefault("merge_size", vc["spatial_merge_size"])
                video_kwargs.setdefault("merge_size", vc["spatial_merge_size"])
            if "temporal_patch_size" in vc:
                image_kwargs.setdefault(
                    "temporal_patch_size", vc["temporal_patch_size"]
                )
                video_kwargs.setdefault(
                    "temporal_patch_size", vc["temporal_patch_size"]
                )

        image_processor = HYV4FlashImageProcessor(**image_kwargs)
        video_processor = HYV4FlashVideoProcessor(**video_kwargs)

        chat_template = proc_cfg.get(
            "chat_template", getattr(tokenizer, "chat_template", None)
        )
        return cls(
            image_processor=image_processor,
            tokenizer=tokenizer,
            video_processor=video_processor,
            chat_template=chat_template,
        )


__all__ = [
    "HYV4FlashImageProcessor",
    "HYV4FlashProcessor",
    "HYV4FlashVideoProcessor",
    "smart_resize",
    "smart_resize_video",
]

install_auto_processor_patch("hy_v4_flash", HYV4FlashProcessor)
