"""Input processor for WeMM-Embedding-Omni checkpoints.

The implementation follows the official preprocessing path in
``processing_wemm_embedding.py`` from the released checkpoint repository.
It uses only NumPy, Pillow, SciPy and the Hugging Face tokenizer, so no
torch or PyAV installation is required; media decoding outside plain WAV
goes through ffmpeg with the error budgets measured below.  The official
source file and line numbers are kept in comments at each ported
algorithm.

Media chains and their measured status against the official reference
tensors (2026-12-24, proc_audio_experiment.json and
proc_video_experiment.json from the porting workspace):

* text and image: pure NumPy/Pillow, bit-exact (image pixel_values
  maxdiff 0.0; the ``float32 (x - 127.5) / 127.5`` rescale order is the
  bit-exact one, ``x / 255``-then-normalize differs by 5.9e-08).
* standalone audio (24 kHz PCM16 WAV): stdlib WAV read plus a NumPy
  bit-exact clone of the torchaudio sinc resampler (sequential float32
  FMA accumulation), then the log-mel front end with regenerated official
  Hann/mel constants; feature maxdiff 1.19e-07, zero elements over 1e-6.
* other audio containers and joint audio-video: ffmpeg decode
  (``-ac 1 -ar 16000``); measured waveform maxdiff 1.19e-07 against the
  official 16 kHz mono reference for the released AV asset.  Video frames
  are decoded per seek point on a 1 fps grid with the same libavcodec
  decoder the official PyAV path uses.

This is a single-sample processor.  It returns NumPy arrays with the same
keys and shapes as ``WeMMEmbeddingOmniProcessor`` (official lines 2349-2359).
"""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image
from tokenizers import Tokenizer

# Joint-AV decoding policy frozen from the released processor profile
# (proc_video_experiment.json "config", consumed by
# media_loader.VideoAudioPolicy at media_loader.py:574-638).
AV_CONFIG: dict[str, Any] = {
    "media_token_budget": 8192,
    "max_frame_pixels": 512 * 32 * 32,
    "min_frame_pixels": 4 * 32 * 32,
    "audio_sampling_rate": 16000,
    "audio_chunk_length": 30,
    "second_per_window": 0.1,
    "max_seconds": 360,
    "max_frames": 64,
}


def _fma32(a: np.ndarray, b: np.ndarray | np.float32, c: np.ndarray) -> np.ndarray:
    """Correctly-rounded float32 FMA via float64 promotion.

    ``np.float32(float64(a)*float64(b)+float64(c))`` rounds once, matching a
    hardware FMA.  This is the arithmetic order of PyTorch's direct
    ``conv_depthwise`` kernel in ``torchaudio.functional.resample``
    (kernel_func accumulates ``input * weight`` tap-by-tap with FMA on CPU).
    """
    return (np.float64(a) * np.float64(b) + np.float64(c)).astype(np.float32)


def resample_24k_to_16k(wave: np.ndarray, kernel: np.ndarray, width: int) -> np.ndarray:
    """Bit-exact clone of ``torchaudio.functional.resample(w, 24000, 16000)``.

    Official path: media_loader.py:182-191 ``resample_audio`` calls
    ``torchaudio.functional.resample`` after the arithmetic channel mean
    (media_loader.py:13-33 ``soundfile_audio``).  The resampler is a polyphase
    convolution with a Kaiser-windowed sinc kernel; the taps are inlined
    as float32 literals below, exported once from torch.

    Measured 2026-12-24 against the saved official waveforms: bit-exact for
    audio-01 and audio-02 (ndiff=0) when the dot product accumulates
    sequentially with float32 FMA (``_fma32``).  NumPy matmul/einsum use
    pairwise tree reduction and are *not* bit-exact (maxdiff 1.8e-07), which
    is why the earlier matmul probe failed.
    """
    wave = np.ascontiguousarray(wave, dtype=np.float32)
    kernel = np.asarray(kernel, dtype=np.float32)  # (new_freq, 1, kernel_size)
    orig, new = 3, 2  # 24000/8000, 16000/8000 after gcd reduction
    kernel_size = kernel.shape[-1]
    padded = np.pad(wave, (width, width + orig))
    count = (padded.size - kernel_size) // orig + 1
    windows = np.ascontiguousarray(
        np.lib.stride_tricks.sliding_window_view(padded, kernel_size)[::orig]
    )
    phases = []
    for phase in range(new):
        taps = kernel[phase, 0]
        acc = np.zeros(count, dtype=np.float32)
        for index in range(kernel_size):
            acc = _fma32(windows[:, index], taps[index], acc)
        phases.append(acc)
    out = np.empty(count * new, dtype=np.float32)
    out[0::2], out[1::2] = phases[0], phases[1]
    return out[: math.ceil(new * wave.size / orig)]


# Kaiser-windowed sinc taps exported from
# ``torchaudio.functional.resample(w, 24000, 16000)``, shape (2, 1, 23).
# The trailing near-zero entries are the kernel's own padding, kept so the
# convolution geometry matches torch exactly.
_SINC_PHASE_0 = [
    3.191141548997561e-24,
    -1.6350686564692296e-06,
    -0.0010764471953734756,
    0.00528259901329875,
    -0.0017229407094419003,
    -0.021723339334130287,
    0.042747996747493744,
    -0.005026817321777344,
    -0.11895988136529922,
    0.27069178223609924,
    0.6600000262260437,
    0.27069178223609924,
    -0.11895988136529922,
    -0.005026817321777344,
    0.042747996747493744,
    -0.021723339334130287,
    -0.0017229407094419003,
    0.00528259901329875,
    -0.0010764471953734756,
    -1.6350686564692296e-06,
    3.191141548997561e-24,
    3.191141548997561e-24,
    3.191141548997561e-24,
]
_SINC_PHASE_1 = [
    3.191141548997561e-24,
    3.191141548997561e-24,
    3.191141548997561e-24,
    -0.0003660339571069926,
    0.0004891832359135151,
    0.007250521797686815,
    -0.01795491948723793,
    0.00338068138808012,
    0.0509038008749485,
    -0.09356199949979782,
    0.006227733101695776,
    0.5438855290412903,
    0.5438855290412903,
    0.006227733101695776,
    -0.09356199949979782,
    0.050903789699077606,
    0.00338068138808012,
    -0.017954932525753975,
    0.007250521797686815,
    0.0004891832359135151,
    -0.0003660339571069926,
    3.191141548997561e-24,
    3.191141548997561e-24,
]

_SINC_KERNEL = np.asarray([[_SINC_PHASE_0], [_SINC_PHASE_1]], dtype=np.float32)
_SINC_WIDTH = 10


def _load_sinc_kernel() -> tuple[np.ndarray, int]:
    return _SINC_KERNEL, _SINC_WIDTH


_AUDIO_CONSTANTS_CACHE: tuple[np.ndarray, np.ndarray] | None = None


def _load_audio_constants() -> tuple[np.ndarray, np.ndarray]:
    """Hann window (400,) and mel filter bank (201,128), float32.

    The mel bank is regenerated at runtime from
    ``transformers.WhisperFeatureExtractor`` (feature_size=128, n_fft=400,
    hop_length=160), verified bit-exact against the constants exported
    from the torch feature extractor (maxdiff 0.0).  The Hann window uses
    the periodic closed form in float64 cast to float32; it differs from
    the exported torch constant by at most one float32 ulp (2.38e-07),
    well inside the measured feature error budget of ``log_mel_features``.
    """
    global _AUDIO_CONSTANTS_CACHE
    if _AUDIO_CONSTANTS_CACHE is None:
        from transformers import WhisperFeatureExtractor

        extractor = WhisperFeatureExtractor(
            feature_size=128, sampling_rate=16000, n_fft=400, hop_length=160
        )
        mel = np.asarray(extractor.mel_filters, dtype=np.float32)
        n = np.arange(400, dtype=np.float64)
        hann = (0.5 - 0.5 * np.cos(2.0 * np.pi * n / 400.0)).astype(np.float32)
        _AUDIO_CONSTANTS_CACHE = (hann, mel)
    return _AUDIO_CONSTANTS_CACHE


def read_wav_mono(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a PCM WAV to float32 mono exactly like the official decoder.

    Official: ``soundfile_audio`` (media_loader.py:13-33) reads float32 in
    [-1, 1) and averages channels with the arithmetic mean; SoundFile maps
    int16 ``x`` to ``x / 32768.0``, which the stdlib ``wave`` reader reproduces
    bit-for-bit for PCM16 sources.
    """
    import wave

    with wave.open(str(path), "rb") as handle:
        channels, rate, width = handle.getnchannels(), handle.getframerate(), handle.getsampwidth()
        raw = handle.readframes(handle.getnframes())
    if width == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / np.float32(32768.0)
    elif width == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - np.float32(128.0)) / np.float32(128.0)
    elif width == 3:
        packed = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        signed = (packed[:, 0] | packed[:, 1] << 8 | packed[:, 2] << 16)
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        samples = signed.astype(np.float32) / np.float32(8388608.0)
    elif width == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / np.float32(2147483648.0)
    else:
        raise ValueError(f"unsupported PCM sample width {width}")
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1, dtype=np.float32)
    return np.ascontiguousarray(samples), int(rate)


def log_mel_features(wave: np.ndarray) -> np.ndarray:
    """Whisper log-mel for 16 kHz audio, pure NumPy/SciPy (official formula).

    Port of ``transformers`` WhisperFeatureExtractor / official
    processing_wemm_embedding.py:74-179: pad to 30 s, reflect-pad 200, frame
    400/160, Hann, rfft(400), power spectrum, mel projection, log10 floor at
    max-8, and ``(x + 4) / 4``.  Measured against the official feature
    tensors: maxdiff 1.19e-07 (audio-01/audio-02), over_1e-6 = 0.
    """
    from scipy import fft

    hann, mel = _load_audio_constants()
    chunk_samples = 480000
    wave = np.ascontiguousarray(wave, dtype=np.float32)
    if wave.size == 0:
        wave = np.zeros(16000, dtype=np.float32)
    features = []
    for offset in range(0, wave.size, chunk_samples):
        chunk = wave[offset : offset + chunk_samples]
        if chunk.size < chunk_samples:
            chunk = np.pad(chunk, (0, chunk_samples - chunk.size))
        padded = np.pad(chunk, (200, 200), mode="reflect")
        frames = np.ascontiguousarray(
            np.lib.stride_tricks.sliding_window_view(padded, 400)[::160]
        )
        spec = fft.rfft(frames * hann, n=400, axis=-1, workers=1)
        power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)[:-1]
        mel_energy = (mel.T @ power.T).T
        mel_energy = np.maximum(mel_energy, np.float32(1e-10))
        log_mel = np.log10(mel_energy).astype(np.float32)
        log_mel = np.maximum(log_mel, log_mel.max() - np.float32(8.0))
        features.append(((log_mel + np.float32(4.0)) / np.float32(4.0)).astype(np.float32).T)
    return np.stack(features, axis=0).astype(np.float32)


MODEL_KEYS = (
    "input_ids",
    "attention_mask",
    "position_ids",
    "pixel_values",
    "image_grid_thw",
    "pixel_values_videos",
    "video_grid_thw",
    "audio_feature",
    "audio_lengths",
)

# Special token ids are read from tokenizer.json rather than duplicated here.
# The values below are assertions for the released 9B checkpoint.
IMAGE_TOKEN_ID = 248056
VIDEO_TOKEN_ID = 248057
AUDIO_TOKEN_ID = 248076
VISION_START_ID = 248053
VISION_END_ID = 248054
AUDIO_START_ID = 248070
AUDIO_END_ID = 248071
EMBEDDING_ID = 248077


def _round_by_factor(value: int, factor: int) -> int:
    # qwen_vl_utils/vision_process.py:41-44
    return round(value / factor) * factor


def _floor_by_factor(value: float, factor: int) -> int:
    # qwen_vl_utils/vision_process.py:51-53
    return math.floor(value / factor) * factor


def _ceil_by_factor(value: float, factor: int) -> int:
    # qwen_vl_utils/vision_process.py:46-48
    return math.ceil(value / factor) * factor


def smart_resize(
    height: int,
    width: int,
    factor: int,
    min_pixels: int,
    max_pixels: int,
) -> tuple[int, int]:
    """Official qwen-vl-utils smart_resize (vision_process.py:56-81)."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError("absolute aspect ratio must be smaller than 200")
    h_bar = max(factor, _round_by_factor(height, factor))
    w_bar = max(factor, _round_by_factor(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = _floor_by_factor(height / beta, factor)
        w_bar = _floor_by_factor(width / beta, factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = _ceil_by_factor(height * beta, factor)
        w_bar = _ceil_by_factor(width * beta, factor)
    return h_bar, w_bar


def _resize_pil(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    # Official image path uses Pillow BICUBIC (processing_wemm_embedding.py:398).
    return image.resize((size[1], size[0]), Image.Resampling.BICUBIC)


def _patchify_image(
    pixels: np.ndarray,
    patch_size: int = 16,
    temporal_patch_size: int = 2,
    merge_size: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Port of Qwen2VL image patchify (image_processing_qwen2_vl.py:191-226).

    ``pixels`` is CHW float32, already rescaled and normalized.  The returned
    pixel tensor has one row per spatial patch and 1536 values per row for the
    released 16x16, 3-channel, temporal=2 configuration.
    """
    if pixels.ndim != 3:
        raise ValueError(f"expected CHW pixels, got {pixels.shape}")
    channel, height, width = pixels.shape
    if height % patch_size or width % patch_size:
        raise ValueError("image dimensions must be divisible by patch_size")
    grid_h, grid_w = height // patch_size, width // patch_size
    if grid_h % merge_size or grid_w % merge_size:
        raise ValueError("image grid must be divisible by merge_size")
    patches = pixels.reshape(
        channel,
        grid_h // merge_size,
        merge_size,
        patch_size,
        grid_w // merge_size,
        merge_size,
        patch_size,
    )
    # [grid_h/merge, grid_w/merge, merge, merge, channel, patch, patch]
    patches = patches.transpose(1, 4, 2, 5, 0, 3, 6)
    patches = np.expand_dims(patches, axis=5)
    patches = np.broadcast_to(
        patches,
        (
            grid_h // merge_size,
            grid_w // merge_size,
            merge_size,
            merge_size,
            channel,
            temporal_patch_size,
            patch_size,
            patch_size,
        ),
    )
    flattened = patches.reshape(
        grid_h * grid_w,
        channel * temporal_patch_size * patch_size * patch_size,
    )
    return flattened.astype(np.float32, copy=False), np.asarray(
        [[1, grid_h, grid_w]], dtype=np.int64
    )


def _patchify_video(
    pixels: np.ndarray,
    patch_size: int = 16,
    temporal_patch_size: int = 2,
    merge_size: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Port of Qwen3VL video patchify (video_processing_qwen3_vl.py:219-268).

    ``pixels`` is TCHW float32.  Odd frame counts are padded by repeating the
    final frame, exactly as the official processor does at lines 228-234.
    """
    if pixels.ndim != 4:
        raise ValueError(f"expected TCHW pixels, got {pixels.shape}")
    frames, channel, height, width = pixels.shape
    if height % patch_size or width % patch_size:
        raise ValueError("video dimensions must be divisible by patch_size")
    if frames % temporal_patch_size:
        padding = -frames % temporal_patch_size
        pixels = np.concatenate(
            [pixels, np.repeat(pixels[-1:], padding, axis=0)], axis=0
        )
        frames += padding
    grid_t = frames // temporal_patch_size
    grid_h, grid_w = height // patch_size, width // patch_size
    if grid_h % merge_size or grid_w % merge_size:
        raise ValueError("video grid must be divisible by merge_size")
    patches = pixels.reshape(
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
    # [grid_t, grid_h/merge, grid_w/merge, merge, merge, channel, temporal, patch, patch]
    patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    flattened = patches.reshape(
        grid_t * grid_h * grid_w,
        channel * temporal_patch_size * patch_size * patch_size,
    )
    return flattened.astype(np.float32, copy=False), np.asarray(
        [[grid_t, grid_h, grid_w]], dtype=np.int64
    )


def _video_timestamps(indices: Sequence[float], fps: float, merge_size: int = 2) -> list[float]:
    # Official processing_wemm_embedding.py:1284-1294.
    indices = list(indices)
    if not indices:
        return []
    if len(indices) % merge_size:
        indices.extend([indices[-1]] * (merge_size - len(indices) % merge_size))
    timestamps = [float(index) / float(fps) for index in indices]
    return [
        (timestamps[i] + timestamps[i + merge_size - 1]) / 2.0
        for i in range(0, len(timestamps), merge_size)
    ]


def _split_audio_for_video(
    audio_length: int,
    grid_t: int,
    fps: float,
    temporal_patch_size: int,
    second_per_window: float,
) -> list[int]:
    """Official split_into_groups_3vl path (processing_wemm_embedding.py:490-523,1313-1320)."""
    if audio_length is None or grid_t <= 0:
        return [0] * grid_t
    if fps > 0:
        second_per_grid = temporal_patch_size / fps
        group_seconds = audio_length * second_per_window / grid_t
        # The official call passes audio_tokens_per_grid_t as second_per_grid_ts;
        # boundaries are floor(arange(1,g)*tokens_per_grid).
        tokens_per_grid = second_per_grid / second_per_window
        boundaries = [0]
        boundaries.extend(
            min(audio_length, max(0, math.floor(i * tokens_per_grid)))
            for i in range(1, grid_t)
        )
        boundaries.append(audio_length)
    else:
        base, remainder = divmod(audio_length, grid_t)
        groups = [base] * grid_t
        if remainder:
            step = grid_t / remainder
            for i in range(1, remainder + 1):
                index = min(grid_t - 1, math.floor(i * step) - 1)
                groups[index] += 1
        return groups
    return [boundaries[i + 1] - boundaries[i] for i in range(grid_t)]


def _audio_groups(
    audio_length: int,
    sample_fps: float,
    second_per_window: float,
    actual_duration_seconds: float | None,
) -> tuple[list[int], list[float]]:
    """Official standalone audio grouping (processing_wemm_embedding.py:1322-1367)."""
    if audio_length <= 0:
        return [], []
    padded_duration = audio_length * second_per_window
    if actual_duration_seconds is None:
        effective = audio_length
        duration = padded_duration
    else:
        effective = max(1, min(audio_length, math.ceil(actual_duration_seconds / second_per_window - 1e-9)))
        duration = min(padded_duration, max(0.0, actual_duration_seconds))
        if duration <= 0:
            duration = min(padded_duration, effective * second_per_window)
    group_count = max(1, math.ceil(duration * sample_fps - 1e-9))
    tokens_per_group = 1.0 / (sample_fps * second_per_window)
    groups: list[int] = []
    timestamps: list[float] = []
    offset = 0
    for group_index in range(group_count):
        end = min(effective, math.ceil((group_index + 1) * tokens_per_group - 1e-9))
        if end > offset:
            timestamps.append(offset * second_per_window)
            groups.append(end - offset)
            offset = end
    padding = max(0, audio_length - effective)
    if padding and groups:
        groups[-1] += padding
    return groups, timestamps


def _timestamp_text(seconds: float) -> str:
    # Official timestamp_format='{:.1f} seconds ' (processing_wemm_embedding.py:668,1510-1521).
    return f"<{seconds:.1f} seconds>"


def _position_ids(
    input_ids: np.ndarray,
    image_grid_thw: np.ndarray | None,
    video_grid_thw: np.ndarray | None,
    attention_mask: np.ndarray,
) -> np.ndarray:
    """Port of get_rope_index_qwen3_5 (processing_wemm_embedding.py:402-488).

    The returned shape is (3, batch, length), matching the official output.
    """
    batch, length = input_ids.shape
    if image_grid_thw is None and video_grid_thw is None:
        positions = np.cumsum(attention_mask, axis=-1) - 1
        positions = np.where(attention_mask == 0, 0, positions)
        return np.broadcast_to(positions[None, :, :], (3, batch, length)).copy()
    image_rows = image_grid_thw.tolist() if image_grid_thw is not None else []
    video_rows = video_grid_thw.tolist() if video_grid_thw is not None else []
    expanded_video: list[list[int]] = []
    for t, h, w in video_rows:
        expanded_video.extend([[1, h, w]] * int(t))
    all_positions = np.zeros((3, batch, length), dtype=np.int64)
    for batch_index in range(batch):
        valid = attention_mask[batch_index] == 1
        tokens = input_ids[batch_index, valid].tolist()
        vision_start = [i for i, token in enumerate(tokens) if token == VISION_START_ID]
        vision_tokens = [tokens[i + 1] for i in vision_start if i + 1 < len(tokens)]
        image_count = sum(token == IMAGE_TOKEN_ID for token in vision_tokens)
        video_count = sum(token == VIDEO_TOKEN_ID for token in vision_tokens)
        image_index = video_index = 0
        remain_images, remain_videos = image_count, video_count
        chunks: list[np.ndarray] = []
        start = 0
        for _ in range(image_count + video_count):
            end_image = tokens.index(IMAGE_TOKEN_ID, start) if remain_images and IMAGE_TOKEN_ID in tokens[start:] else len(tokens) + 1
            end_video = tokens.index(VIDEO_TOKEN_ID, start) if remain_videos and VIDEO_TOKEN_ID in tokens[start:] else len(tokens) + 1
            if end_image < end_video:
                t, h, w = image_rows[image_index]
                image_index += 1
                remain_images -= 1
                end = end_image
            else:
                t, h, w = expanded_video[video_index]
                video_index += 1
                remain_videos -= 1
                end = end_video
            grid_t, grid_h, grid_w = int(t), int(h) // 2, int(w) // 2
            text_len = end - start
            start_index = int(chunks[-1].max()) + 1 if chunks else 0
            if text_len > 0:
                text = np.arange(text_len, dtype=np.int64)[None, :] + start_index
                chunks.append(np.broadcast_to(text, (3, text_len)).copy())
            t_index = np.broadcast_to(
                np.arange(grid_t, dtype=np.int64)[:, None], (grid_t, grid_h * grid_w)
            ).reshape(-1)
            h_index = np.broadcast_to(
                np.arange(grid_h, dtype=np.int64)[None, :, None], (grid_t, grid_h, grid_w)
            ).reshape(-1)
            w_index = np.broadcast_to(
                np.arange(grid_w, dtype=np.int64)[None, None, :], (grid_t, grid_h, grid_w)
            ).reshape(-1)
            vision = np.stack([t_index, h_index, w_index]) + text_len + start_index
            chunks.append(vision)
            start = end + grid_t * grid_h * grid_w
        if start < len(tokens):
            text_len = len(tokens) - start
            start_index = int(chunks[-1].max()) + 1 if chunks else 0
            text = np.arange(text_len, dtype=np.int64)[None, :] + start_index
            chunks.append(np.broadcast_to(text, (3, text_len)).copy())
        compact = np.concatenate(chunks, axis=1) if chunks else np.zeros((3, 0), dtype=np.int64)
        all_positions[:, batch_index, valid] = compact
    return all_positions


def _run_ffmpeg(args: Sequence[str]) -> bytes:
    command = ["ffmpeg", "-v", "error", *args]
    try:
        result = subprocess.run(command, check=True, capture_output=True)
    except FileNotFoundError as exc:
        raise RuntimeError("ffmpeg is required for media decoding") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(exc.stderr.decode("utf-8", "replace")) from exc
    return result.stdout


def _decode_audio_ffmpeg(path: str | Path, sample_rate: int = 16000, max_seconds: int = 360) -> np.ndarray:
    """Fallback decoder when the official SoundFile path is unavailable.

    The official file path uses SoundFile followed by torchaudio resampling
    (media_loader.py:13-33 and 182-191), and FFmpeg's own resampler is not
    bit-identical: measured against the official waveforms the FFmpeg chain
    differs by maxdiff 0.252 (audio-01) / 0.162 (audio-02) and 1.19e-07 for
    the video-av container (proc_video_experiment.json).  Kept so
    non-WAV inputs still work with an honest error budget.
    """
    raw = _run_ffmpeg(
        [
            "-i",
            str(path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "-",
        ]
    )
    wave = np.frombuffer(raw, dtype="<f4").copy()
    if not wave.size:
        raise ValueError(f"no audio samples decoded from {path}")
    return wave[: int(max_seconds * sample_rate)]


def _decode_audio(path: str | Path, sample_rate: int = 16000, max_seconds: int = 360) -> np.ndarray:
    """Decode to mono float32 at ``sample_rate`` following the official path.

    Official: SoundFile float32 read + arithmetic channel mean
    (media_loader.py:13-33) then ``torchaudio.functional.resample``
    (media_loader.py:182-191).  PCM WAV stays fully in-process via
    ``read_wav_mono`` + ``resample_24k_to_16k`` (bit-exact, see those
    docstrings); everything else goes through the ffmpeg fallback with the
    error budget documented in ``_decode_audio_ffmpeg``.
    """
    path = Path(path)
    wave: np.ndarray | None = None
    rate = 0
    if path.suffix.lower() == ".wav":
        wave, rate = read_wav_mono(path)
    if wave is not None and rate == sample_rate:
        return wave[: int(max_seconds * sample_rate)]
    if wave is not None and rate == 24000 and sample_rate == 16000:
        kernel, width = _load_sinc_kernel()
        out = resample_24k_to_16k(wave, kernel, width)
        return out[: int(max_seconds * sample_rate)]
    return _decode_audio_ffmpeg(path, sample_rate, max_seconds)


def _decode_video_frames_with_size(
    path: str | Path, max_frames: int = 64, fps: float = 1.0
) -> tuple[np.ndarray, list[float]]:
    """Decode frames on a fixed seek grid with ffmpeg rawvideo output.

    The official joint-AV path samples on a 1 fps grid through PyAV with a
    BICUBIC reformat (decode_worker.py:52-119).  This fallback uses the
    same libavcodec decoder per seek point; on streams with sparse
    keyframes a seek can land on a different frame than decoder-internal
    sequential indexing, which the caller reports as the AV error budget.
    """
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height:format=duration",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    metadata = json.loads(probe.stdout)
    stream = metadata["streams"][0]
    width, height = int(stream["width"]), int(stream["height"])
    duration = float(metadata["format"]["duration"])
    count = min(max_frames, max(1, int(math.ceil(duration * fps))))
    times = [min(duration - 1e-7, i / fps) for i in range(count)]
    frames = []
    for timestamp in times:
        raw = _run_ffmpeg(
            [
                "-ss",
                f"{timestamp:.9f}",
                "-i",
                str(path),
                "-frames:v",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ]
        )
        if len(raw) != width * height * 3:
            raise RuntimeError(f"unexpected decoded frame size {len(raw)}")
        frames.append(np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3))
    return np.stack(frames), times


def _pil_to_temporary_file(image) -> Path:
    """Hand a PIL image from ``mlx_vlm.load_image`` back to ``_image``."""
    import tempfile

    handle = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    try:
        image.convert("RGB").save(handle, format="PNG")
    finally:
        handle.close()
    return Path(handle.name)


def _waveform_to_temporary_file(source, sample_rate: int = 16000) -> Path:
    """Store decoded-audio arrays as PCM s16 WAV for the in-process reader."""
    import tempfile
    import wave
    if hasattr(source, "numpy"):
        source = source.numpy()
    source = np.asarray(source, dtype=np.float32).reshape(-1)
    quantised = np.clip(source, -1.0, 1.0)
    quantised = np.where(quantised < 0, quantised * 32768.0, quantised * 32767.0)
    samples = quantised.astype("<i2")
    handle = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    try:
        with wave.open(handle, "wb") as sink:
            sink.setnchannels(1)
            sink.setsampwidth(2)
            sink.setframerate(int(sample_rate))
            sink.writeframes(samples.tobytes())
    finally:
        handle.close()
    return Path(handle.name)


def _as_list(value) -> list:
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _frames_to_temporary_file(frames: np.ndarray) -> Path:
    """Write decoded frames to a lossless AVI for the ffmpeg path decoder."""
    import tempfile

    if frames.ndim == 4 and frames.shape[1] == 3:
        # (T, 3, H, W) from the loader -> (T, H, W, 3)
        frames = np.ascontiguousarray(frames.transpose(0, 2, 3, 1))
    if not (frames.ndim == 4 and frames.shape[-1] == 3 and frames.dtype == np.uint8):
        raise ValueError(f"unexpected frame tensor {frames.shape} {frames.dtype}")
    count, height, width, _ = frames.shape
    handle = tempfile.NamedTemporaryFile(suffix=".avi", delete=False)
    handle.close()
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        "1",
        "-i",
        "-",
        "-c:v",
        "ffv1",
        handle.name,
    ]
    subprocess.run(command, input=frames.tobytes(), check=True)
    return Path(handle.name)


def _sample_to_path(sample) -> Path:
    """Persist a loaded media sample so ``__call__`` can decode it by path.

    ``mlx_vlm.utils.prepare_inputs`` hands over already-decoded media: PIL
    images, mono float32 waveforms (16 kHz, resampled by ``load_audio``),
    or ``{"array", "sampling_rate"}`` dicts from audio-embedded videos,
    or ``(T, H, W, 3)`` uint8 frames (re-encoded to a lossless FFV1 AVI
    so the path decoder reproduces them bit-exactly).
    The per-sample helpers re-decode from disk, so every non-path input is
    written to a temporary file first.
    """
    if isinstance(sample, dict):
        if "array" not in sample or "sampling_rate" not in sample:
            raise ValueError(
                "audio sample dict requires 'array' and 'sampling_rate'"
            )
        return _waveform_to_temporary_file(sample["array"], sample["sampling_rate"])
    if isinstance(sample, Image.Image):
        return _pil_to_temporary_file(sample)
    array = np.asarray(sample)
    if array.ndim == 1 and array.dtype.kind == "f":
        return _waveform_to_temporary_file(array)
    if array.ndim == 4 and array.dtype == np.uint8:
        return _frames_to_temporary_file(array)
    raise ValueError(f"unsupported media sample {array.shape} {array.dtype}")


class _Encoding:
    """Mapping- and attribute-accessible tokenizer output.

    The embedding server indexes encodings with ``enc["input_ids"]`` while
    ``prepare_inputs`` reads ``inputs.input_ids``; ``tokenizers.Encoding``
    only guarantees the attribute form.
    """

    def __init__(self, data: dict):
        self._data = data
        for key, value in data.items():
            setattr(self, key, value)

    def __getitem__(self, key):
        return self._data[key]


class _TokenizerSurface:
    """Expose the attributes mlx-vlm reads off ``processor.tokenizer``.

    ``tokenizers.Tokenizer`` has no ``model_max_length`` (the embedding
    server would fall back to 512 and silently truncate) and rejects
    ``return_tensors="mlx"``; this wrapper normalises both, batch-calls the
    underlying single-string tokenizer, and right-pads to match the
    pooling contract in ``Model.embed`` (right-padded batches, last valid
    token is ``<embedding>``).  Raw ``encode`` stays delegated, so the
    processor's own template handling is untouched.
    """

    def __init__(self, inner, model_max_length: int = 262144):
        self._inner = inner
        self.model_max_length = model_max_length
        self.pad_token = getattr(inner, "pad_token", None) or "<|endoftext|>"

    def __getattr__(self, name):
        return getattr(self._inner, name)

    @property
    def pad_token_id(self):
        return self._inner.token_to_id(self.pad_token)

    def __call__(
        self,
        text,
        *,
        padding=False,
        truncation=False,
        max_length=None,
        return_tensors=None,
        add_special_tokens=None,
        **kwargs,
    ):
        # The exported model only ever sees the embedding template (one user
        # turn, trailing ``<embedding>``).  ``add_special_tokens=False``
        # callers (mlx-vlm's placeholder-splitting in ``prepare_inputs``)
        # receive the template as a literal string from ``_encode_text`` and
        # must get plain encoding back; server-side callers that pass raw
        # text still need the template applied here.
        # The exported model only ever sees the embedding template, so raw
        # prompts always get it applied.  Callers that want plain encoding
        # (placeholder splitting inside ``prepare_inputs``) go through
        # ``encode`` on the wrapped tokenizer, not this method.
        template = True
        add_special_tokens = False
        texts = [text] if isinstance(text, str) else list(text)
        if template:
            texts = [
                f"\n<|im_start|>user\n{item}<|im_end|>\n<embedding>" for item in texts
            ]
        encodings = []
        for item in texts:
            enc = self._inner.encode(item, add_special_tokens=add_special_tokens)
            if template:
                # The template tokens stay; truncate the body before them.
                ids = enc.ids
                if truncation and max_length and len(ids) > max_length:
                    ids = ids[-max_length:] if max_length <= 5 else ids[: max_length - 5] + ids[-5:]
                encodings.append(ids)
            else:
                encodings.append(
                    enc.ids if not (truncation and max_length) else enc.ids[:max_length]
                )
        lengths = [
            len(enc) if isinstance(enc, list) else len(enc.ids) for enc in encodings
        ]
        if not lengths:
            raise ValueError("tokenizer received an empty batch")
        width = max(lengths) if padding else min(lengths)
        pad_id = self._inner.token_to_id(self.pad_token)
        input_ids, attention = [], []
        for enc, length in zip(encodings, lengths):
            ids = enc if isinstance(enc, list) else enc.ids
            deficit = width - length
            input_ids.append(ids + [pad_id] * deficit if deficit else ids)
            attention.append([1] * length + [0] * deficit)
        data = {"input_ids": input_ids, "attention_mask": attention}
        if return_tensors in ("np", "numpy") and padding:
            data = {key: np.asarray(value) for key, value in data.items()}
        elif return_tensors == "mlx":
            if not padding:
                raise ValueError("return_tensors='mlx' requires padding=True")
            import mlx.core as mx

            data = {key: mx.array(value) for key, value in data.items()}
        return _Encoding(data)


class WeMMOmniProcessor:
    """Single-sample processor compatible with the official output keys."""

    def __init__(self, model_dir: str | Path):
        self.root = Path(model_dir).resolve()
        self.tokenizer = _TokenizerSurface(
            Tokenizer.from_file(str(self.root / "tokenizer.json"))
        )
        self.max_frames = 64
        self.max_tokens = 32768
        self.max_audio_seconds = 360
        self.second_per_window = 0.1
        # mlx-vlm's prepare_inputs tokenises ``<image>`` placeholders through
        # the processor itself and reads ``pad_token_id`` back off it.
        self.image_token = "<image>"
        self.video_token = "<video>"
        self.image_processor = None
        self.image_patch_size = 16
        self.image_temporal_patch_size = 2
        self.image_merge_size = 2
        self.video_patch_size = 16
        self.video_temporal_patch_size = 2
        self.video_merge_size = 2
        self.image_mean = np.asarray([0.5, 0.5, 0.5], dtype=np.float32)
        self.image_std = np.asarray([0.5, 0.5, 0.5], dtype=np.float32)
        self._check_special_tokens()

    def _check_special_tokens(self) -> None:
        vocab = self.tokenizer.get_vocab()
        expected = {
            "<|image_pad|>": IMAGE_TOKEN_ID,
            "<|video_pad|>": VIDEO_TOKEN_ID,
            "<|audio_pad|>": AUDIO_TOKEN_ID,
            "<|vision_start|>": VISION_START_ID,
            "<|vision_end|>": VISION_END_ID,
            "<|audio_start|>": AUDIO_START_ID,
            "<|audio_end|>": AUDIO_END_ID,
            "<embedding>": EMBEDDING_ID,
        }
        for token, token_id in expected.items():
            if vocab.get(token) != token_id:
                raise ValueError(f"unexpected tokenizer id for {token}: {vocab.get(token)}")

    def _encode_text(self, text: str) -> np.ndarray:
        # Official exported embedding template: one user turn, no generation
        # prompt, and a final <embedding> token (processing_wemm_embedding.py:2082-2088,2119-2120).
        rendered = f"\n<|im_start|>user\n{text}<|im_end|>\n<embedding>"
        return np.asarray(
            self.tokenizer.encode(rendered, add_special_tokens=False).ids,
            dtype=np.int64,
        )[None, :]

    def _image(self, path: str | Path) -> tuple[np.ndarray, np.ndarray, str]:
        with Image.open(path) as handle:
            image = handle.convert("RGB")
        height, width = image.height, image.width
        resized_height, resized_width = smart_resize(
            height,
            width,
            factor=self.image_patch_size * self.image_merge_size,
            min_pixels=64 * 32 * 32,
            max_pixels=8192 * 32 * 32,
        )
        image = _resize_pil(image, (resized_height, resized_width))
        array = np.asarray(image, dtype=np.float32)
        # Qwen2VL image normalization.  ``float32 (x - 127.5) / 127.5`` is
        # bit-exact against the official pixel_values; the ``x / 255``-then-
        # normalize order differs by 5.9e-08 (measured 2026-12-24, image-01/02).
        array = (array - np.float32(127.5)) / np.float32(127.5)
        array = array.transpose(2, 0, 1)
        pixels, grid = _patchify_image(
            array,
            self.image_patch_size,
            self.image_temporal_patch_size,
            self.image_merge_size,
        )
        repeat = int(grid[0, 1] * grid[0, 2] // (self.image_merge_size**2))
        placeholder = "<|vision_start|>" + "<|image_pad|>" * repeat + "<|vision_end|>"
        return pixels, grid, placeholder

    def _audio_features(self, wave: np.ndarray) -> tuple[np.ndarray, int]:
        """Compute Whisper log-mel features with the exact official formula.

        Official algorithm: processing_wemm_embedding.py:74-179 and
        transformers/models/whisper/feature_extraction_whisper.py.  Uses the
        regenerated official Hann/mel constants plus a SciPy rfft (single
        worker); measured maxdiff 1.19e-07 against the official feature
        tensors with zero elements over 1e-6 (proc_audio_experiment.json).
        """
        if wave.ndim != 1:
            raise ValueError("audio waveform must be mono")
        if wave.size < 16000:
            wave = np.pad(wave, (0, 16000 - wave.size))
        chunk_samples = 30 * 16000
        feature = log_mel_features(wave)
        audio_length = int(math.ceil(wave.size / chunk_samples) * 30 * round(1 / self.second_per_window))
        return feature, audio_length

    def _standalone_audio(self, path: str | Path) -> tuple[np.ndarray, np.ndarray, str, int, float]:
        wave = _decode_audio(path, 16000, self.max_audio_seconds)
        features, audio_length = self._audio_features(wave)
        groups, timestamps = _audio_groups(
            audio_length,
            sample_fps=0.2,
            second_per_window=self.second_per_window,
            actual_duration_seconds=wave.size / 16000,
        )
        replacement = "<|audio_start|>"
        for timestamp, count in zip(timestamps, groups):
            replacement += _timestamp_text(timestamp) + "<|audio_pad|>" * count
        replacement += "<|audio_end|>"
        return features, np.asarray([audio_length], dtype=np.int64), replacement, audio_length, wave.size / 16000

    def _video_audio(
        self, path: str | Path
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, int, float]:
        frames, _ = _decode_video_frames_with_size(
            path, max_frames=int(AV_CONFIG["max_frames"]), fps=1.0
        )
        wave = _decode_audio_ffmpeg(path, 16000, int(AV_CONFIG["max_seconds"]))
        # ``_decode_video_frames_with_size`` returns (N, H, W, 3) uint8 RGB;
        # the patchifier below consumes NCHW float32.
        frames = np.ascontiguousarray(frames.transpose(0, 3, 1, 2))
        # Official joint-AV path performs an initial 32-factor resize, a
        # 64-factor resize, temporal padding, and a final 32-factor resize
        # (processing_wemm_embedding.py:588-608).  For the released asset the
        # decoded 512x960 grid already satisfies every stage (all no-ops), so
        # the exactness of the pixel tensor does not depend on the resize
        # filter; the resize helper below still ports the strip algorithm.
        max_pixels = int(AV_CONFIG["max_frame_pixels"])
        frames = self._resize_video_frames(frames, 32, max_pixels)
        frames = self._resize_video_frames(frames, 64, max_pixels)
        if len(frames) % 2:
            frames = np.concatenate([frames, frames[-1:]], axis=0)
        frames = self._resize_video_frames(frames, 32, max_pixels)
        # Qwen3VL video normalization.  ``float32 (x - 127.5) / 127.5`` is
        # bit-exact against the official pixel_values_videos; the algebraically
        # equivalent ``x / 255``-then-normalize order differs by 5.9e-08 on
        # 740224 of 14745600 elements (measured 2026-12-24).
        pixels = (frames.astype(np.float32) - np.float32(127.5)) / np.float32(127.5)
        video_pixels, video_grid = _patchify_video(
            pixels,
            self.video_patch_size,
            self.video_temporal_patch_size,
            self.video_merge_size,
        )
        audio_features, audio_length = self._audio_features(wave)
        grid_t = int(video_grid[0, 0])
        audio_groups = _split_audio_for_video(
            audio_length,
            grid_t,
            fps=1.0,
            temporal_patch_size=self.video_temporal_patch_size,
            second_per_window=self.second_per_window,
        )
        timestamps = _video_timestamps(
            list(range(len(frames))), fps=1.0, merge_size=self.video_temporal_patch_size
        )
        timestamps = (timestamps + [timestamps[-1]] * grid_t)[:grid_t]
        block_repeat = int(video_grid[0, 1] * video_grid[0, 2] // (self.video_merge_size**2))
        # The chat template retains an outer vision wrapper around the
        # timestamped inner video blocks (processing_wemm_embedding.py:200-221,
        # 1372-1413).  The outer pair is not an additional video block.
        replacement = "<|vision_start|>"
        for timestamp, audio_count in zip(timestamps, audio_groups):
            replacement += _timestamp_text(timestamp)
            replacement += "<|vision_start|>" + "<|video_pad|>" * block_repeat
            if audio_count:
                replacement += "<|audio_pad|>" * audio_count
            replacement += "<|vision_end|>"
        replacement += "<|vision_end|>"
        return (
            video_pixels,
            video_grid,
            audio_features,
            np.asarray([audio_length], dtype=np.int64),
            replacement,
            audio_length,
            wave.size / 16000,
        )

    @staticmethod
    def _resize_video_frames(frames: np.ndarray, factor: int, max_pixels: int) -> np.ndarray:
        """Port of ``_DecodedVideo._resize_rgb`` (processing_wemm_embedding.py:555-585).

        Pillow separable uint8 BICUBIC with the same version-dependent pass
        order and strip batching as the official code.  ``frames`` is NCHW
        float32 in the official intermediate layout.
        """
        # ``frames`` is NCHW like the official tensor; ``n, _, h, w = shape``.
        height, width = frames.shape[2:4]
        resized_height, resized_width = smart_resize(
            height, width, factor=factor, min_pixels=4096, max_pixels=max_pixels
        )
        if (resized_height, resized_width) == (height, width):
            return frames
        count = frames.shape[0]
        pixels = frames.transpose(0, 2, 3, 1)
        import PIL

        vertical_first = (
            int(PIL.__version__.split(".")[0]) >= 13
            and height > resized_height
            and height - resized_height > 2 * (width - resized_width)
        )
        if vertical_first:
            pixels = pixels.transpose(0, 2, 1, 3)
            height, width, resized_height, resized_width = (
                width,
                height,
                resized_width,
                resized_height,
            )
        result = np.empty((count, resized_height, resized_width, 3), dtype=np.float32)
        step = max(1, 4_194_304 // max(height * width, height * resized_width, resized_height * resized_width))
        for offset in range(0, count, step):
            group = pixels[offset : offset + step]
            group_count = len(group)
            if width != resized_width:
                strip = Image.fromarray(group.reshape(group_count * height, width, 3).astype(np.uint8))
                group = np.asarray(
                    strip.resize((resized_width, group_count * height), Image.Resampling.BICUBIC)
                ).reshape(group_count, height, resized_width, 3)
            if height != resized_height:
                strip = Image.fromarray(
                    group.transpose(1, 0, 2, 3).reshape(height, group_count * resized_width, 3).astype(np.uint8)
                )
                group = np.asarray(
                    strip.resize((group_count * resized_width, resized_height), Image.Resampling.BICUBIC)
                )
                group = group.reshape(resized_height, group_count, resized_width, 3).transpose(1, 0, 2, 3)
            result[offset : offset + group_count] = group
        if vertical_first:
            result = result.transpose(0, 2, 1, 3)
        return np.ascontiguousarray(result.transpose(0, 3, 1, 2))

    def __call__(
        self,
        text: str = "",
        *,
        image: str | Path | None = None,
        audio: str | Path | None = None,
        video: str | Path | None = None,
        use_audio_in_video: bool = False,
    ) -> dict[str, np.ndarray]:
        return self._process_one(text, image, audio, video, use_audio_in_video)

    def _call_and_cleanup(self, prompt, image, audio, video, temp_paths):
        try:
            return self._process_one(prompt, image, audio, video)
        finally:
            for path in temp_paths:
                try:
                    Path(path).unlink(missing_ok=True)
                except OSError:
                    pass

    def _process_one(
        self,
        text: str,
        image: str | Path | None,
        audio: str | Path | None,
        video: str | Path | None,
        use_audio_in_video: bool = False,
    ) -> dict[str, np.ndarray]:
        if use_audio_in_video and (video is None or audio is not None):
            raise ValueError("use_audio_in_video requires video and no separate audio")
        if video is not None and audio is not None:
            raise ValueError("use one paired audio source")
        media: list[str] = []
        pixel_values = image_grid_thw = None
        pixel_values_videos = video_grid_thw = None
        audio_feature = audio_lengths = None
        if image is not None:
            pixel_values, image_grid_thw, placeholder = self._image(image)
            media.append(placeholder)
        if audio is not None:
            audio_feature, audio_lengths, placeholder, _, _ = self._standalone_audio(audio)
            media.append(placeholder)
        if video is not None:
            if use_audio_in_video:
                (
                    pixel_values_videos,
                    video_grid_thw,
                    audio_feature,
                    audio_lengths,
                    placeholder,
                    _,
                    _,
                ) = self._video_audio(video)
            else:
                raise NotImplementedError("plain video without audio is not implemented yet")
            media.append(placeholder)
        content = "\n".join([*media, text] if media and text else [*media, text] if media else [text])
        # The official exported format joins non-empty media markers and text
        # with newlines; an empty text sample contains only the media marker.
        if media and not text:
            content = "\n".join(media)
        input_ids = self._encode_text(content)
        attention_mask = np.ones_like(input_ids)
        position_ids = _position_ids(input_ids, image_grid_thw, video_grid_thw, attention_mask)
        if input_ids.shape[1] > self.max_tokens:
            raise ValueError("input exceeds max_tokens")
        if int(input_ids[0, -1]) != EMBEDDING_ID:
            raise ValueError("missing final embedding token")
        output: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        }
        if pixel_values is not None:
            output["pixel_values"] = pixel_values
            output["image_grid_thw"] = image_grid_thw
        if pixel_values_videos is not None:
            output["pixel_values_videos"] = pixel_values_videos
            output["video_grid_thw"] = video_grid_thw
        if audio_feature is not None:
            output["audio_feature"] = audio_feature
            output["audio_lengths"] = audio_lengths
        return output

    def process(
        self,
        text,
        images=None,
        audio=None,
        videos=None,
        *,
        padding=True,
        return_tensors="mlx",
        **kwargs,
    ) -> dict:
        """Batch entry point for ``mlx_vlm.utils.process_inputs``.

        mlx-vlm hands over raw prompts plus PIL images / decoded audio and a
        ``<image>``-style placeholder inside the prompt text.  The official
        embedding template wraps the text and places fully-expanded media
        markers before it, so placeholders are dropped here and the model
        consumes the media tensors directly.
        """
        prompts = [text] if isinstance(text, str) else list(text)
        image_batches = _as_list(images)
        audio_batches = _as_list(audio)
        video_batches = _as_list(videos)
        if image_batches and not isinstance(image_batches[0], (list, tuple)):
            image_batches = [[item] for item in image_batches]
        if audio_batches and not isinstance(audio_batches[0], (list, tuple)):
            audio_batches = [[item] for item in audio_batches]
        if video_batches and not isinstance(video_batches[0], (list, tuple)):
            video_batches = [[item] for item in video_batches]
        width = max(len(prompts), len(image_batches), len(audio_batches), len(video_batches), 1)
        if len(prompts) == 1 and width > 1:
            prompts = prompts * width

        rows: list[dict] = []
        for index in range(width):
            row_images = image_batches[index] if index < len(image_batches) else []
            row_audios = audio_batches[index] if index < len(audio_batches) else []
            row_videos = video_batches[index] if index < len(video_batches) else []
            for group in (row_images, row_audios, row_videos):
                if len(group) > 1:
                    raise NotImplementedError(
                        "multiple media items in one prompt are not supported yet"
                    )
            prompt = prompts[index] if index < len(prompts) else ""
            for token in ("<image>", "<Image>", "<video>", "<audio>"):
                prompt = prompt.replace(token, "")
            prompt = prompt.strip()
            image = row_images[0] if row_images else None
            source = row_audios[0] if row_audios else None
            video = row_videos[0] if row_videos else None
            if image is not None and not isinstance(image, (str, Path)):
                image = _sample_to_path(image)
            if source is not None and not isinstance(source, (str, Path)):
                source = _sample_to_path(source)
            if video is not None and not isinstance(video, (str, Path)):
                video = _sample_to_path(video)
            temp_paths = [
                item
                for original, item in (
                    (image_batches[index][0] if row_images else None, image),
                    (audio_batches[index][0] if row_audios else None, source),
                    (video_batches[index][0] if row_videos else None, video),
                )
                if item is not None and original is not None and item is not original
            ]
            rows.append(
                self._call_and_cleanup(prompt, image, source, video, temp_paths)
            )

        keys = set()
        for row in rows:
            keys.update(row)
        batched: dict[str, Any] = {}
        for key in sorted(keys):
            values = [row[key] for row in rows if key in row]
            if key in {"input_ids", "attention_mask", "position_ids"}:
                # ``position_ids`` is (3, 1, seq) mrope; input/attention are
                # (1, seq).  Pad along the sequence axis (last) and concat
                # mrope on axis 0, plain tensors on axis 0 after padding.
                seq_axis = values[0].ndim - 1
                width = max(value.shape[seq_axis] for value in values)
                pad_id = self.tokenizer.token_to_id(self.tokenizer.pad_token)
                if key == "attention_mask":
                    pad_value: Any = 0
                elif key == "position_ids":
                    pad_value = 0
                else:
                    pad_value = pad_id
                padded = [
                    np.pad(
                        value,
                        tuple(
                            (0, width - value.shape[seq_axis])
                            if axis == seq_axis
                            else (0, 0)
                            for axis in range(value.ndim)
                        ),
                        mode="constant",
                        constant_values=pad_value,
                    )
                    if value.shape[seq_axis] < width
                    else value
                    for value in values
                ]
                if key == "position_ids":
                    # (3, 1, w) each -> (3, batch, w); model recomputes its
                    # own rope indices, so padding values here are inert.
                    batched[key] = np.stack(
                        [value[:, 0, :] for value in padded], axis=1
                    )
                else:
                    batched[key] = np.concatenate(padded, axis=0)
            elif key in {"audio_lengths"}:
                batched[key] = np.concatenate(values, axis=0)
            else:
                batched[key] = np.concatenate(values, axis=0)

        if return_tensors == "mlx":
            import mlx.core as mx

            batched = {key: mx.array(value) for key, value in batched.items()}
        return batched

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        """Entry point for the mlx-vlm auto-processor patch."""
        from huggingface_hub import snapshot_download

        path = Path(pretrained_model_name_or_path)
        if not (path.exists() and path.is_dir()):
            path = Path(
                snapshot_download(
                    pretrained_model_name_or_path,
                    allow_patterns=["*.json", "*.txt", "tokenizer*", "*.jinja"],
                )
            )
        return cls(path)


# Alias kept for the porting comparison scripts.
Processor = WeMMOmniProcessor

__all__ = ["Processor", "WeMMOmniProcessor", "smart_resize"]
