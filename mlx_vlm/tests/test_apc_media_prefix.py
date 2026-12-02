"""Opt-in multimodal prefix reuse: media-aligned boundaries and prefix-scoped media hashes."""

import pytest

from mlx_vlm import apc

IMG = 9  # media placeholder token id used throughout


def _ids():
    # text(0..3) | image A (4..7) | text(8..11) | image B (12..15) | text(16..19)
    return [1, 2, 3, 4] + [IMG] * 4 + [5, 6, 7, 8] + [IMG] * 4 + [10, 11, 12, 13]


def test_strict_gate_is_default(monkeypatch):
    monkeypatch.delenv("MLX_VLM_APC_MEDIA_GATE", raising=False)
    assert apc.apc_media_gate_relaxed() is False
    # strict: a prefix must cover every media placeholder (suffix text-only)
    assert apc.media_safe_prefix_min(_ids(), {IMG}) == 16
    assert apc.adjust_prefix_to_text_suffix_boundary(_ids(), 6, {IMG}) == 16


def test_relaxed_gate_env_and_override(monkeypatch):
    monkeypatch.setenv("MLX_VLM_APC_MEDIA_GATE", "relaxed")
    assert apc.apc_media_gate_relaxed() is True
    assert apc.apc_media_gate_relaxed(False) is False  # explicit pin wins
    assert apc.media_safe_prefix_min(_ids(), {IMG}) == 0
    assert apc.media_safe_prefix_min(_ids(), {IMG}, relaxed=False) == 16


@pytest.mark.parametrize(
    "desired, expected",
    [
        (3, 3),  # text before any image stays put
        (6, 8),  # inside image A -> moved to its end
        (10, 10),  # text between images stays put
        (14, 16),  # inside image B -> moved to its end
    ],
)
def test_relaxed_boundaries_never_split_a_media_span(desired, expected):
    got = apc.adjust_prefix_to_text_suffix_boundary(
        _ids(), desired, {IMG}, relaxed=True
    )
    assert got == expected


def test_relaxed_boundary_falls_back_to_span_start_when_end_overshoots():
    # max_prefix_tokens=14 lies inside image B: the prefix excludes B entirely
    got = apc.adjust_prefix_to_text_suffix_boundary(
        _ids(), 13, {IMG}, max_prefix_tokens=14, relaxed=True
    )
    assert got == 12


def test_scoped_media_hashes_ignore_images_after_the_prefix():
    cached = [(8, 111)]  # entry stored with only image A
    request = [(8, 111), (16, 222)]  # new turn appends image B
    assert apc.media_hashes_match_prefix(request, cached, prefix_len=10) is True


def test_scoped_media_hashes_reject_a_changed_image_inside_the_prefix():
    cached = [(8, 111)]
    request = [(8, 999), (16, 222)]  # image A differs
    assert apc.media_hashes_match_prefix(request, cached, prefix_len=10) is False


def test_scoped_media_hashes_fall_back_when_either_side_is_legacy():
    assert apc.media_hashes_match_prefix(None, [(8, 1)], 10) is None
    assert apc.media_hashes_match_prefix([(8, 1)], None, 10) is None


def test_trim_keeps_only_images_inside_the_checkpoint():
    hashes = [(8, 111), (16, 222)]
    assert apc._trim_media_hashes(hashes, 10) == [(8, 111)]
    assert apc._trim_media_hashes(hashes, 16) == hashes
    assert apc._trim_media_hashes(None, 10) is None


def test_scoped_hash_knob_defaults_off(monkeypatch):
    monkeypatch.delenv("MLX_VLM_APC_PREFIX_SCOPED_MEDIA_HASH", raising=False)
    assert apc.apc_prefix_scoped_media_hash_enabled() is False
    monkeypatch.setenv("MLX_VLM_APC_PREFIX_SCOPED_MEDIA_HASH", "1")
    assert apc.apc_prefix_scoped_media_hash_enabled() is True
