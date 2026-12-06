"""Unit tests for Mid/Side stereo separation."""

from __future__ import annotations

import numpy as np
import pytest

from core.audio_loader import load_audio_from_bytes
from core.stereo_analysis import (
    StereoAnalysisError,
    StereoComponent,
    export_component_wav,
    reconstruct_from_mid_side,
    separate_stereo,
)


def _tone(freq: float, sr: int = 16000, duration: float = 0.2, amp: float = 0.4) -> np.ndarray:
    t = np.arange(int(sr * duration), dtype=np.float64) / sr
    return amp * np.sin(2 * np.pi * freq * t)


def test_left_channel_extraction() -> None:
    left = _tone(440.0)
    right = _tone(880.0, amp=0.2)
    stereo = np.column_stack([left, right])
    sep = separate_stereo(stereo, 16000)
    np.testing.assert_allclose(sep.left, left)


def test_right_channel_extraction() -> None:
    left = _tone(440.0)
    right = _tone(880.0, amp=0.2)
    stereo = np.column_stack([left, right])
    sep = separate_stereo(stereo, 16000)
    np.testing.assert_allclose(sep.right, right)


def test_mid_calculation() -> None:
    left = np.array([1.0, 0.5, -0.2, 0.0])
    right = np.array([0.0, 0.5, 0.2, 1.0])
    sep = separate_stereo(np.column_stack([left, right]), 8000)
    np.testing.assert_allclose(sep.mid, (left + right) / 2.0)


def test_side_calculation() -> None:
    left = np.array([1.0, 0.5, -0.2, 0.0])
    right = np.array([0.0, 0.5, 0.2, 1.0])
    sep = separate_stereo(np.column_stack([left, right]), 8000)
    np.testing.assert_allclose(sep.side, (left - right) / 2.0)


def test_recover_known_sum_difference_mix() -> None:
    """If L = A+B and R = A-B, Mid recovers A and Side recovers B (scaled)."""
    sr = 16000
    flag1 = _tone(300.0, sr=sr, amp=0.3)
    flag2 = _tone(900.0, sr=sr, amp=0.25)
    left = flag1 + flag2
    right = flag1 - flag2
    stereo = np.column_stack([left, right])
    sep = separate_stereo(stereo, sr)
    np.testing.assert_allclose(sep.mid, flag1, atol=1e-12)
    np.testing.assert_allclose(sep.side, flag2, atol=1e-12)


def test_mid_side_reconstruction() -> None:
    left = _tone(440.0)
    right = _tone(550.0, amp=0.35)
    stereo = np.column_stack([left, right])
    sep = separate_stereo(stereo, 16000)
    rec_l, rec_r = reconstruct_from_mid_side(sep.mid, sep.side)
    np.testing.assert_allclose(rec_l, left, atol=1e-12)
    np.testing.assert_allclose(rec_r, right, atol=1e-12)


def test_mono_rejected() -> None:
    mono = _tone(440.0)
    with pytest.raises(StereoAnalysisError, match="two-channel"):
        separate_stereo(mono, 16000)


def test_more_than_two_channels_rejected() -> None:
    channel = _tone(440.0)
    with pytest.raises(StereoAnalysisError, match="exactly two-channel"):
        separate_stereo(np.column_stack([channel, channel, channel]), 16000)


def test_alignment_and_sample_rate() -> None:
    sr = 22050
    n = 4096
    stereo = np.column_stack([np.linspace(-0.2, 0.2, n), np.linspace(0.1, -0.1, n)])
    sep = separate_stereo(stereo, sr)
    assert sep.sample_rate == sr
    assert sep.left.shape == (n,)
    assert sep.right.shape == (n,)
    assert sep.mid.shape == (n,)
    assert sep.side.shape == (n,)
    assert sep.total_samples == n
    assert sep.duration_seconds == pytest.approx(n / sr)


def test_original_immutable() -> None:
    stereo = np.column_stack([_tone(200.0), _tone(400.0)])
    before = stereo.copy()
    sep = separate_stereo(stereo, 16000)
    np.testing.assert_array_equal(stereo, before)
    sep.left[0] = 99.0
    np.testing.assert_array_equal(stereo, before)


def test_component_wav_export_reload() -> None:
    sr = 16000
    stereo = np.column_stack([_tone(440.0, sr=sr), _tone(660.0, sr=sr, amp=0.2)])
    sep = separate_stereo(stereo, sr)
    wav = export_component_wav(sep, StereoComponent.MID)
    loaded = load_audio_from_bytes(wav, file_name="mid.wav")
    assert loaded.sample_rate == sr
    assert loaded.num_channels == 1
    np.testing.assert_allclose(loaded.samples, sep.mid, atol=2e-4)


def test_silent_channel_correlation_is_none() -> None:
    left = _tone(440.0)
    right = np.zeros_like(left)
    sep = separate_stereo(np.column_stack([left, right]), 16000)
    assert sep.correlation is None
    assert sep.right_rms == pytest.approx(0.0)
