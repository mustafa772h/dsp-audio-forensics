"""Unit tests for amplitude gain control."""

from __future__ import annotations

import numpy as np
import pytest

from core.audio_loader import load_audio_from_bytes
from core.audio_processing import (
    ProcessingError,
    apply_gain,
    export_wav_bytes,
)


def _sine(freq: float, *, sample_rate: int = 16000, duration: float = 0.25, amp: float = 0.4) -> np.ndarray:
    n = int(sample_rate * duration)
    t = np.arange(n, dtype=np.float64) / sample_rate
    return amp * np.sin(2 * np.pi * freq * t)


def test_gain_one_preserves_input() -> None:
    x = _sine(440.0)
    out = apply_gain(x, 16000, 1.0)
    np.testing.assert_allclose(out.samples, x, atol=1e-15)
    assert out.sample_rate == 16000
    assert out.duration_seconds == pytest.approx(len(x) / 16000)


def test_gain_two_doubles_amplitude() -> None:
    x = _sine(440.0, amp=0.3)
    out = apply_gain(x, 16000, 2.0)
    np.testing.assert_allclose(out.samples, 2.0 * x, atol=1e-15)
    assert out.parameters["processed_peak"] == pytest.approx(2.0 * out.parameters["original_peak"])


def test_gain_half_halves_amplitude() -> None:
    x = _sine(440.0, amp=0.5)
    out = apply_gain(x, 16000, 0.5)
    np.testing.assert_allclose(out.samples, 0.5 * x, atol=1e-15)


def test_gain_zero_is_silence() -> None:
    x = _sine(440.0)
    out = apply_gain(x, 16000, 0.0)
    assert np.all(out.samples == 0.0)
    assert out.parameters["processed_peak"] == 0.0
    assert out.parameters["processed_rms"] == 0.0


def test_gain_mono_and_stereo() -> None:
    sr = 16000
    mono = _sine(500.0)
    stereo = np.column_stack([mono, 0.5 * mono])
    g = 1.5
    m = apply_gain(mono, sr, g)
    s = apply_gain(stereo, sr, g)
    assert m.samples.ndim == 1
    assert s.samples.ndim == 2
    assert s.samples.shape == stereo.shape
    np.testing.assert_allclose(s.samples[:, 0], g * stereo[:, 0])
    np.testing.assert_allclose(s.samples[:, 1], g * stereo[:, 1])


def test_gain_does_not_mutate_original() -> None:
    stereo = np.column_stack([_sine(300.0), _sine(400.0)])
    before = stereo.copy()
    _ = apply_gain(stereo, 16000, 3.0)
    np.testing.assert_array_equal(stereo, before)


def test_invalid_gain_rejected() -> None:
    x = _sine(440.0)
    with pytest.raises(ProcessingError):
        apply_gain(x, 16000, -0.1)
    with pytest.raises(ProcessingError):
        apply_gain(x, 16000, 9.0)
    with pytest.raises(ProcessingError):
        apply_gain(x, 16000, float("nan"))
    with pytest.raises(ProcessingError):
        apply_gain(x, 16000, float("inf"))


def test_gain_does_not_silently_clip() -> None:
    x = _sine(440.0, amp=0.8)
    out = apply_gain(x, 16000, 2.0)
    peak = float(np.max(np.abs(out.samples)))
    assert peak > 1.0
    assert out.parameters["clipping_risk"] is True
    np.testing.assert_allclose(out.samples, 2.0 * x)
    # Integer PCM without clip flag must fail rather than silently clip.
    with pytest.raises(ProcessingError, match="clipping"):
        export_wav_bytes(out.samples, 16000, subtype="PCM_16", clip_pcm=False)


def test_gain_float_wav_export_reload() -> None:
    x = _sine(440.0, amp=0.7)
    out = apply_gain(x, 16000, 2.0)
    wav = export_wav_bytes(out.samples, 16000, subtype="FLOAT", clip_pcm=False)
    loaded = load_audio_from_bytes(wav, file_name="gain.wav")
    assert loaded.sample_rate == 16000
    assert loaded.num_channels == 1
    np.testing.assert_allclose(loaded.samples, out.samples, atol=1e-6)
    assert float(np.max(np.abs(loaded.samples))) > 1.0
