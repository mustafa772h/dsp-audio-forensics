"""Unit tests for audio processing (reverse, filters, speed, export)."""

from __future__ import annotations

import numpy as np
import pytest

from core.audio_loader import load_audio_from_bytes
from core.audio_processing import (
    ProcessingError,
    apply_bandpass,
    apply_highpass,
    apply_lowpass,
    apply_notch,
    change_playback_speed,
    export_wav_bytes,
    reverse_audio,
)
from core.frequency_analysis import ChannelMode, compute_fft_spectrum


def _sine(
    freq: float,
    *,
    sample_rate: int = 16000,
    duration: float = 1.0,
    amplitude: float = 0.5,
) -> np.ndarray:
    n = int(sample_rate * duration)
    t = np.arange(n, dtype=np.float64) / sample_rate
    return amplitude * np.sin(2 * np.pi * freq * t)


def _tone_magnitude(samples: np.ndarray, sample_rate: int, freq: float, band: float = 30.0) -> float:
    fft = compute_fft_spectrum(samples, sample_rate, channel=ChannelMode.MONO)
    mask = (fft.frequencies_hz >= freq - band) & (fft.frequencies_hz <= freq + band)
    assert np.any(mask), f"No FFT bins near {freq} Hz"
    return float(np.max(fft.magnitude_linear[mask]))


def test_reverse_mono() -> None:
    x = np.arange(8, dtype=np.float64)
    out = reverse_audio(x, 8000)
    np.testing.assert_array_equal(out.samples, x[::-1])
    assert out.sample_rate == 8000
    assert out.num_channels == 1


def test_reverse_stereo_preserves_channel_alignment() -> None:
    left = np.array([1.0, 2.0, 3.0, 4.0])
    right = np.array([10.0, 20.0, 30.0, 40.0])
    stereo = np.column_stack([left, right])
    out = reverse_audio(stereo, 16000)
    np.testing.assert_array_equal(out.samples[:, 0], left[::-1])
    np.testing.assert_array_equal(out.samples[:, 1], right[::-1])
    # Channel order must not swap.
    assert out.samples[0, 0] == 4.0
    assert out.samples[0, 1] == 40.0


def test_double_reverse_restores_original() -> None:
    x = _sine(440.0, sample_rate=16000, duration=0.3)
    once = reverse_audio(x, 16000)
    twice = reverse_audio(once.samples, 16000)
    np.testing.assert_allclose(twice.samples, x, atol=1e-12)


def test_lowpass_attenuates_high_tone() -> None:
    sr = 16000
    x = _sine(440.0, sample_rate=sr, amplitude=0.5) + _sine(
        3000.0, sample_rate=sr, amplitude=0.5
    )
    before_low = _tone_magnitude(x, sr, 440.0)
    before_high = _tone_magnitude(x, sr, 3000.0)
    filtered = apply_lowpass(x, sr, cutoff_hz=1000.0, order=6)
    after_low = _tone_magnitude(filtered.samples, sr, 440.0)
    after_high = _tone_magnitude(filtered.samples, sr, 3000.0)

    assert after_high < 0.15 * before_high
    assert after_low > 0.5 * before_low


def test_highpass_attenuates_low_tone() -> None:
    sr = 16000
    x = _sine(200.0, sample_rate=sr, amplitude=0.5) + _sine(
        3000.0, sample_rate=sr, amplitude=0.5
    )
    before_low = _tone_magnitude(x, sr, 200.0)
    before_high = _tone_magnitude(x, sr, 3000.0)
    filtered = apply_highpass(x, sr, cutoff_hz=1000.0, order=6)
    after_low = _tone_magnitude(filtered.samples, sr, 200.0)
    after_high = _tone_magnitude(filtered.samples, sr, 3000.0)

    assert after_low < 0.15 * before_low
    assert after_high > 0.5 * before_high


def test_bandpass_preserves_in_band_tone() -> None:
    sr = 16000
    x = (
        _sine(200.0, sample_rate=sr, amplitude=0.45)
        + _sine(1000.0, sample_rate=sr, amplitude=0.45)
        + _sine(3500.0, sample_rate=sr, amplitude=0.45)
    )
    before_mid = _tone_magnitude(x, sr, 1000.0)
    before_low = _tone_magnitude(x, sr, 200.0)
    before_high = _tone_magnitude(x, sr, 3500.0)

    filtered = apply_bandpass(x, sr, low_hz=700.0, high_hz=1400.0, order=4)
    after_mid = _tone_magnitude(filtered.samples, sr, 1000.0)
    after_low = _tone_magnitude(filtered.samples, sr, 200.0)
    after_high = _tone_magnitude(filtered.samples, sr, 3500.0)

    assert after_mid > 0.45 * before_mid
    assert after_low < 0.2 * before_low
    assert after_high < 0.2 * before_high


def test_notch_attenuates_interference_tone() -> None:
    sr = 16000
    x = _sine(440.0, sample_rate=sr, amplitude=0.5) + _sine(
        60.0, sample_rate=sr, amplitude=0.5
    )
    before_hum = _tone_magnitude(x, sr, 60.0, band=10.0)
    before_tone = _tone_magnitude(x, sr, 440.0)
    filtered = apply_notch(x, sr, center_hz=60.0, q=35.0)
    after_hum = _tone_magnitude(filtered.samples, sr, 60.0, band=10.0)
    after_tone = _tone_magnitude(filtered.samples, sr, 440.0)

    assert after_hum < 0.25 * before_hum
    assert after_tone > 0.5 * before_tone


def test_invalid_cutoff_rejected() -> None:
    x = _sine(440.0, sample_rate=8000, duration=0.5)
    with pytest.raises(ProcessingError):
        apply_lowpass(x, 8000, cutoff_hz=5000.0)  # >= Nyquist (4000)
    with pytest.raises(ProcessingError):
        apply_bandpass(x, 8000, low_hz=2000.0, high_hz=1000.0)
    with pytest.raises(ProcessingError):
        apply_highpass(x, 8000, cutoff_hz=0.0)


def test_short_audio_handling() -> None:
    sr = 16000
    short = _sine(1000.0, sample_rate=sr, duration=0.0005)  # 8 samples
    assert short.shape[0] == 8
    # Reverse always works.
    rev = reverse_audio(short, sr)
    assert rev.samples.shape == short.shape

    # Zero-phase filters should raise a clear error rather than crash.
    with pytest.raises(ProcessingError, match="too short"):
        apply_lowpass(short, sr, cutoff_hz=2000.0, order=4)

    # Slightly longer signal should filter safely.
    ok = _sine(1000.0, sample_rate=sr, duration=0.05)
    filtered = apply_lowpass(ok, sr, cutoff_hz=2000.0, order=2)
    assert np.all(np.isfinite(filtered.samples))


def test_speed_change_duration() -> None:
    sr = 16000
    duration = 1.0
    x = _sine(440.0, sample_rate=sr, duration=duration)
    n = x.shape[0]

    fast = change_playback_speed(x, sr, 2.0)
    slow = change_playback_speed(x, sr, 0.5)
    same = change_playback_speed(x, sr, 1.0)

    assert fast.sample_rate == sr
    assert abs(fast.total_samples - round(n / 2.0)) <= 1
    assert abs(fast.duration_seconds - 0.5) < 0.01

    assert abs(slow.total_samples - round(n / 0.5)) <= 1
    assert abs(slow.duration_seconds - 2.0) < 0.02

    assert same.total_samples == n
    assert same.parameters["pitch_shift"] is True


def test_export_wav_reload() -> None:
    sr = 22050
    stereo = np.column_stack(
        [
            _sine(440.0, sample_rate=sr, duration=0.4, amplitude=0.4),
            _sine(660.0, sample_rate=sr, duration=0.4, amplitude=0.3),
        ]
    )
    wav_bytes = export_wav_bytes(stereo, sr)
    loaded = load_audio_from_bytes(wav_bytes, file_name="processed.wav")
    assert loaded.sample_rate == sr
    assert loaded.num_channels == 2
    assert loaded.samples.ndim == 2
    np.testing.assert_allclose(loaded.samples, stereo, atol=2e-4)


def test_original_immutable() -> None:
    sr = 16000
    x = _sine(500.0, sample_rate=sr, duration=0.4)
    stereo = np.column_stack([x, 0.5 * x])
    before = stereo.copy()

    _ = reverse_audio(stereo, sr)
    _ = apply_lowpass(stereo, sr, cutoff_hz=2000.0, order=4)
    _ = change_playback_speed(stereo, sr, 1.25)
    _ = export_wav_bytes(stereo, sr)

    np.testing.assert_array_equal(stereo, before)


def test_output_finite_and_channel_dims() -> None:
    sr = 16000
    mono = _sine(800.0, sample_rate=sr, duration=0.5)
    stereo = np.column_stack([mono, -mono])

    for src in (mono, stereo):
        for result in (
            reverse_audio(src, sr),
            apply_lowpass(src, sr, 2500.0, 4),
            apply_highpass(src, sr, 300.0, 4),
            apply_bandpass(src, sr, 400.0, 2000.0, 3),
            apply_notch(src, sr, 60.0, 30.0),
            change_playback_speed(src, sr, 1.5),
        ):
            assert np.all(np.isfinite(result.samples))
            if src.ndim == 1:
                assert result.samples.ndim == 1
            else:
                assert result.samples.ndim == 2
                assert result.samples.shape[1] == src.shape[1]
