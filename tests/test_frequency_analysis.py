"""Unit tests for FFT and Spectrogram analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from core.audio_loader import load_audio_from_path
from core.frequency_analysis import (
    ChannelMode,
    FrequencyAnalysisError,
    compute_fft_spectrum,
    compute_spectrogram,
    select_channel,
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"


def _sine(
    freq: float,
    *,
    sample_rate: int = 44100,
    duration: float = 1.0,
    amplitude: float = 0.5,
    phase: float = 0.0,
) -> np.ndarray:
    n = int(sample_rate * duration)
    t = np.arange(n, dtype=np.float64) / sample_rate
    return amplitude * np.sin(2 * np.pi * freq * t + phase)


def test_dominant_frequency_440hz_demo_sample() -> None:
    audio = load_audio_from_path(SAMPLES / "demo_tone_440hz.wav")
    original = audio.samples.copy()

    result = compute_fft_spectrum(
        audio.samples,
        audio.sample_rate,
        channel=ChannelMode.MONO,
    )

    assert result.dominant_frequency_hz is not None
    # Tolerance tied to FFT bin resolution (+ parabolic interpolation margin).
    tol = max(2.0 * result.frequency_resolution_hz, 2.0)
    assert result.dominant_frequency_hz == pytest.approx(440.0, abs=tol)
    np.testing.assert_array_equal(audio.samples, original)


def test_two_tone_signal_detects_stronger_peak() -> None:
    sr = 16000
    # Stronger 1000 Hz tone + weaker 250 Hz tone.
    x = _sine(1000.0, sample_rate=sr, duration=1.0, amplitude=0.7) + _sine(
        250.0, sample_rate=sr, duration=1.0, amplitude=0.25
    )
    result = compute_fft_spectrum(x, sr, channel=ChannelMode.MONO)
    assert result.dominant_frequency_hz is not None
    tol = max(2.0 * result.frequency_resolution_hz, 3.0)
    assert result.dominant_frequency_hz == pytest.approx(1000.0, abs=tol)

    # Confirm both tones produce local spectral energy.
    mag = result.magnitude_linear
    freqs = result.frequencies_hz

    def local_peak(target: float) -> float:
        band = (freqs > target - 20) & (freqs < target + 20)
        assert np.any(band)
        return float(np.max(mag[band]))

    assert local_peak(1000.0) > local_peak(250.0)


def test_silent_signal_has_no_dominant_frequency() -> None:
    sr = 8000
    silence = np.zeros(sr, dtype=np.float64)
    result = compute_fft_spectrum(silence, sr, channel=ChannelMode.MONO)
    assert result.is_silent is True
    assert result.dominant_frequency_hz is None


def test_stereo_channels_different_dominant_frequencies() -> None:
    sr = 22050
    left = _sine(440.0, sample_rate=sr, duration=0.8, amplitude=0.5)
    right = _sine(880.0, sample_rate=sr, duration=0.8, amplitude=0.5)
    stereo = np.column_stack([left, right])
    original = stereo.copy()

    left_fft = compute_fft_spectrum(stereo, sr, channel=ChannelMode.LEFT)
    right_fft = compute_fft_spectrum(stereo, sr, channel=ChannelMode.RIGHT)
    mix_fft = compute_fft_spectrum(stereo, sr, channel=ChannelMode.MIX)

    assert left_fft.dominant_frequency_hz == pytest.approx(
        440.0, abs=max(3.0, 2 * left_fft.frequency_resolution_hz)
    )
    assert right_fft.dominant_frequency_hz == pytest.approx(
        880.0, abs=max(3.0, 2 * right_fft.frequency_resolution_hz)
    )
    assert mix_fft.dominant_frequency_hz is not None
    np.testing.assert_array_equal(stereo, original)


def test_very_short_signal_fft_and_spectrogram_safe() -> None:
    sr = 44100
    short = _sine(1000.0, sample_rate=sr, duration=0.005, amplitude=0.4)  # ~220 samples
    fft = compute_fft_spectrum(short, sr, channel=ChannelMode.MONO)
    assert fft.segment_length_samples == short.size
    assert fft.frequencies_hz.ndim == 1
    assert fft.magnitude_linear.shape == fft.frequencies_hz.shape

    spec = compute_spectrogram(short, sr, channel=ChannelMode.MONO, nperseg=2048)
    assert spec.nperseg <= short.size
    assert spec.magnitude_db.ndim == 2
    assert spec.frequencies_hz.shape[0] == spec.magnitude_db.shape[0]
    assert spec.times_s.shape[0] == spec.magnitude_db.shape[1]


def test_stft_axes_dimensions() -> None:
    sr = 16000
    x = _sine(500.0, sample_rate=sr, duration=0.5, amplitude=0.3)
    nperseg = 512
    noverlap = 256
    spec = compute_spectrogram(
        x,
        sr,
        channel=ChannelMode.MONO,
        nperseg=nperseg,
        noverlap=noverlap,
    )
    assert spec.nperseg == nperseg
    assert spec.noverlap == noverlap
    assert spec.hop_length == nperseg - noverlap
    assert spec.magnitude_db.shape == (
        spec.frequencies_hz.shape[0],
        spec.times_s.shape[0],
    )
    assert spec.frequencies_hz[0] == pytest.approx(0.0)
    assert spec.frequencies_hz[-1] <= sr / 2.0 + 1e-6
    assert np.all(np.diff(spec.times_s) >= -1e-12)


def test_fft_and_spectrogram_do_not_mutate_original() -> None:
    sr = 16000
    x = _sine(300.0, sample_rate=sr, duration=0.4, amplitude=0.55)
    stereo = np.column_stack([x, -0.5 * x])
    before = stereo.copy()

    _ = compute_fft_spectrum(stereo, sr, channel=ChannelMode.MIX, start_s=0.05, end_s=0.35)
    _ = compute_spectrogram(stereo, sr, channel=ChannelMode.LEFT, nperseg=1024, overlap_ratio=0.75)

    np.testing.assert_array_equal(stereo, before)
    # Channel selection also must not mutate.
    _ = select_channel(stereo, ChannelMode.RIGHT, copy=True)
    np.testing.assert_array_equal(stereo, before)


def test_fft_time_segment_changes_resolution() -> None:
    sr = 8000
    x = _sine(440.0, sample_rate=sr, duration=1.0, amplitude=0.5)
    full = compute_fft_spectrum(x, sr, channel=ChannelMode.MONO)
    part = compute_fft_spectrum(x, sr, channel=ChannelMode.MONO, start_s=0.0, end_s=0.25)
    assert part.segment_length_samples < full.segment_length_samples
    assert part.frequency_resolution_hz > full.frequency_resolution_hz


def test_invalid_segment_raises() -> None:
    x = np.zeros(1000, dtype=np.float64)
    with pytest.raises(FrequencyAnalysisError):
        compute_fft_spectrum(x, 8000, start_s=0.5, end_s=0.1)


def test_select_channel_mono_rejects_right() -> None:
    mono = np.zeros(100, dtype=np.float64)
    with pytest.raises(FrequencyAnalysisError):
        select_channel(mono, ChannelMode.RIGHT)


def test_demo_sample_written_roundtrip_optional(tmp_path: Path) -> None:
    """Sanity: synthesize 440 Hz and recover it near 440."""
    sr = 44100
    path = tmp_path / "tone440.wav"
    sf.write(path, _sine(440.0, sample_rate=sr, duration=1.0, amplitude=0.4), sr)
    audio = load_audio_from_path(path)
    result = compute_fft_spectrum(audio.samples, audio.sample_rate)
    assert result.dominant_frequency_hz == pytest.approx(
        440.0, abs=max(2.0, 2 * result.frequency_resolution_hz)
    )
