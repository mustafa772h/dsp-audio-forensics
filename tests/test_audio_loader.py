"""Unit tests for core audio loading and statistics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from core.audio_loader import (
    AudioLoadError,
    compute_signal_statistics,
    downsample_for_display,
    load_audio_from_bytes,
    load_audio_from_path,
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"


def _write_sine_wav(
    path: Path,
    *,
    sample_rate: int = 16000,
    duration: float = 0.5,
    channels: int = 1,
    freq: float = 440.0,
    amplitude: float = 0.5,
) -> np.ndarray:
    n = int(sample_rate * duration)
    t = np.arange(n, dtype=np.float64) / sample_rate
    mono = amplitude * np.sin(2 * np.pi * freq * t)
    if channels == 1:
        data = mono
    else:
        data = np.column_stack([mono * (1.0 - 0.1 * ch) for ch in range(channels)])
    sf.write(path, data, sample_rate, subtype="PCM_16")
    return data


@pytest.fixture(scope="module")
def mono_wav(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("audio") / "mono_tone.wav"
    _write_sine_wav(path, channels=1)
    return path


@pytest.fixture(scope="module")
def stereo_wav(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("audio") / "stereo_tone.wav"
    _write_sine_wav(path, channels=2, sample_rate=22050, duration=0.25)
    return path


def test_load_mono_metadata_and_stats(mono_wav: Path) -> None:
    audio = load_audio_from_path(mono_wav)

    assert audio.file_name == "mono_tone.wav"
    assert audio.file_format == "WAV"
    assert audio.sample_rate == 16000
    assert audio.num_channels == 1
    assert audio.channels_label == "Mono"
    assert audio.total_samples == 8000
    assert abs(audio.duration_seconds - 0.5) < 1e-6
    assert audio.file_size_bytes > 0
    assert audio.samples.ndim == 1

    stats = compute_signal_statistics(audio.samples)
    assert stats["min_amplitude"] < 0
    assert stats["max_amplitude"] > 0
    assert stats["peak_amplitude"] == pytest.approx(
        max(abs(stats["min_amplitude"]), abs(stats["max_amplitude"]))
    )
    assert stats["rms_amplitude"] > 0


def test_load_stereo(stereo_wav: Path) -> None:
    audio = load_audio_from_path(stereo_wav)
    assert audio.num_channels == 2
    assert audio.channels_label == "Stereo"
    assert audio.sample_rate == 22050
    assert audio.samples.ndim == 2
    assert audio.samples.shape[1] == 2


def test_load_from_bytes_matches_path(mono_wav: Path) -> None:
    from_path = load_audio_from_path(mono_wav)
    from_bytes = load_audio_from_bytes(mono_wav.read_bytes(), file_name=mono_wav.name)

    assert from_bytes.sample_rate == from_path.sample_rate
    assert from_bytes.num_channels == from_path.num_channels
    assert from_bytes.total_samples == from_path.total_samples
    np.testing.assert_allclose(from_bytes.samples, from_path.samples, atol=1e-7)


def test_reject_empty_file() -> None:
    with pytest.raises(AudioLoadError, match="empty"):
        load_audio_from_bytes(b"", file_name="empty.wav")


def test_reject_invalid_header() -> None:
    with pytest.raises(AudioLoadError, match="not a valid WAV"):
        load_audio_from_bytes(b"NOT_A_WAV_FILE_CONTENT", file_name="bad.wav")


def test_reject_non_wav_extension(tmp_path: Path) -> None:
    path = tmp_path / "tone.mp3"
    path.write_bytes(b"RIFF....WAVE....")
    with pytest.raises(AudioLoadError, match="Unsupported"):
        load_audio_from_path(path)


def test_reject_missing_file(tmp_path: Path) -> None:
    with pytest.raises(AudioLoadError, match="File not found"):
        load_audio_from_path(tmp_path / "missing.wav")


def test_corrupted_wav_does_not_crash(tmp_path: Path) -> None:
    # Valid magic, truncated / nonsense payload.
    corrupt = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 20
    path = tmp_path / "corrupt.wav"
    path.write_bytes(corrupt)
    with pytest.raises(AudioLoadError):
        load_audio_from_path(path)


def test_downsample_for_display_preserves_shape() -> None:
    sr = 48_000
    n = 200_000
    mono = np.linspace(-1, 1, n, dtype=np.float64)
    t, d = downsample_for_display(mono, sr, max_points=5_000)
    assert len(t) == len(d)
    assert len(d) <= 5_000
    # Original untouched
    assert mono.shape == (n,)

    stereo = np.column_stack([mono, -mono])
    t2, d2 = downsample_for_display(stereo, sr, max_points=5_000)
    assert d2.ndim == 2
    assert d2.shape[1] == 2
    assert len(t2) == d2.shape[0]


def test_sample_fixture_exists() -> None:
    sample = SAMPLES / "demo_tone_440hz.wav"
    assert sample.exists(), "Expected generated sample WAV in samples/"
    audio = load_audio_from_path(sample)
    assert audio.sample_rate == 44100
    assert audio.num_channels in (1, 2)
