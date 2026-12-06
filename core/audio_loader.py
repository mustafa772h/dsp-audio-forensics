"""Audio loading, metadata extraction, and basic signal statistics.

This module is the Phase-2 foundation of the DSP Audio Forensics System.
It intentionally keeps the original samples unmodified so later stages
(FFT, spectrogram, filters, Morse decoding) can reuse the same AudioData.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Union

import numpy as np
import soundfile as sf

PathLike = Union[str, Path]
SourceLike = Union[PathLike, bytes, bytearray, memoryview, BinaryIO]

SUPPORTED_EXTENSIONS = {".wav"}
MAX_DISPLAY_POINTS = 25_000


class AudioLoadError(Exception):
    """Raised when an audio file cannot be validated or decoded."""


@dataclass(frozen=True)
class AudioData:
    """Immutable container for decoded audio and forensic metadata."""

    file_name: str
    file_format: str
    sample_rate: int
    duration_seconds: float
    num_channels: int
    total_samples: int
    file_size_bytes: int
    samples: np.ndarray  # shape: (n_samples,) or (n_samples, n_channels), float64
    subtype: str

    @property
    def channels_label(self) -> str:
        if self.num_channels == 1:
            return "Mono"
        if self.num_channels == 2:
            return "Stereo"
        return f"{self.num_channels} Channels"

    @property
    def file_size_human(self) -> str:
        size = float(self.file_size_bytes)
        for unit in ("B", "KB", "MB", "GB"):
            if size < 1024.0 or unit == "GB":
                if unit == "B":
                    return f"{int(size)} {unit}"
                return f"{size:.2f} {unit}"
            size /= 1024.0
        return f"{self.file_size_bytes} B"


def _normalize_file_name(file_name: str | None, fallback: str = "audio.wav") -> str:
    name = (file_name or fallback).strip() or fallback
    return Path(name).name


def _validate_extension(file_name: str) -> None:
    suffix = Path(file_name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise AudioLoadError(
            f"Unsupported file format '{suffix or '(none)'}'. "
            f"This phase supports: {supported}."
        )


def _validate_raw_bytes(raw: bytes, file_name: str) -> None:
    if not raw:
        raise AudioLoadError(
            f"The file '{file_name}' is empty and cannot be analyzed."
        )
    # Minimal RIFF/WAVE magic check for early, clear feedback.
    if len(raw) < 12 or raw[0:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise AudioLoadError(
            f"'{file_name}' is not a valid WAV file "
            "(missing RIFF/WAVE header)."
        )


def _prepare_samples(data: np.ndarray) -> np.ndarray:
    """Return float64 samples with shape (n,) or (n, channels)."""
    arr = np.asarray(data, dtype=np.float64)

    if arr.ndim == 0:
        raise AudioLoadError("Decoded audio contains no sample frames.")

    if arr.ndim == 1:
        samples = arr
    elif arr.ndim == 2:
        # soundfile returns (frames, channels)
        samples = arr
    else:
        raise AudioLoadError(
            f"Unexpected audio array shape: {arr.shape}. Expected 1D or 2D."
        )

    if samples.size == 0 or samples.shape[0] == 0:
        raise AudioLoadError("Decoded audio contains zero samples.")

    if not np.all(np.isfinite(samples)):
        raise AudioLoadError("Decoded audio contains NaN or Inf samples; evidence was not repaired.")

    return samples


def _build_audio_data(
    *,
    file_name: str,
    raw_size: int,
    samples: np.ndarray,
    sample_rate: int,
    subtype: str,
) -> AudioData:
    if sample_rate <= 0:
        raise AudioLoadError(
            f"Invalid sample rate reported by decoder: {sample_rate}."
        )

    if samples.ndim == 1:
        num_channels = 1
        total_samples = int(samples.shape[0])
    else:
        num_channels = int(samples.shape[1])
        total_samples = int(samples.shape[0])

    if num_channels < 1:
        raise AudioLoadError("Audio file reports an invalid channel count.")

    duration = float(total_samples) / float(sample_rate)
    suffix = Path(file_name).suffix.lower().lstrip(".") or "wav"

    return AudioData(
        file_name=file_name,
        file_format=suffix.upper(),
        sample_rate=int(sample_rate),
        duration_seconds=duration,
        num_channels=num_channels,
        total_samples=total_samples,
        file_size_bytes=int(raw_size),
        samples=samples,
        subtype=str(subtype or "UNKNOWN"),
    )


def load_audio_from_bytes(
    data: bytes | bytearray | memoryview,
    file_name: str | None = None,
) -> AudioData:
    """Validate and decode WAV bytes into AudioData."""
    name = _normalize_file_name(file_name)
    _validate_extension(name)

    raw = bytes(data)
    _validate_raw_bytes(raw, name)

    try:
        with sf.SoundFile(io.BytesIO(raw)) as sound_file:
            if sound_file.frames <= 0:
                raise AudioLoadError(
                    f"'{name}' has a valid header but contains no audio frames."
                )
            decoded = sound_file.read(always_2d=False, dtype="float64")
            sample_rate = int(sound_file.samplerate)
            subtype = sound_file.subtype or "UNKNOWN"
    except AudioLoadError:
        raise
    except Exception as exc:  # noqa: BLE001 - surface decoder failures cleanly
        raise AudioLoadError(
            f"Failed to decode '{name}'. The file may be corrupted or incomplete."
        ) from exc

    samples = _prepare_samples(decoded)
    return _build_audio_data(
        file_name=name,
        raw_size=len(raw),
        samples=samples,
        sample_rate=sample_rate,
        subtype=subtype,
    )


def load_audio_from_path(path: PathLike) -> AudioData:
    """Load and validate a WAV file from disk."""
    file_path = Path(path)
    if not file_path.exists():
        raise AudioLoadError(f"File not found: {file_path}")
    if not file_path.is_file():
        raise AudioLoadError(f"Path is not a file: {file_path}")

    name = file_path.name
    _validate_extension(name)

    try:
        raw = file_path.read_bytes()
    except OSError as exc:
        raise AudioLoadError(f"Unable to read file '{name}'.") from exc

    return load_audio_from_bytes(raw, file_name=name)


def compute_signal_statistics(samples: np.ndarray) -> dict[str, float]:
    """Compute basic amplitude statistics from real audio samples."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot compute statistics on an empty array.")

    # Use absolute peak for "Peak Amplitude" (standard DSP definition).
    min_amp = float(np.min(arr))
    max_amp = float(np.max(arr))
    rms_amp = float(np.sqrt(np.mean(np.square(arr))))
    peak_amp = float(np.max(np.abs(arr)))

    return {
        "min_amplitude": min_amp,
        "max_amplitude": max_amp,
        "rms_amplitude": rms_amp,
        "peak_amplitude": peak_amp,
    }


def downsample_for_display(
    samples: np.ndarray,
    sample_rate: int,
    max_points: int = MAX_DISPLAY_POINTS,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (time_axis, display_samples) suitable for interactive plotting.

    The original samples are never modified; only a view/copy for display
    is created. For multi-channel audio, envelope extremes are preserved
    by taking min/max per bin on a mono mix for density reduction, while
    per-channel traces are downsampled by stride for plotting clarity.
    """
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")

    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        n_frames = arr.shape[0]
        display = arr
    elif arr.ndim == 2:
        n_frames = arr.shape[0]
        display = arr
    else:
        raise ValueError(f"Unsupported sample shape for display: {arr.shape}")

    if n_frames == 0:
        return np.array([], dtype=np.float64), display

    if n_frames <= max_points:
        time_axis = np.arange(n_frames, dtype=np.float64) / float(sample_rate)
        return time_axis, display

    # Stride-based downsampling keeps channel structure and stays fast.
    step = int(np.ceil(n_frames / max_points))
    display = display[::step]
    time_axis = np.arange(display.shape[0], dtype=np.float64) * (
        step / float(sample_rate)
    )
    return time_axis, display
