"""DSP audio processing: reverse, digital filters, varispeed, WAV export.

All operations return new arrays. Input sample buffers are never mutated.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
import soundfile as sf
from scipy import signal

MIN_FILTER_ORDER = 1
MAX_FILTER_ORDER = 10
MIN_NOTCH_Q = 1.0
MAX_NOTCH_Q = 100.0
# sosfiltfilt padlen roughly 3 * (2*order); require a practical minimum length.
MIN_SAMPLES_FOR_ZERO_PHASE = 16

SPEED_FACTORS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
MIN_GAIN = 0.0
MAX_GAIN = 8.0


class ProcessingError(ValueError):
    """Invalid parameters or unsupported signal for audio processing."""


class ProcessingOperation(str, Enum):
    REVERSE = "reverse"
    LOWPASS = "lowpass"
    HIGHPASS = "highpass"
    BANDPASS = "bandpass"
    NOTCH = "notch"
    SPEED = "speed"
    GAIN = "gain"
    SPECTRAL_REDUCTION = "spectral_reduction"


@dataclass(frozen=True)
class ProcessedAudio:
    """Result of a single non-destructive processing operation."""

    samples: np.ndarray
    sample_rate: int
    operation: ProcessingOperation
    parameters: dict[str, Any] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    @property
    def num_channels(self) -> int:
        if self.samples.ndim == 1:
            return 1
        return int(self.samples.shape[1])

    @property
    def duration_seconds(self) -> float:
        n = int(self.samples.shape[0])
        return float(n) / float(self.sample_rate) if self.sample_rate > 0 else 0.0

    @property
    def total_samples(self) -> int:
        return int(self.samples.shape[0])


def _as_float_samples(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim not in (1, 2):
        raise ProcessingError(f"Unsupported sample shape: {arr.shape}")
    if arr.size == 0 or arr.shape[0] == 0:
        raise ProcessingError("Cannot process an empty audio buffer.")
    if not np.all(np.isfinite(arr)):
        raise ProcessingError("Input samples contain NaN or Inf values.")
    return arr


def _copy_samples(samples: np.ndarray) -> np.ndarray:
    return _as_float_samples(samples).copy()


def _validate_sample_rate(sample_rate: int) -> int:
    sr = int(sample_rate)
    if sr <= 0:
        raise ProcessingError("sample_rate must be positive.")
    return sr


def _nyquist(sample_rate: int) -> float:
    return float(sample_rate) / 2.0


def _validate_order(order: int) -> int:
    order_i = int(order)
    if order_i < MIN_FILTER_ORDER or order_i > MAX_FILTER_ORDER:
        raise ProcessingError(
            f"Filter order must be between {MIN_FILTER_ORDER} and {MAX_FILTER_ORDER}."
        )
    return order_i


def _validate_cutoff(cutoff_hz: float, sample_rate: int, *, label: str = "Cutoff") -> float:
    nyq = _nyquist(sample_rate)
    fc = float(cutoff_hz)
    if not np.isfinite(fc):
        raise ProcessingError(f"{label} frequency must be finite.")
    if fc <= 0.0:
        raise ProcessingError(f"{label} frequency must be > 0 Hz.")
    if fc >= nyq:
        raise ProcessingError(
            f"{label} frequency ({fc:.2f} Hz) must be below Nyquist ({nyq:.2f} Hz)."
        )
    return fc


def _ensure_finite(samples: np.ndarray, *, context: str) -> np.ndarray:
    out = np.asarray(samples, dtype=np.float64)
    if not np.all(np.isfinite(out)):
        raise ProcessingError(
            f"{context} produced non-finite samples (NaN/Inf). "
            "Try a lower filter order or a longer signal."
        )
    return out


def _sosfiltfilt_min_length(sos: np.ndarray) -> int:
    """Minimum sample count required by SciPy sosfiltfilt default padding."""
    # Mirrors scipy.signal.sosfiltfilt padlen default:
    # ntaps = 2 * n_sections + 1 - zeros on b/a; edge = 3 * ntaps
    n_sections = int(sos.shape[0])
    ntaps = 2 * n_sections + 1
    ntaps -= min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum()))
    padlen = 3 * ntaps
    return padlen + 1


def _apply_sos_zero_phase(samples: np.ndarray, sos: np.ndarray) -> np.ndarray:
    """Zero-phase SOS filtering along the time axis for mono or multi-channel."""
    x = _copy_samples(samples)
    n = int(x.shape[0])
    min_len = max(MIN_SAMPLES_FOR_ZERO_PHASE, _sosfiltfilt_min_length(sos))
    if n < min_len:
        raise ProcessingError(
            f"Signal too short for zero-phase filtering "
            f"({n} samples; need at least {min_len})."
        )

    try:
        filtered = signal.sosfiltfilt(sos, x, axis=0)
    except ValueError as exc:
        raise ProcessingError(f"Filter application failed: {exc}") from exc

    return _ensure_finite(filtered, context="Filtering")


def reverse_audio(samples: np.ndarray, sample_rate: int) -> ProcessedAudio:
    """Reverse chronological sample order. Channels stay aligned."""
    sr = _validate_sample_rate(sample_rate)
    x = _copy_samples(samples)
    reversed_x = np.flip(x, axis=0).copy()
    return ProcessedAudio(
        samples=reversed_x,
        sample_rate=sr,
        operation=ProcessingOperation.REVERSE,
        parameters={"axis": 0},
        notes=("Samples reversed in time; channel order preserved.",),
    )


def apply_lowpass(
    samples: np.ndarray,
    sample_rate: int,
    cutoff_hz: float,
    order: int = 4,
) -> ProcessedAudio:
    """Butterworth low-pass (SOS + sosfiltfilt)."""
    sr = _validate_sample_rate(sample_rate)
    order_i = _validate_order(order)
    fc = _validate_cutoff(cutoff_hz, sr, label="Low-pass cutoff")
    sos = signal.butter(order_i, fc, btype="lowpass", fs=sr, output="sos")
    y = _apply_sos_zero_phase(samples, sos)
    return ProcessedAudio(
        samples=y,
        sample_rate=sr,
        operation=ProcessingOperation.LOWPASS,
        parameters={
            "cutoff_hz": fc,
            "order": order_i,
            "design": "butterworth_sos",
            "filtering": "sosfiltfilt_zero_phase",
        },
        notes=(
            "Attenuates content above the cutoff. May also remove useful high-frequency detail.",
            "Filtering cannot eliminate all noise types.",
        ),
    )


def apply_highpass(
    samples: np.ndarray,
    sample_rate: int,
    cutoff_hz: float,
    order: int = 4,
) -> ProcessedAudio:
    """Butterworth high-pass (SOS + sosfiltfilt)."""
    sr = _validate_sample_rate(sample_rate)
    order_i = _validate_order(order)
    fc = _validate_cutoff(cutoff_hz, sr, label="High-pass cutoff")
    sos = signal.butter(order_i, fc, btype="highpass", fs=sr, output="sos")
    y = _apply_sos_zero_phase(samples, sos)
    return ProcessedAudio(
        samples=y,
        sample_rate=sr,
        operation=ProcessingOperation.HIGHPASS,
        parameters={
            "cutoff_hz": fc,
            "order": order_i,
            "design": "butterworth_sos",
            "filtering": "sosfiltfilt_zero_phase",
        },
        notes=(
            "Attenuates content below the cutoff. May also remove useful low-frequency content.",
            "Filtering cannot eliminate all noise types.",
        ),
    )


def apply_bandpass(
    samples: np.ndarray,
    sample_rate: int,
    low_hz: float,
    high_hz: float,
    order: int = 4,
) -> ProcessedAudio:
    """Butterworth band-pass (SOS + sosfiltfilt)."""
    sr = _validate_sample_rate(sample_rate)
    order_i = _validate_order(order)
    f_lo = _validate_cutoff(low_hz, sr, label="Band-pass lower cutoff")
    f_hi = _validate_cutoff(high_hz, sr, label="Band-pass upper cutoff")
    if f_hi <= f_lo:
        raise ProcessingError("Band-pass upper cutoff must be greater than lower cutoff.")
    sos = signal.butter(order_i, [f_lo, f_hi], btype="bandpass", fs=sr, output="sos")
    y = _apply_sos_zero_phase(samples, sos)
    return ProcessedAudio(
        samples=y,
        sample_rate=sr,
        operation=ProcessingOperation.BANDPASS,
        parameters={
            "low_hz": f_lo,
            "high_hz": f_hi,
            "order": order_i,
            "design": "butterworth_sos",
            "filtering": "sosfiltfilt_zero_phase",
        },
        notes=(
            "Preserves an in-band region while attenuating outside it.",
            "Filtering cannot eliminate all noise types.",
        ),
    )


def apply_notch(
    samples: np.ndarray,
    sample_rate: int,
    center_hz: float,
    q: float = 30.0,
) -> ProcessedAudio:
    """IIR notch filter (zero-phase via sosfiltfilt) for narrowband interference."""
    sr = _validate_sample_rate(sample_rate)
    fc = _validate_cutoff(center_hz, sr, label="Notch center")
    q_val = float(q)
    if not np.isfinite(q_val) or q_val < MIN_NOTCH_Q or q_val > MAX_NOTCH_Q:
        raise ProcessingError(
            f"Notch Q must be between {MIN_NOTCH_Q} and {MAX_NOTCH_Q}."
        )

    b, a = signal.iirnotch(w0=fc, Q=q_val, fs=sr)
    sos = signal.tf2sos(b, a)
    y = _apply_sos_zero_phase(samples, sos)
    return ProcessedAudio(
        samples=y,
        sample_rate=sr,
        operation=ProcessingOperation.NOTCH,
        parameters={
            "center_hz": fc,
            "q": q_val,
            "design": "iirnotch_sos",
            "filtering": "sosfiltfilt_zero_phase",
        },
        notes=(
            "Attenuates a narrow band around the center frequency (e.g. 50/60 Hz hum).",
            "Useful content near the notch may also be reduced.",
        ),
    )


def change_playback_speed(
    samples: np.ndarray,
    sample_rate: int,
    speed_factor: float,
) -> ProcessedAudio:
    """Varispeed resampling: speed change also shifts pitch.

    Output keeps the original sample rate. Faster speed => fewer samples
    (shorter duration); slower speed => more samples (longer duration).
    """
    sr = _validate_sample_rate(sample_rate)
    factor = float(speed_factor)
    if not np.isfinite(factor) or factor <= 0.0:
        raise ProcessingError("speed_factor must be a positive finite value.")

    # Accept common UI factors; allow nearby floats for tests.
    nearest = min(SPEED_FACTORS, key=lambda f: abs(f - factor))
    if abs(nearest - factor) > 1e-9 and factor not in SPEED_FACTORS:
        # Still allow arbitrary positive factors for flexibility, but warn via notes.
        pass

    x = _copy_samples(samples)
    n = int(x.shape[0])
    new_n = max(1, int(round(n / factor)))

    if abs(factor - 1.0) < 1e-12 or new_n == n:
        y = x
    else:
        y = signal.resample(x, new_n, axis=0)
        y = _ensure_finite(y, context="Speed resampling")

    notes = (
        "Varispeed processing: changing speed also changes pitch.",
        "This is not pitch-preserving time-stretching.",
    )
    return ProcessedAudio(
        samples=np.asarray(y, dtype=np.float64),
        sample_rate=sr,
        operation=ProcessingOperation.SPEED,
        parameters={
            "speed_factor": factor,
            "input_samples": n,
            "output_samples": int(y.shape[0]),
            "method": "scipy.signal.resample",
            "pitch_shift": True,
        },
        notes=notes,
    )


def apply_gain(
    samples: np.ndarray,
    sample_rate: int,
    gain: float,
) -> ProcessedAudio:
    """Scale amplitude: y[n] = G * x[n]. Does not clip or normalize the result."""
    sr = _validate_sample_rate(sample_rate)
    g = float(gain)
    if not np.isfinite(g):
        raise ProcessingError("Gain must be a finite number.")
    if g < MIN_GAIN or g > MAX_GAIN:
        raise ProcessingError(
            f"Gain must be between {MIN_GAIN} and {MAX_GAIN} (inclusive)."
        )

    x = _copy_samples(samples)
    y = x * g
    y = _ensure_finite(y, context="Gain scaling")

    orig_peak = float(np.max(np.abs(x))) if x.size else 0.0
    proc_peak = float(np.max(np.abs(y))) if y.size else 0.0
    orig_rms = float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0
    proc_rms = float(np.sqrt(np.mean(np.square(y)))) if y.size else 0.0
    clipping_risk = proc_peak > 1.0 + 1e-12

    notes = (
        "Amplitude scaling: y[n] = G × x[n]. This is not noise reduction.",
        "Samples are not clipped or peak-normalized after gain.",
    )
    if clipping_risk:
        notes = notes + (
            "Processed peak exceeds 1.0 FS. PCM_16 export would clip; "
            "use 32-bit float WAV or explicit peak normalization.",
        )

    return ProcessedAudio(
        samples=y,
        sample_rate=sr,
        operation=ProcessingOperation.GAIN,
        parameters={
            "gain": g,
            "original_peak": orig_peak,
            "processed_peak": proc_peak,
            "original_rms": orig_rms,
            "processed_rms": proc_rms,
            "clipping_risk": clipping_risk,
        },
        notes=notes,
    )


def export_wav_bytes(
    samples: np.ndarray,
    sample_rate: int,
    *,
    subtype: str | None = None,
    clip_pcm: bool = False,
    peak_normalize: bool = False,
) -> bytes:
    """Encode samples to an in-memory WAV. Does not touch any on-disk original.

    Auto selection uses PCM_16 within normalized full scale and FLOAT otherwise.
    Explicit integer PCM refuses over-range data unless clipping or normalization
    is explicitly requested. Analytical samples are never modified.
    """
    sr = _validate_sample_rate(sample_rate)
    x = _copy_samples(samples)
    peak = float(np.max(np.abs(x))) if x.size else 0.0

    if peak_normalize:
        if peak > 0.0:
            x = x / peak
        peak = float(np.max(np.abs(x))) if x.size else 0.0

    kind = (subtype or ("FLOAT" if peak > 1.0 else "PCM_16")).upper()
    if kind == "FLOAT" and peak > float(np.finfo(np.float32).max):
        raise ProcessingError("Samples exceed the finite FLOAT32 WAV range.")

    if kind.startswith("PCM") and peak > 1.0:
        if not clip_pcm:
            raise ProcessingError(
                "Sample peak exceeds 1.0 FS and cannot be stored as integer PCM "
                "without clipping. Export as 32-bit float WAV or enable explicit "
                "peak normalization."
            )
        x = np.clip(x, -1.0, 1.0)

    buf = io.BytesIO()
    try:
        sf.write(buf, x, sr, format="WAV", subtype=kind)
    except Exception as exc:  # noqa: BLE001
        raise ProcessingError(f"Failed to encode WAV: {exc}") from exc

    data = buf.getvalue()
    if not data:
        raise ProcessingError("WAV export produced an empty buffer.")
    return data


@dataclass(frozen=True)
class AudioExport:
    """Download evidence and an independently scaled listening preview."""

    wav_bytes: bytes
    preview_wav: bytes
    subtype: str
    preview_normalized: bool


def prepare_audio_export(
    samples: np.ndarray, sample_rate: int, *, peak_normalize: bool = False,
) -> AudioExport:
    x = _as_float_samples(samples)
    peak = float(np.max(np.abs(x)))
    normalize = bool(peak_normalize and peak > 1.0)
    subtype = "PCM_16" if normalize or peak <= 1.0 else "FLOAT"
    wav = export_wav_bytes(x, sample_rate, subtype=subtype, peak_normalize=normalize)
    preview = (export_wav_bytes(x, sample_rate, subtype="PCM_16", peak_normalize=True)
               if peak > 1.0 else wav)
    return AudioExport(wav, preview,
                       "PCM_16 (peak-normalized)" if normalize else subtype,
                       peak > 1.0)


def process_audio(
    samples: np.ndarray,
    sample_rate: int,
    operation: ProcessingOperation | str,
    **params: Any,
) -> ProcessedAudio:
    """Dispatch a single processing operation by name."""
    op = ProcessingOperation(operation)
    if op == ProcessingOperation.SPECTRAL_REDUCTION:
        from .noise_reduction import spectral_noise_reduce
        return spectral_noise_reduce(samples, sample_rate, **params)
    if op == ProcessingOperation.REVERSE:
        return reverse_audio(samples, sample_rate)
    if op == ProcessingOperation.LOWPASS:
        return apply_lowpass(
            samples,
            sample_rate,
            cutoff_hz=float(params["cutoff_hz"]),
            order=int(params.get("order", 4)),
        )
    if op == ProcessingOperation.HIGHPASS:
        return apply_highpass(
            samples,
            sample_rate,
            cutoff_hz=float(params["cutoff_hz"]),
            order=int(params.get("order", 4)),
        )
    if op == ProcessingOperation.BANDPASS:
        return apply_bandpass(
            samples,
            sample_rate,
            low_hz=float(params["low_hz"]),
            high_hz=float(params["high_hz"]),
            order=int(params.get("order", 4)),
        )
    if op == ProcessingOperation.NOTCH:
        return apply_notch(
            samples,
            sample_rate,
            center_hz=float(params["center_hz"]),
            q=float(params.get("q", 30.0)),
        )
    if op == ProcessingOperation.SPEED:
        return change_playback_speed(
            samples,
            sample_rate,
            speed_factor=float(params["speed_factor"]),
        )
    if op == ProcessingOperation.GAIN:
        return apply_gain(
            samples,
            sample_rate,
            gain=float(params["gain"]),
        )
    raise ProcessingError(f"Unsupported operation: {op}")
