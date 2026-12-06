"""FFT and STFT/Spectrogram analysis for audio forensics.

All transforms operate on copies/views derived from loaded samples.
Original AudioData.samples are never mutated.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

import numpy as np
from scipy import signal

ScaleMode = Literal["linear", "db"]

# Silence / numerical guards
SILENCE_RMS_THRESHOLD = 1e-8
SILENCE_PEAK_THRESHOLD = 1e-8
DB_FLOOR = -120.0
EPS = 1e-12

# Display safety limits (analysis data can be larger; UI may downsample)
MAX_SPECTROGRAM_TIME_BINS = 1_500
MAX_SPECTROGRAM_FREQ_BINS = 1_024
MAX_FFT_DISPLAY_BINS = 32_768


class ChannelMode(str, Enum):
    MONO = "mono"
    LEFT = "left"
    RIGHT = "right"
    MIX = "mix"


class FrequencyAnalysisError(ValueError):
    """Invalid parameters or unsupported signal for frequency analysis."""


@dataclass(frozen=True)
class FFTResult:
    """One-sided FFT magnitude spectrum for a selected segment."""

    frequencies_hz: np.ndarray
    magnitude_linear: np.ndarray
    magnitude_db: np.ndarray
    dominant_frequency_hz: float | None
    dominant_magnitude_linear: float
    sample_rate: int
    segment_start_s: float
    segment_end_s: float
    segment_length_samples: int
    frequency_resolution_hz: float
    window_name: str
    db_reference: float
    is_silent: bool

    def magnitudes(self, scale: ScaleMode = "db") -> np.ndarray:
        if scale == "db":
            return self.magnitude_db
        if scale == "linear":
            return self.magnitude_linear
        raise FrequencyAnalysisError(f"Unsupported scale mode: {scale}")


@dataclass(frozen=True)
class SpectrogramResult:
    """STFT magnitude spectrogram (dB) with time/frequency axes."""

    times_s: np.ndarray
    frequencies_hz: np.ndarray
    magnitude_db: np.ndarray  # shape: (n_freq, n_time)
    sample_rate: int
    nperseg: int
    noverlap: int
    hop_length: int
    window_name: str
    db_reference: float
    is_silent: bool
    display_decimated: bool
    information: str | None = None


def available_channel_modes(num_channels: int) -> list[ChannelMode]:
    if num_channels < 1:
        raise FrequencyAnalysisError("num_channels must be >= 1")
    if num_channels == 1:
        return [ChannelMode.MONO]
    modes = [ChannelMode.LEFT, ChannelMode.RIGHT, ChannelMode.MIX]
    if num_channels > 2:
        # Keep Left/Right as first two channels; Mix averages all.
        return modes
    return modes


def select_channel(
    samples: np.ndarray,
    mode: ChannelMode | str,
    *,
    copy: bool = True,
) -> np.ndarray:
    """Return a 1-D channel view/copy. Never mutates the input array."""
    arr = np.asarray(samples, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise FrequencyAnalysisError("Audio contains NaN or Inf samples; evidence was not repaired.")
    mode_enum = ChannelMode(mode)

    if arr.ndim == 1:
        if mode_enum not in (ChannelMode.MONO, ChannelMode.MIX, ChannelMode.LEFT):
            raise FrequencyAnalysisError(
                f"Channel mode '{mode_enum.value}' is invalid for mono audio."
            )
        return arr.copy() if copy else arr

    if arr.ndim != 2:
        raise FrequencyAnalysisError(f"Unsupported sample shape: {arr.shape}")

    n_ch = arr.shape[1]
    if n_ch < 1:
        raise FrequencyAnalysisError("Audio has no channels.")

    if mode_enum == ChannelMode.MONO:
        if n_ch != 1:
            raise FrequencyAnalysisError("Use left/right/mix for multi-channel audio.")
        selected = arr[:, 0]
    elif mode_enum == ChannelMode.LEFT:
        selected = arr[:, 0]
    elif mode_enum == ChannelMode.RIGHT:
        if n_ch < 2:
            raise FrequencyAnalysisError("Right channel requested but only one channel exists.")
        selected = arr[:, 1]
    elif mode_enum == ChannelMode.MIX:
        selected = np.mean(arr, axis=1)
    else:  # pragma: no cover
        raise FrequencyAnalysisError(f"Unsupported channel mode: {mode_enum}")

    return selected.copy() if copy else selected


def extract_time_segment(
    samples_1d: np.ndarray,
    sample_rate: int,
    start_s: float | None = None,
    end_s: float | None = None,
) -> tuple[np.ndarray, float, float]:
    """Slice a 1-D signal by time. Returns (segment, start_s, end_s)."""
    if sample_rate <= 0:
        raise FrequencyAnalysisError("sample_rate must be positive.")

    x = np.asarray(samples_1d, dtype=np.float64)
    if x.ndim != 1:
        raise FrequencyAnalysisError("extract_time_segment expects a 1-D signal.")
    if x.size == 0:
        raise FrequencyAnalysisError("Cannot extract a segment from an empty signal.")

    duration = x.size / float(sample_rate)
    t0 = 0.0 if start_s is None else float(start_s)
    t1 = duration if end_s is None else float(end_s)

    if not np.isfinite(t0) or not np.isfinite(t1):
        raise FrequencyAnalysisError("Segment bounds must be finite.")
    if t0 < 0:
        raise FrequencyAnalysisError("Segment start cannot be negative.")
    if t1 <= t0:
        raise FrequencyAnalysisError("Segment end must be greater than start.")
    if t0 >= duration:
        raise FrequencyAnalysisError("Segment start is beyond the signal duration.")

    t1 = min(t1, duration)
    i0 = int(np.floor(t0 * sample_rate))
    i1 = int(np.ceil(t1 * sample_rate))
    i0 = max(0, min(i0, x.size))
    i1 = max(i0 + 1, min(i1, x.size))

    segment = x[i0:i1].copy()
    actual_start = i0 / float(sample_rate)
    actual_end = i1 / float(sample_rate)
    return segment, actual_start, actual_end


def _sanitize_real(values: np.ndarray) -> np.ndarray:
    out = np.asarray(values, dtype=np.float64)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out


def _is_silent(signal_1d: np.ndarray) -> bool:
    x = _sanitize_real(signal_1d)
    if x.size == 0:
        return True
    rms = float(np.sqrt(np.mean(np.square(x))))
    peak = float(np.max(np.abs(x)))
    return rms < SILENCE_RMS_THRESHOLD or peak < SILENCE_PEAK_THRESHOLD


def _to_db(magnitude_linear: np.ndarray, reference: float = 1.0) -> np.ndarray:
    ref = float(reference) if reference > 0 else 1.0
    safe = np.maximum(magnitude_linear, EPS)
    db = 20.0 * np.log10(safe / ref)
    return np.maximum(db, DB_FLOOR)


def _parabolic_peak_offset(y_left: float, y_center: float, y_right: float) -> float:
    denom = (y_left - 2.0 * y_center + y_right)
    if abs(denom) < EPS:
        return 0.0
    return 0.5 * (y_left - y_right) / denom


def compute_fft_spectrum(
    samples: np.ndarray,
    sample_rate: int,
    *,
    channel: ChannelMode | str = ChannelMode.MONO,
    start_s: float | None = None,
    end_s: float | None = None,
    db_reference: float = 1.0,
) -> FFTResult:
    """Compute a windowed, one-sided FFT magnitude spectrum.

    Magnitude scaling uses coherent-gain normalization of a Hann window so
    that a unit-amplitude sinusoid peaks near 1.0 in linear scale.
    dB values use: 20 * log10(magnitude / db_reference), floored at -120 dB.
    """
    if sample_rate <= 0:
        raise FrequencyAnalysisError("sample_rate must be positive.")
    if not np.isfinite(db_reference) or db_reference <= 0:
        raise FrequencyAnalysisError("db_reference must be a positive finite value.")

    channel_signal = select_channel(samples, channel, copy=True)
    segment, seg_start, seg_end = extract_time_segment(
        channel_signal, sample_rate, start_s, end_s
    )
    segment = _sanitize_real(segment)
    n = int(segment.size)
    silent = _is_silent(segment)

    if n < 2:
        freqs = np.array([0.0], dtype=np.float64)
        mag = np.array([0.0], dtype=np.float64)
        return FFTResult(
            frequencies_hz=freqs,
            magnitude_linear=mag,
            magnitude_db=_to_db(mag, db_reference),
            dominant_frequency_hz=None,
            dominant_magnitude_linear=0.0,
            sample_rate=int(sample_rate),
            segment_start_s=seg_start,
            segment_end_s=seg_end,
            segment_length_samples=n,
            frequency_resolution_hz=float(sample_rate) if n else float("inf"),
            window_name="hann",
            db_reference=float(db_reference),
            is_silent=True,
        )

    window = signal.windows.hann(n, sym=False).astype(np.float64)
    window_sum = float(np.sum(window))
    if window_sum <= EPS:
        raise FrequencyAnalysisError("Hann window sum is zero; cannot normalize FFT.")

    windowed = segment * window
    spectrum = np.fft.rfft(windowed)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sample_rate))

    # One-sided amplitude spectrum with coherent-gain correction.
    scale = 2.0 / window_sum
    mag = np.abs(spectrum) * scale
    mag[0] *= 0.5  # DC term is not doubled
    if n % 2 == 0 and mag.size > 1:
        mag[-1] *= 0.5  # Nyquist bin is unique for even N
    mag = _sanitize_real(mag)

    freq_res = float(sample_rate) / float(n)
    dominant_freq: float | None = None
    dominant_mag = 0.0

    if not silent and mag.size > 0:
        # Prefer non-DC bins when available for tonal detection.
        search = mag.copy()
        if search.size > 1:
            search[0] = -np.inf
        peak_idx = int(np.argmax(search))
        dominant_mag = float(mag[peak_idx])

        if dominant_mag >= SILENCE_PEAK_THRESHOLD and np.isfinite(dominant_mag):
            if 0 < peak_idx < mag.size - 1:
                delta = _parabolic_peak_offset(
                    float(mag[peak_idx - 1]),
                    float(mag[peak_idx]),
                    float(mag[peak_idx + 1]),
                )
                dominant_freq = float(freqs[peak_idx] + delta * freq_res)
            else:
                dominant_freq = float(freqs[peak_idx])
            # Clamp to valid one-sided range.
            dominant_freq = float(np.clip(dominant_freq, 0.0, sample_rate / 2.0))
        else:
            dominant_freq = None
            dominant_mag = 0.0

    return FFTResult(
        frequencies_hz=freqs.astype(np.float64, copy=False),
        magnitude_linear=mag.astype(np.float64, copy=False),
        magnitude_db=_to_db(mag, db_reference),
        dominant_frequency_hz=dominant_freq,
        dominant_magnitude_linear=dominant_mag,
        sample_rate=int(sample_rate),
        segment_start_s=seg_start,
        segment_end_s=seg_end,
        segment_length_samples=n,
        frequency_resolution_hz=freq_res,
        window_name="hann",
        db_reference=float(db_reference),
        is_silent=silent,
    )


def compute_spectrogram(
    samples: np.ndarray,
    sample_rate: int,
    *,
    channel: ChannelMode | str = ChannelMode.MONO,
    nperseg: int = 2048,
    noverlap: int | None = None,
    overlap_ratio: float | None = 0.5,
    db_reference: float = 1.0,
    max_time_bins: int = MAX_SPECTROGRAM_TIME_BINS,
    max_freq_bins: int = MAX_SPECTROGRAM_FREQ_BINS,
) -> SpectrogramResult:
    """Compute an STFT spectrogram in dB using SciPy.

    For short signals, nperseg is reduced automatically. For large matrices,
    axes are decimated for safe interactive display; source samples are unchanged.
    """
    if sample_rate <= 0:
        raise FrequencyAnalysisError("sample_rate must be positive.")
    if nperseg < 4:
        raise FrequencyAnalysisError("nperseg must be >= 4.")
    if not np.isfinite(db_reference) or db_reference <= 0:
        raise FrequencyAnalysisError("db_reference must be a positive finite value.")
    if max_time_bins < 8 or max_freq_bins < 8:
        raise FrequencyAnalysisError("Display bin limits are too small.")

    x = select_channel(samples, channel, copy=True)
    x = _sanitize_real(x)
    silent = _is_silent(x)
    n = int(x.size)

    if n < 2:
        # No transform was performed: empty axes and zero settings are explicit.
        return SpectrogramResult(
            times_s=np.empty(0), frequencies_hz=np.empty(0),
            magnitude_db=np.empty((0, 0)), sample_rate=int(sample_rate),
            nperseg=0, noverlap=0, hop_length=0, window_name="none",
            db_reference=float(db_reference), is_silent=silent,
            display_decimated=False,
            information="At least two samples are required for an STFT; no transform performed.",
        )

    # Adapt before calculating overlap so SciPy uses exactly these settings.
    effective_nperseg = int(min(nperseg, n))
    if effective_nperseg % 2 == 1 and effective_nperseg > 4:
        effective_nperseg -= 1

    if noverlap is None:
        ratio = 0.5 if overlap_ratio is None else float(overlap_ratio)
        if not 0.0 <= ratio < 1.0:
            raise FrequencyAnalysisError("overlap_ratio must be in [0, 1).")
        effective_noverlap = int(np.floor(ratio * effective_nperseg))
    else:
        effective_noverlap = int(noverlap)

    if effective_noverlap < 0 or effective_noverlap >= effective_nperseg:
        raise FrequencyAnalysisError("noverlap must satisfy 0 <= noverlap < nperseg.")

    hop = effective_nperseg - effective_noverlap

    freqs, times, zxx = signal.stft(
        x,
        fs=float(sample_rate),
        window="hann",
        nperseg=effective_nperseg,
        noverlap=effective_noverlap,
        boundary=None,
        padded=False,
    )

    mag = np.abs(zxx)
    mag = _sanitize_real(mag)
    mag_db = _to_db(mag, db_reference)

    display_decimated = False
    # Decimate for UI memory safety only.
    if mag_db.shape[1] > max_time_bins:
        step_t = int(np.ceil(mag_db.shape[1] / max_time_bins))
        mag_db = mag_db[:, ::step_t]
        times = times[::step_t]
        display_decimated = True
    if mag_db.shape[0] > max_freq_bins:
        step_f = int(np.ceil(mag_db.shape[0] / max_freq_bins))
        mag_db = mag_db[::step_f, :]
        freqs = freqs[::step_f]
        display_decimated = True

    return SpectrogramResult(
        times_s=np.asarray(times, dtype=np.float64),
        frequencies_hz=np.asarray(freqs, dtype=np.float64),
        magnitude_db=np.asarray(mag_db, dtype=np.float64),
        sample_rate=int(sample_rate),
        nperseg=effective_nperseg,
        noverlap=effective_noverlap,
        hop_length=hop,
        window_name="hann",
        db_reference=float(db_reference),
        is_silent=silent,
        display_decimated=display_decimated,
    )


def slice_frequency_range(
    frequencies_hz: np.ndarray,
    values: np.ndarray,
    f_min: float | None = None,
    f_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter spectrum/spectrogram rows by frequency range (inclusive)."""
    freqs = np.asarray(frequencies_hz, dtype=np.float64)
    vals = np.asarray(values)
    if freqs.ndim != 1:
        raise FrequencyAnalysisError("frequencies_hz must be 1-D.")
    if vals.shape[0] != freqs.shape[0]:
        raise FrequencyAnalysisError("values first dimension must match frequencies.")

    lo = float(freqs[0] if f_min is None else f_min)
    hi = float(freqs[-1] if f_max is None else f_max)
    if hi < lo:
        raise FrequencyAnalysisError("f_max must be >= f_min.")

    mask = (freqs >= lo) & (freqs <= hi)
    if not np.any(mask):
        return freqs[:0], vals[:0]
    return freqs[mask], vals[mask]


def downsample_spectrum_for_display(
    frequencies_hz: np.ndarray,
    magnitudes: np.ndarray,
    max_points: int = MAX_FFT_DISPLAY_BINS,
) -> tuple[np.ndarray, np.ndarray]:
    """Stride-downsample an FFT curve for plotting without changing analysis."""
    freqs = np.asarray(frequencies_hz, dtype=np.float64)
    mags = np.asarray(magnitudes, dtype=np.float64)
    if freqs.shape != mags.shape:
        raise FrequencyAnalysisError("Frequency and magnitude arrays must match.")
    if freqs.size <= max_points:
        return freqs, mags
    step = int(np.ceil(freqs.size / max_points))
    return freqs[::step], mags[::step]
