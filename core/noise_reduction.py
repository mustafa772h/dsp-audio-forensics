"""Stationary noise-profile spectral attenuation, with explicit resource planning.

Mean profile STFT power N[f] estimates stationary noise per channel. A bounded
Wiener-like gain sqrt(max(0, 1 - strength*N/P)) is floored at the requested
attenuation and smoothed across frequency/time. Original STFT phase is retained.
Hann windows, 75% overlap, boundary extension and complete padding permit NOLA
reconstruction. Output is trimmed to the exact input frame count. This is not a
speech separator; noise and useful content sharing bins are attenuated together.
"""
from __future__ import annotations

import hashlib
import math
from numbers import Integral, Real
from collections.abc import Mapping

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter

from .audio_processing import ProcessedAudio, ProcessingError, ProcessingOperation

DEFAULT_BUFFER_BYTES = 256 * 1024**2
DEFAULT_WORKING_BYTES = 1024 * 1024**2
SPECTRAL_DEFAULTS = {"nperseg": 1024, "strength": 1.5, "attenuation_db": 18.0,
                     "smooth_frequency_bins": 3, "smooth_time_frames": 5}


def canonical_spectral_parameters(parameters: Mapping) -> dict:
    required = {"noise_start_s", "noise_end_s"}
    unknown = set(parameters) - required - set(SPECTRAL_DEFAULTS)
    missing = required - set(parameters)
    if unknown or missing:
        raise ProcessingError(f"Spectral reduction parameters: missing={sorted(missing)}, "
                              f"unknown={sorted(map(str, unknown))}.")
    values = {**SPECTRAL_DEFAULTS, **parameters}
    integer_bounds = {"nperseg": (32, 8192), "smooth_frequency_bins": (1, 31),
                      "smooth_time_frames": (1, 101)}
    for name, value in values.items():
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ProcessingError(f"{name} must be a finite real number.")
        if name in integer_bounds:
            lower, upper = integer_bounds[name]
            if not isinstance(value, Integral) or not lower <= value <= upper:
                raise ProcessingError(f"{name} must be an integer in [{lower}, {upper}].")
            value = int(value)
            if name == "nperseg" and value % 2:
                raise ProcessingError("nperseg must be even.")
            if name.startswith("smooth_") and value % 2 == 0:
                raise ProcessingError(f"{name} must be odd for symmetric smoothing.")
        else:
            try:
                value = float(value)
            except (ValueError, OverflowError) as exc:
                raise ProcessingError(f"{name} must be finite.") from exc
            if not math.isfinite(value):
                raise ProcessingError(f"{name} must be finite.")
            if name == "strength" and not 0 <= value <= 4:
                raise ProcessingError("strength must be in [0, 4].")
            if name == "attenuation_db" and not 0 <= value <= 60:
                raise ProcessingError("attenuation_db must be in [0, 60].")
        values[name] = value
    if values["noise_start_s"] < 0 or values["noise_end_s"] <= values["noise_start_s"]:
        raise ProcessingError("Noise profile requires 0 <= start < end.")
    return dict(sorted(values.items()))


def profile_indices(frames: int, sample_rate: int, parameters: Mapping) -> tuple[int, int, int]:
    start, end = parameters["noise_start_s"], parameters["noise_end_s"]
    if end > frames / sample_rate:
        raise ProcessingError("Noise profile end exceeds the input signal duration; reselect the interval.")
    first = max(0, min(frames, math.floor(start * sample_rate)))
    last = max(0, min(frames, math.ceil(end * sample_rate)))
    if last - first < 32:
        raise ProcessingError("Noise-only interval must contain at least 32 samples.")
    window = min(parameters["nperseg"], frames, last - first)
    window -= window % 2
    return first, last, window


def estimate_spectral_working_bytes(frames: int, channels: int, nperseg: int) -> int:
    """Planning estimate: three full buffers plus eight per-channel complex grids.

    Channels are processed sequentially. Includes room for profile/target STFT,
    real power/gain arrays, smoothing and ISTFT scratch, not a process-RSS cap.
    """
    hop = nperseg - 3 * nperseg // 4
    columns = math.ceil(frames / hop) + 3
    return 3 * frames * channels * 8 + 8 * (nperseg // 2 + 1) * columns * 16


def spectral_noise_reduce(samples: np.ndarray, sample_rate: int, *,
                          max_buffer_bytes: int = DEFAULT_BUFFER_BYTES,
                          max_working_bytes: int = DEFAULT_WORKING_BYTES, **parameters) -> ProcessedAudio:
    p = canonical_spectral_parameters(parameters)
    if (isinstance(sample_rate, (bool, np.bool_)) or not isinstance(sample_rate, Integral)
            or sample_rate <= 0):
        raise ProcessingError("sample_rate must be a positive integer.")
    raw = np.asarray(samples)
    if raw.ndim not in (1, 2) or raw.size == 0 or raw.dtype.kind not in "fiu":
        raise ProcessingError("Spectral reduction requires non-empty real mono/multichannel samples.")
    frames = raw.shape[0]
    channels = 1 if raw.ndim == 1 else raw.shape[1]
    first, last, window = profile_indices(frames, sample_rate, p)
    size = frames * channels * 8
    estimate = estimate_spectral_working_bytes(frames, channels, window)
    if size > max_buffer_bytes or estimate > max_working_bytes:
        raise ProcessingError(f"Spectral reduction exceeds resource budget: buffer={size}, "
                              f"estimated working bytes={estimate}.")
    x = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ProcessingError("Audio contains NaN or Inf samples; evidence was not repaired.")
    output = np.empty_like(x)
    overlap = 3 * window // 4
    if not signal.check_NOLA("hann", window, overlap):
        raise ProcessingError("STFT settings do not satisfy NOLA reconstruction.")
    minimum_gain = 10 ** (-p["attenuation_db"] / 20)
    speech_fractions = []
    for channel in range(channels):
        source = x if x.ndim == 1 else x[:, channel]
        frequencies, _, profile = signal.stft(source[first:last], fs=sample_rate,
            window="hann", nperseg=window, noverlap=overlap,
            boundary=None, padded=False, scaling="spectrum")
        profile_segments = int(profile.shape[1])
        noise_power = np.mean(np.abs(profile) ** 2, axis=1)
        del profile
        weighted = noise_power.copy()
        weighted[1:-1] *= 2
        total = float(np.sum(weighted))
        fraction = float(np.sum(weighted[(frequencies >= 300) & (frequencies <= 3400)]))
        speech_fractions.append(fraction / total if total > 0 else 0.0)
        _, _, spectrum = signal.stft(source, fs=sample_rate, window="hann",
            nperseg=window, noverlap=overlap, boundary="zeros", padded=True, scaling="spectrum")
        power = np.abs(spectrum) ** 2
        gain = np.sqrt(np.maximum(0, 1 - p["strength"] * noise_power[:, None]
                                 / np.maximum(power, np.finfo(float).tiny)))
        gain = np.maximum(minimum_gain, gain)
        gain = uniform_filter(gain, size=(p["smooth_frequency_bins"], p["smooth_time_frames"]),
                              mode="nearest")
        spectrum *= gain
        _, restored = signal.istft(spectrum, fs=sample_rate, window="hann", nperseg=window,
            noverlap=overlap, boundary=True, input_onesided=True, scaling="spectrum")
        if restored.size < frames:
            raise ProcessingError("ISTFT returned fewer frames than the input.")
        if output.ndim == 1:
            output[:] = restored[:frames]
        else:
            output[:, channel] = restored[:frames]
    if not np.all(np.isfinite(output)):
        raise ProcessingError("Spectral reduction produced non-finite samples.")
    measured = {**p, "algorithm": "profile_power_soft_gain_v1", "effective_nperseg": window,
                "noverlap": overlap, "profile_segment_count": profile_segments, "profile_start_index": first, "profile_end_index": last,
                "profile_sha256": hashlib.sha256(np.ascontiguousarray(x[first:last]).view(np.uint8)).hexdigest(),
                "profile_speech_band_power_fraction": tuple(speech_fractions),
                "input_frames": frames, "output_frames": frames}
    notes = ("Fewer than three profile windows: the noise estimate may be unreliable.",) if profile_segments < 3 else ()
    return ProcessedAudio(output, int(sample_rate), ProcessingOperation.SPECTRAL_REDUCTION, measured,
        ("Noise profile is user-designated, not verified to contain only noise.",
         "Stationary spectral attenuation can damage speech or encoded tones sharing noise frequencies.",
         "No clipping or normalization applied; lower level does not establish better intelligibility.") + notes)
