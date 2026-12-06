"""Read-only candidate tonal-interference measurements, never noise classification.

Welch PSD is the mean of Hann-windowed segment periodograms (density units).
Persistence measures how often a candidate bin exceeds its local spectral median
by a configurable dB threshold. At least three windows are required to report it.
A median PSD background is descriptive, not a clean-reference noise floor or SNR.
Candidates must be at most six Welch bins wide at half linear-power prominence.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy import signal
from scipy.ndimage import median_filter

from .audio_processing import ProcessingError
from .frequency_analysis import (ChannelMode, select_channel, compute_fft_spectrum,
                                 downsample_spectrum_for_display)


@dataclass(frozen=True)
class TonalCandidate:
    frequency_hz: float
    bin_frequency_hz: float
    peak_psd_db: float
    prominence_db: float
    half_prominence_bandwidth_hz: float
    persistence: float | None
    persistent: bool


@dataclass(frozen=True)
class NoiseDiagnostics:
    frequencies_hz: np.ndarray
    psd: np.ndarray
    fft_frequencies_hz: np.ndarray
    fft_magnitude_db: np.ndarray
    times_s: np.ndarray
    spectrogram_frequencies_hz: np.ndarray
    spectrogram_db: np.ndarray
    candidates: tuple[TonalCandidate, ...]
    median_background_psd_db: float | None
    resolution_hz: float
    segment_count: int
    sample_rate: int
    information: str


def _db(power):
    return 10 * np.log10(np.maximum(power, np.finfo(float).tiny))


def analyze_noise(samples, sample_rate: int, *, channel=ChannelMode.MONO,
                  nperseg: int = 2048, prominence_db: float = 12,
                  min_persistence: float = .6, max_candidates: int = 12,
                  max_buffer_bytes: int = 256 * 1024**2,
                  max_working_bytes: int = 1024 * 1024**2) -> NoiseDiagnostics:
    if isinstance(sample_rate, (bool, np.bool_)) or not isinstance(sample_rate, Integral) or sample_rate <= 0:
        raise ProcessingError("sample_rate must be a positive integer.")
    if isinstance(nperseg, bool) or not isinstance(nperseg, Integral) or not 32 <= nperseg <= 8192:
        raise ProcessingError("Diagnostic nperseg must be an integer in [32, 8192].")
    if not np.isfinite(prominence_db) or not 3 <= prominence_db <= 80:
        raise ProcessingError("prominence_db must be in [3, 80].")
    if not np.isfinite(min_persistence) or not 0 <= min_persistence <= 1:
        raise ProcessingError("min_persistence must be in [0, 1].")
    if type(max_candidates) is not int or not 1 <= max_candidates <= 100:
        raise ProcessingError("max_candidates must be an integer in [1, 100].")
    raw = np.asarray(samples)
    if raw.ndim not in (1, 2) or raw.dtype.kind not in "fiu" or (raw.ndim == 2 and raw.shape[1] < 1):
        raise ProcessingError("Noise analysis expects real mono/multichannel audio.")
    n = raw.shape[0]
    window = min(nperseg, n)
    hop = max(1, window // 2)
    bins = window // 2 + 1
    segments = max(0, 1 + (n - window) // hop)
    estimate = 2 * raw.size * 8 + 6 * n * 8 + bins * segments * 8 * 8
    if raw.size * 8 > max_buffer_bytes or estimate > max_working_bytes:
        raise ProcessingError(f"Noise diagnostics exceed resource budget ({estimate} estimated bytes).")
    x = select_channel(raw, channel, copy=False)
    if n < 32:
        return NoiseDiagnostics(np.empty(0), np.empty(0), np.empty(0), np.empty(0),
            np.empty(0), np.empty(0), np.empty((0, 0)), (), None, 0, 0, int(sample_rate),
            "At least 32 samples are needed for meaningful noise diagnostics.")
    # One-sided segment PSDs; averaging is exactly mean Welch with these settings.
    frequencies, times, spectra = signal.spectrogram(x, fs=sample_rate, window="hann",
        nperseg=window, noverlap=window // 2, detrend=False, scaling="density", mode="psd")
    psd = np.mean(spectra, axis=1)
    if not np.all(np.isfinite(psd)):
        raise ProcessingError("PSD produced non-finite values; signal dynamic range is too large.")
    db = _db(psd)
    candidates = []
    silent = not np.any(psd > 0)
    if not silent:
        peaks, properties = signal.find_peaks(db, prominence=prominence_db)
        local = median_filter(db, size=31, mode="nearest")
        widths = signal.peak_widths(psd, peaks, rel_height=.5)[0]
        ranking = sorted(range(len(peaks)), key=lambda j: psd[peaks[j]], reverse=True)
        for j in ranking:
            index = int(peaks[j])
            if db[index] - local[index] < prominence_db or widths[j] > 6:
                continue
            left, right = max(0, index - 15), min(len(psd), index + 16)
            background = np.median(spectra[left:right], axis=0)
            persistence = (float(np.mean(_db(spectra[index]) - _db(background) >= prominence_db))
                           if spectra.shape[1] >= 3 else None)
            offset = 0.0
            if 0 < index < len(db) - 1:
                denominator = db[index - 1] - 2 * db[index] + db[index + 1]
                if abs(denominator) > 1e-12:
                    offset = float(np.clip(.5 * (db[index - 1] - db[index + 1]) / denominator, -.5, .5))
            candidates.append(TonalCandidate(
                float(frequencies[index] + offset * sample_rate / window),
                float(frequencies[index]), float(db[index]), float(properties["prominences"][j]),
                float(widths[j] * sample_rate / window), persistence,
                persistence is not None and persistence >= min_persistence))
            if len(candidates) >= max_candidates:
                break
    fft = compute_fft_spectrum(x, sample_rate)
    ff, fm = downsample_spectrum_for_display(fft.frequencies_hz, fft.magnitude_db)
    step_f = max(1, int(np.ceil(len(frequencies) / 1024)))
    step_t = max(1, int(np.ceil(len(times) / 1500)))
    message = ("Silent signal; no candidate tones or background estimate." if silent else
               "Candidates may be wanted tones. Median spectral background includes useful content; "
               "it is not an SNR measurement. Persistence needs at least three windows.")
    return NoiseDiagnostics(frequencies, psd, ff.copy(), fm.copy(), times[::step_t].copy(), frequencies[::step_f].copy(),
        _db(spectra[::step_f, ::step_t]), tuple(candidates),
        None if silent else float(np.median(db[1:-1])), float(sample_rate / window),
        int(spectra.shape[1]), int(sample_rate), message)


@dataclass(frozen=True)
class BandAttenuation:
    before_power: float
    after_power: float
    attenuation_db: float | None
    lower_hz: float
    upper_hz: float
    resolution_hz: float


def measure_band_attenuation(before, after, sample_rate: int, target_hz: float, *,
                             bandwidth_hz: float, nperseg: int = 2048,
                             channel=ChannelMode.MONO) -> BandAttenuation:
    """Welch power ratio over identical bins, not SNR or subjective quality."""
    if (isinstance(sample_rate, (bool, np.bool_)) or not isinstance(sample_rate, Integral)
            or sample_rate <= 0):
        raise ProcessingError("sample_rate must be a positive integer.")
    if isinstance(nperseg, bool) or not isinstance(nperseg, Integral) or not 32 <= nperseg <= 8192:
        raise ProcessingError("Measurement nperseg must be an integer in [32, 8192].")
    a, b = select_channel(before, channel, copy=False), select_channel(after, channel, copy=False)
    if sample_rate <= 0 or a.shape != b.shape or a.size < 32:
        raise ProcessingError("Attenuation requires aligned signals with at least 32 samples.")
    if not np.isfinite(target_hz) or not 0 < target_hz < sample_rate / 2:
        raise ProcessingError("Target must be within (0, Nyquist).")
    if not np.isfinite(bandwidth_hz) or bandwidth_hz <= 0:
        raise ProcessingError("Measurement bandwidth must be positive and finite.")
    window = min(nperseg, a.size)
    frequencies, pa = signal.welch(a, fs=sample_rate, window="hann", nperseg=window,
                                  noverlap=window // 2, detrend=False, scaling="density")
    _, pb = signal.welch(b, fs=sample_rate, window="hann", nperseg=window,
                        noverlap=window // 2, detrend=False, scaling="density")
    resolution = sample_rate / window
    half_width = max(bandwidth_hz / 2, resolution)
    selected = abs(frequencies - target_hz) <= half_width
    old = float(np.sum(pa[selected]) * resolution)
    new = float(np.sum(pb[selected]) * resolution)
    attenuation = (float(10 * np.log10(old / new)) if old > 0 and new > 0 else None)
    return BandAttenuation(old, new, attenuation, float(frequencies[selected][0]),
                           float(frequencies[selected][-1]), resolution)
