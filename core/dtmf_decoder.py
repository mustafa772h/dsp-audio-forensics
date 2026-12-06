"""DTMF (telephone keypad) tone decoder using Goertzel frequency detection.

DTMF is an *encoding* of keypad symbols as dual tones, not encryption.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .frequency_analysis import ChannelMode, select_channel

DTMF_LOW = (697.0, 770.0, 852.0, 941.0)
DTMF_HIGH = (1209.0, 1336.0, 1477.0, 1633.0)

# Rows = low freqs, cols = high freqs
DTMF_KEYPAD: tuple[tuple[str, ...], ...] = (
    ("1", "2", "3", "A"),
    ("4", "5", "6", "B"),
    ("7", "8", "9", "C"),
    ("*", "0", "#", "D"),
)

DTMF_FREQ_TO_SYMBOL: dict[tuple[float, float], str] = {}
for r, low in enumerate(DTMF_LOW):
    for c, high in enumerate(DTMF_HIGH):
        DTMF_FREQ_TO_SYMBOL[(low, high)] = DTMF_KEYPAD[r][c]

MIN_DTMF_SAMPLE_RATE = 4000  # Nyquist must exceed 1633 Hz comfortably


class DTMFDecodeError(ValueError):
    """Invalid parameters for DTMF decoding."""


@dataclass(frozen=True)
class DTMFToneEvent:
    symbol: str
    start_s: float
    end_s: float
    low_hz: float
    high_hz: float
    confidence: float
    low_power: float
    high_power: float


@dataclass(frozen=True)
class DTMFDecodeResult:
    sequence: str
    events: tuple[DTMFToneEvent, ...]
    channel: str
    window_seconds: float
    hop_seconds: float
    warnings: tuple[str, ...] = ()
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def reliable(self) -> bool:
        return bool(self.sequence)


def _goertzel_power(frame: np.ndarray, sample_rate: int, freq: float) -> float:
    """Normalized Goertzel power at a target frequency."""
    n = frame.size
    if n < 4:
        return 0.0
    k = int(0.5 + (n * freq) / sample_rate)
    w = 2.0 * np.pi * k / n
    coeff = 2.0 * np.cos(w)
    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    for sample in frame:
        s0 = float(sample) + coeff * s1 - s2
        s2 = s1
        s1 = s0
    power = s1 * s1 + s2 * s2 - coeff * s1 * s2
    # Normalize by frame energy / length for comparability
    return float(power) / (n * n)


def _frame_dtmf_decision(
    frame: np.ndarray,
    sample_rate: int,
    *,
    energy_threshold: float,
    twist_db: float = 12.0,
    peak_ratio: float = 1.6,
) -> tuple[str | None, float, float, float, float, float]:
    """Return (symbol, low_f, high_f, low_p, high_p, confidence) or None symbol."""
    rms = float(np.sqrt(np.mean(np.square(frame))))
    if rms < energy_threshold:
        return None, 0.0, 0.0, 0.0, 0.0, 0.0

    low_powers = np.array(
        [_goertzel_power(frame, sample_rate, f) for f in DTMF_LOW], dtype=np.float64
    )
    high_powers = np.array(
        [_goertzel_power(frame, sample_rate, f) for f in DTMF_HIGH], dtype=np.float64
    )

    li = int(np.argmax(low_powers))
    hi = int(np.argmax(high_powers))
    low_p = float(low_powers[li])
    high_p = float(high_powers[hi])
    low_f = DTMF_LOW[li]
    high_f = DTMF_HIGH[hi]

    if low_p <= 0 or high_p <= 0:
        return None, low_f, high_f, low_p, high_p, 0.0

    # Require clear winners within each group.
    low_second = float(np.partition(low_powers, -2)[-2]) if low_powers.size > 1 else 0.0
    high_second = float(np.partition(high_powers, -2)[-2]) if high_powers.size > 1 else 0.0
    if low_second > 0 and low_p < peak_ratio * low_second:
        return None, low_f, high_f, low_p, high_p, 0.0
    if high_second > 0 and high_p < peak_ratio * high_second:
        return None, low_f, high_f, low_p, high_p, 0.0

    # Power ratio uses 10 log10. Keep the documented 12 dB power limit.
    db_diff = abs(10.0 * np.log10(low_p / high_p))
    if db_diff > twist_db:
        return None, low_f, high_f, low_p, high_p, 0.0

    symbol = DTMF_FREQ_TO_SYMBOL.get((low_f, high_f))
    if symbol is None:
        return None, low_f, high_f, low_p, high_p, 0.0

    # Confidence from peak ratios and energy.
    conf = float(
        np.clip(
            0.5 * min(low_p / max(low_second, 1e-18), 4.0) / 4.0
            + 0.5 * min(high_p / max(high_second, 1e-18), 4.0) / 4.0,
            0.0,
            1.0,
        )
    )
    return symbol, low_f, high_f, low_p, high_p, conf


def synthesize_dtmf_sequence(
    sequence: str,
    *,
    sample_rate: int = 8000,
    tone_seconds: float = 0.12,
    gap_seconds: float = 0.08,
    amplitude: float = 0.4,
) -> np.ndarray:
    """Synthesize a mono DTMF sequence for deterministic tests."""
    if sample_rate < MIN_DTMF_SAMPLE_RATE:
        raise DTMFDecodeError(
            f"sample_rate must be >= {MIN_DTMF_SAMPLE_RATE} Hz for DTMF synthesis."
        )
    symbol_to_freqs = {v: k for k, v in DTMF_FREQ_TO_SYMBOL.items()}
    chunks: list[np.ndarray] = []
    for ch in sequence:
        if ch not in symbol_to_freqs:
            raise DTMFDecodeError(f"Unsupported DTMF symbol: {ch!r}")
        low, high = symbol_to_freqs[ch]
        n = max(1, int(round(tone_seconds * sample_rate)))
        t = np.arange(n, dtype=np.float64) / sample_rate
        tone = amplitude * (
            np.sin(2 * np.pi * low * t) + np.sin(2 * np.pi * high * t)
        )
        # Mild edge fade
        fade = min(n // 10, int(0.005 * sample_rate))
        if fade > 0:
            tone[:fade] *= np.linspace(0, 1, fade)
            tone[-fade:] *= np.linspace(1, 0, fade)
        chunks.append(tone)
        g = max(1, int(round(gap_seconds * sample_rate)))
        chunks.append(np.zeros(g, dtype=np.float64))
    if not chunks:
        return np.zeros(int(0.1 * sample_rate), dtype=np.float64)
    return np.concatenate(chunks)


def decode_dtmf(
    samples: np.ndarray,
    sample_rate: int,
    *,
    channel: ChannelMode | str = ChannelMode.MONO,
    window_seconds: float = 0.04,
    hop_seconds: float = 0.015,
    min_tone_seconds: float = 0.05,
    energy_threshold: float | None = None,
) -> DTMFDecodeResult:
    """Decode a DTMF keypad sequence from audio samples."""
    if sample_rate <= 0:
        raise DTMFDecodeError("sample_rate must be positive.")
    if sample_rate < MIN_DTMF_SAMPLE_RATE:
        raise DTMFDecodeError(
            f"Unsupported sampling rate {sample_rate} Hz: need >= {MIN_DTMF_SAMPLE_RATE} Hz "
            "to represent DTMF highs near 1633 Hz reliably."
        )
    if window_seconds <= 0 or hop_seconds <= 0:
        raise DTMFDecodeError("window_seconds and hop_seconds must be positive.")
    if hop_seconds > window_seconds:
        raise DTMFDecodeError("hop_seconds should not exceed window_seconds.")

    x = select_channel(samples, channel, copy=True)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    warnings: list[str] = []

    if x.size < int(0.03 * sample_rate):
        return DTMFDecodeResult(
            sequence="",
            events=(),
            channel=str(ChannelMode(channel).value),
            window_seconds=float(window_seconds),
            hop_seconds=float(hop_seconds),
            warnings=("No reliable message detected: signal too short.",),
            diagnostics={"reason": "too_short"},
        )

    rms_global = float(np.sqrt(np.mean(np.square(x))))
    if rms_global < 1e-8:
        return DTMFDecodeResult(
            sequence="",
            events=(),
            channel=str(ChannelMode(channel).value),
            window_seconds=float(window_seconds),
            hop_seconds=float(hop_seconds),
            warnings=("No reliable message detected: silent input.",),
            diagnostics={"reason": "silent"},
        )

    thr = float(energy_threshold) if energy_threshold is not None else max(0.02 * rms_global, 1e-4)

    n_win = max(8, int(round(window_seconds * sample_rate)))
    n_hop = max(1, int(round(hop_seconds * sample_rate)))

    frame_symbols: list[str | None] = []
    frame_meta: list[tuple[float, float, float, float, float, float, float]] = []
    # meta: start, end, low_f, high_f, confidence, low_power, high_power

    for start in range(0, max(1, x.size - n_win + 1), n_hop):
        frame = x[start : start + n_win]
        if frame.size < n_win:
            break
        # Hann window reduces spectral leakage for Goertzel.
        windowed = frame * np.hanning(frame.size)
        sym, low_f, high_f, low_p, high_p, conf = _frame_dtmf_decision(
            windowed, sample_rate, energy_threshold=thr
        )
        frame_symbols.append(sym)
        start_s = start / float(sample_rate)
        end_s = (start + n_win) / float(sample_rate)
        frame_meta.append((start_s, end_s, low_f, high_f, conf, low_p, high_p))

    # Collapse runs of the same symbol into tone events; ignore None gaps.
    events: list[DTMFToneEvent] = []
    i = 0
    while i < len(frame_symbols):
        sym = frame_symbols[i]
        if sym is None:
            i += 1
            continue
        j = i + 1
        while j < len(frame_symbols) and frame_symbols[j] == sym:
            j += 1
        start_s = frame_meta[i][0]
        end_s = frame_meta[j - 1][1]
        dur = end_s - start_s
        if dur >= min_tone_seconds:
            # Aggregate best meta in the run
            best = max(frame_meta[i:j], key=lambda m: m[4])
            events.append(
                DTMFToneEvent(
                    symbol=sym,
                    start_s=start_s,
                    end_s=end_s,
                    low_hz=best[2],
                    high_hz=best[3],
                    confidence=float(best[4]),
                    low_power=float(best[5]),
                    high_power=float(best[6]),
                )
            )
        i = j

    sequence = "".join(e.symbol for e in events)
    if not sequence:
        warnings.append("No reliable message detected.")
    else:
        # Validate each event maps to a known pair (already true by construction).
        low_conf = sum(1 for e in events if e.confidence < 0.35)
        if low_conf:
            warnings.append(
                f"{low_conf} tone(s) had relatively low Goertzel peak separation."
            )

    return DTMFDecodeResult(
        sequence=sequence,
        events=tuple(events),
        channel=str(ChannelMode(channel).value),
        window_seconds=float(window_seconds),
        hop_seconds=float(hop_seconds),
        warnings=tuple(warnings),
        diagnostics={
            "frame_count": len(frame_symbols),
            "energy_threshold": thr,
            "global_rms": rms_global,
        },
    )


def reject_invalid_tone_pair(low_hz: float, high_hz: float) -> bool:
    """Return True if (low, high) is not a standard DTMF pair."""
    return (float(low_hz), float(high_hz)) not in DTMF_FREQ_TO_SYMBOL
