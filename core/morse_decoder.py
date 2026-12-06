"""International Morse code decoder based on tone-burst DSP analysis.

This recovers an *encoded* message from on/off keyed tones. It is not
cryptographic decryption and will not invent text when evidence is weak.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import signal

from .frequency_analysis import ChannelMode, compute_fft_spectrum, select_channel

# International Morse (ITU) for A–Z and 0–9
MORSE_CODE: dict[str, str] = {
    "A": ".-",
    "B": "-...",
    "C": "-.-.",
    "D": "-..",
    "E": ".",
    "F": "..-.",
    "G": "--.",
    "H": "....",
    "I": "..",
    "J": ".---",
    "K": "-.-",
    "L": ".-..",
    "M": "--",
    "N": "-.",
    "O": "---",
    "P": ".--.",
    "Q": "--.-",
    "R": ".-.",
    "S": "...",
    "T": "-",
    "U": "..-",
    "V": "...-",
    "W": ".--",
    "X": "-..-",
    "Y": "-.--",
    "Z": "--..",
    "0": "-----",
    "1": ".----",
    "2": "..---",
    "3": "...--",
    "4": "....-",
    "5": ".....",
    "6": "-....",
    "7": "--...",
    "8": "---..",
    "9": "----.",
}

MORSE_LOOKUP: dict[str, str] = {v: k for k, v in MORSE_CODE.items()}


class MorseDecodeError(ValueError):
    """Invalid parameters for Morse decoding."""


@dataclass(frozen=True)
class MorsePulse:
    kind: str  # "tone" or "gap"
    start_s: float
    end_s: float
    duration_s: float
    label: str  # ".", "-", "letter_gap", "word_gap", "element_gap", "unknown"


@dataclass(frozen=True)
class MorseDecodeResult:
    text: str
    morse_symbols: str
    pulse_sequence: str
    carrier_hz: float
    unit_seconds: float
    timing_mode: str
    threshold: float
    channel: str
    pulses: tuple[MorsePulse, ...]
    envelope: np.ndarray
    times_s: np.ndarray
    binary_mask: np.ndarray
    warnings: tuple[str, ...] = ()
    confidence: float = 0.0
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def reliable(self) -> bool:
        return bool(self.text) and self.confidence >= 0.35 and not any(
            "insufficient" in w.lower() for w in self.warnings
        )


def text_to_morse(text: str) -> str:
    """Encode plaintext to Morse (words separated by '/')."""
    words = []
    for word in text.upper().split():
        letters = []
        for ch in word:
            if ch not in MORSE_CODE:
                raise MorseDecodeError(f"Unsupported character for Morse encode: {ch!r}")
            letters.append(MORSE_CODE[ch])
        words.append(" ".join(letters))
    return " / ".join(words)


def synthesize_morse_audio(
    text: str,
    *,
    sample_rate: int = 8000,
    carrier_hz: float = 700.0,
    unit_seconds: float = 0.08,
    amplitude: float = 0.6,
) -> np.ndarray:
    """Generate a mono Morse tone sequence for testing (not a CTF capture)."""
    if sample_rate <= 0:
        raise MorseDecodeError("sample_rate must be positive.")
    if carrier_hz <= 0 or carrier_hz >= sample_rate / 2:
        raise MorseDecodeError("carrier_hz must be in (0, Nyquist).")
    if unit_seconds <= 0:
        raise MorseDecodeError("unit_seconds must be positive.")

    morse = text_to_morse(text)
    chunks: list[np.ndarray] = []

    def tone(units: float) -> np.ndarray:
        n = max(1, int(round(units * unit_seconds * sample_rate)))
        t = np.arange(n, dtype=np.float64) / sample_rate
        env = np.ones(n, dtype=np.float64)
        fade = min(n // 10, int(0.005 * sample_rate))
        if fade > 0:
            env[:fade] *= np.linspace(0, 1, fade)
            env[-fade:] *= np.linspace(1, 0, fade)
        return amplitude * env * np.sin(2 * np.pi * carrier_hz * t)

    def silence(units: float) -> np.ndarray:
        n = max(1, int(round(units * unit_seconds * sample_rate)))
        return np.zeros(n, dtype=np.float64)

    tokens = morse.replace("/", " / ").split()
    for i, token in enumerate(tokens):
        if token == "/":
            chunks.append(silence(7))
            continue
        for j, sym in enumerate(token):
            if sym == ".":
                chunks.append(tone(1))
            elif sym == "-":
                chunks.append(tone(3))
            else:
                raise MorseDecodeError(f"Invalid Morse symbol: {sym!r}")
            if j < len(token) - 1:
                chunks.append(silence(1))
        # character gap unless next is word separator handled above
        if i + 1 < len(tokens) and tokens[i + 1] != "/":
            chunks.append(silence(3))

    if not chunks:
        return np.zeros(int(0.1 * sample_rate), dtype=np.float64)
    return np.concatenate(chunks)


def estimate_morse_carrier(
    samples: np.ndarray,
    sample_rate: int,
    *,
    channel: ChannelMode | str = ChannelMode.MONO,
    f_min: float = 200.0,
    f_max: float | None = None,
) -> float | None:
    """Estimate a candidate CW carrier from the one-sided FFT peak."""
    x = select_channel(samples, channel, copy=True)
    if x.size < 8:
        return None
    fft = compute_fft_spectrum(x, sample_rate, channel=ChannelMode.MONO)
    if fft.is_silent or fft.dominant_frequency_hz is None:
        return None
    hi = sample_rate / 2.0 if f_max is None else float(f_max)
    lo = float(f_min)
    mask = (fft.frequencies_hz >= lo) & (fft.frequencies_hz <= hi)
    if not np.any(mask):
        return None
    idx_local = int(np.argmax(fft.magnitude_linear[mask]))
    freqs = fft.frequencies_hz[mask]
    peak = float(freqs[idx_local])
    if peak <= 0:
        return None
    return peak


def _bandpass_envelope(
    x: np.ndarray,
    sample_rate: int,
    carrier_hz: float,
    bandwidth_hz: float,
) -> np.ndarray:
    nyq = sample_rate / 2.0
    bw = max(30.0, float(bandwidth_hz))
    low = max(1.0, carrier_hz - bw / 2.0)
    high = min(nyq - 1.0, carrier_hz + bw / 2.0)
    if high <= low:
        # Fall back to full-band envelope.
        y = np.abs(x)
    else:
        order = 3
        min_len = 3 * (2 * order) * 3 + 1
        if x.size < min_len:
            y = np.abs(x)
        else:
            sos = signal.butter(order, [low, high], btype="bandpass", fs=sample_rate, output="sos")
            y = np.abs(signal.sosfiltfilt(sos, x))

    # Smooth envelope.
    win = max(3, int(0.01 * sample_rate))
    if win % 2 == 0:
        win += 1
    if y.size >= win:
        kernel = np.ones(win, dtype=np.float64) / win
        env = np.convolve(y, kernel, mode="same")
    else:
        env = y
    return np.asarray(env, dtype=np.float64)


def _segments_from_mask(mask: np.ndarray, sample_rate: int) -> list[tuple[str, int, int]]:
    """Return list of (kind, start_idx, end_idx) for tone/gap runs."""
    if mask.size == 0:
        return []
    segments: list[tuple[str, int, int]] = []
    current = bool(mask[0])
    start = 0
    for i in range(1, mask.size):
        val = bool(mask[i])
        if val != current:
            kind = "tone" if current else "gap"
            segments.append((kind, start, i))
            start = i
            current = val
    kind = "tone" if current else "gap"
    segments.append((kind, start, mask.size))
    return segments


def _estimate_unit(tone_durs: list[float], gap_durs: list[float]) -> float | None:
    """Estimate the Morse timing unit from tone/gap durations.

    Uses the short-tone cluster (dots). When a message is dash-heavy, the
    shortest tones still anchor the unit instead of the overall median.
    """
    if not tone_durs:
        return None
    tones = np.asarray(tone_durs, dtype=np.float64)
    tones = tones[np.isfinite(tones) & (tones > 0)]
    if tones.size == 0:
        return None

    min_tone = float(np.min(tones))
    # Cluster near the shortest tones (~ dots). If only dashes exist, this
    # still yields ~dash length and classification remains dash-only letters.
    short_tones = tones[tones <= 1.8 * min_tone]
    unit_from_tones = float(np.median(short_tones)) if short_tones.size else min_tone

    unit = unit_from_tones
    if gap_durs:
        gaps = np.asarray(gap_durs, dtype=np.float64)
        gaps = gaps[np.isfinite(gaps) & (gaps > 0)]
        if gaps.size:
            min_gap = float(np.min(gaps))
            short_gaps = gaps[gaps <= 1.8 * min_gap]
            if short_gaps.size:
                unit_from_gaps = float(np.median(short_gaps))
                ratio = unit_from_tones / max(unit_from_gaps, 1e-9)
                if 2.2 <= ratio <= 4.2:
                    # Tone cluster looks like dashes; short gaps are ~1 unit.
                    unit = unit_from_gaps
                elif 0.4 <= ratio <= 2.5:
                    unit = 0.7 * unit_from_tones + 0.3 * unit_from_gaps

    if not np.isfinite(unit) or unit <= 1e-4:
        return None
    return float(unit)


def decode_morse(
    samples: np.ndarray,
    sample_rate: int,
    *,
    channel: ChannelMode | str = ChannelMode.MONO,
    carrier_hz: float | None = None,
    auto_carrier: bool = True,
    unit_seconds: float | None = None,
    auto_timing: bool = True,
    sensitivity: float = 0.35,
    bandwidth_hz: float = 200.0,
) -> MorseDecodeResult:
    """Decode Morse from CW tone bursts.

    Parameters
    ----------
    sensitivity:
        Relative envelope threshold in (0, 1). Lower => more sensitive.
    """
    if sample_rate <= 0:
        raise MorseDecodeError("sample_rate must be positive.")
    if not 0.05 <= float(sensitivity) <= 0.95:
        raise MorseDecodeError("sensitivity must be between 0.05 and 0.95.")

    original_view = np.asarray(samples)
    x = select_channel(samples, channel, copy=True)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    warnings: list[str] = []

    if x.size < int(0.05 * sample_rate):
        warnings.append("Signal is very short; timing estimation may be insufficient.")

    # Carrier selection
    estimated = estimate_morse_carrier(x, sample_rate, channel=ChannelMode.MONO)
    if carrier_hz is None or (auto_carrier and carrier_hz is None):
        used_carrier = estimated
    else:
        used_carrier = float(carrier_hz)
        if auto_carrier and estimated is not None and abs(estimated - used_carrier) > 80:
            warnings.append(
                f"Manual carrier {used_carrier:.1f} Hz differs from spectral peak "
                f"{estimated:.1f} Hz."
            )

    if used_carrier is None:
        empty_t = np.arange(x.size, dtype=np.float64) / float(sample_rate)
        return MorseDecodeResult(
            text="",
            morse_symbols="",
            pulse_sequence="",
            carrier_hz=0.0,
            unit_seconds=0.0,
            timing_mode="auto" if auto_timing else "manual",
            threshold=0.0,
            channel=str(ChannelMode(channel).value),
            pulses=(),
            envelope=np.zeros_like(x),
            times_s=empty_t,
            binary_mask=np.zeros(x.size, dtype=bool),
            warnings=("No reliable message detected: carrier frequency could not be estimated.",),
            confidence=0.0,
            diagnostics={"reason": "no_carrier"},
        )

    if used_carrier <= 0 or used_carrier >= sample_rate / 2:
        raise MorseDecodeError("carrier_hz must be in (0, Nyquist).")

    env = _bandpass_envelope(x, sample_rate, float(used_carrier), bandwidth_hz)
    peak = float(np.max(env)) if env.size else 0.0
    if peak < 1e-8:
        empty_t = np.arange(x.size, dtype=np.float64) / float(sample_rate)
        return MorseDecodeResult(
            text="",
            morse_symbols="",
            pulse_sequence="",
            carrier_hz=float(used_carrier),
            unit_seconds=0.0,
            timing_mode="auto" if auto_timing else "manual",
            threshold=0.0,
            channel=str(ChannelMode(channel).value),
            pulses=(),
            envelope=env,
            times_s=empty_t,
            binary_mask=np.zeros(x.size, dtype=bool),
            warnings=("No reliable message detected: silent or near-silent envelope.",),
            confidence=0.0,
            diagnostics={"reason": "silent"},
        )

    thr = float(sensitivity) * peak
    mask = env >= thr
    # Light morphological clean-up: remove sub-ms blips.
    min_run = max(1, int(0.003 * sample_rate))
    mask = _remove_short_runs(mask, min_run)

    segments = _segments_from_mask(mask, sample_rate)
    tone_durs = [
        (e - s) / sample_rate for kind, s, e in segments if kind == "tone"
    ]
    gap_durs = [
        (e - s) / sample_rate
        for kind, s, e in segments
        if kind == "gap" and s > 0 and e < mask.size
    ]

    if auto_timing or unit_seconds is None:
        unit = _estimate_unit(tone_durs, gap_durs)
        timing_mode = "auto"
    else:
        unit = float(unit_seconds)
        timing_mode = "manual"
        if unit <= 0:
            raise MorseDecodeError("unit_seconds must be positive.")

    if unit is None:
        empty_t = np.arange(x.size, dtype=np.float64) / float(sample_rate)
        return MorseDecodeResult(
            text="",
            morse_symbols="",
            pulse_sequence="",
            carrier_hz=float(used_carrier),
            unit_seconds=0.0,
            timing_mode=timing_mode,
            threshold=thr,
            channel=str(ChannelMode(channel).value),
            pulses=(),
            envelope=env,
            times_s=empty_t,
            binary_mask=mask,
            warnings=("No reliable message detected: could not estimate Morse timing unit.",),
            confidence=0.0,
            diagnostics={"reason": "no_timing", "tone_count": len(tone_durs)},
        )

    # Classification tolerances (relative to ideal 1/3/7 units).
    pulses: list[MorsePulse] = []
    symbols: list[str] = []
    current_char: list[str] = []
    unknown_count = 0

    for kind, s, e in segments:
        dur = (e - s) / float(sample_rate)
        start_s = s / float(sample_rate)
        end_s = e / float(sample_rate)
        units = dur / unit

        if kind == "tone":
            if units < 2.0:
                label = "."
            elif units < 5.0:
                label = "-"
            else:
                # Very long tone — treat as dash with warning.
                label = "-"
                unknown_count += 1
            current_char.append(label)
            pulses.append(MorsePulse(kind, start_s, end_s, dur, label))
            symbols.append(label)
        else:
            # Leading/trailing silence ignored for decoding structure.
            if s == 0 or e == mask.size:
                label = "edge_gap"
                pulses.append(MorsePulse(kind, start_s, end_s, dur, label))
                continue
            if units < 2.0:
                label = "element_gap"
            elif units < 5.0:
                label = "letter_gap"
                if current_char:
                    symbols.append(" ")
                    current_char = []
            else:
                label = "word_gap"
                if current_char:
                    symbols.append(" ")
                    current_char = []
                symbols.append("/")
            pulses.append(MorsePulse(kind, start_s, end_s, dur, label))

    # Flush trailing character
    morse_symbols = "".join(symbols).replace(" /", " /").strip()
    # Normalize spaces
    parts = []
    for token in morse_symbols.replace("/", " / ").split():
        parts.append(token)
    # Rebuild with proper spacing: letters joined by space, words by /
    # Actually our symbols already use " " between letters and "/" between words.
    # Decode letter by letter.
    text_chars: list[str] = []
    letter_buf: list[str] = []
    decoded_known = 0
    decoded_total = 0

    def flush_letter() -> None:
        nonlocal decoded_known, decoded_total
        if not letter_buf:
            return
        code = "".join(letter_buf)
        letter_buf.clear()
        decoded_total += 1
        ch = MORSE_LOOKUP.get(code)
        if ch is None:
            text_chars.append("?")
        else:
            text_chars.append(ch)
            decoded_known += 1

    for sym in symbols:
        if sym in (".", "-"):
            letter_buf.append(sym)
        elif sym == " ":
            flush_letter()
        elif sym == "/":
            flush_letter()
            if text_chars and text_chars[-1] != " ":
                text_chars.append(" ")

    flush_letter()
    text = "".join(text_chars).strip()
    text = " ".join(text.split())

    pulse_sequence = "".join(
        p.label for p in pulses if p.label in (".", "-", " ")
    )
    # Better pulse sequence for display
    pulse_sequence = "".join(symbols)

    if not text or text.replace("?", "").strip() == "":
        warnings.append("No reliable message detected.")
        confidence = 0.0
        text = ""
    else:
        ratio = decoded_known / max(1, decoded_total)
        confidence = float(
            np.clip(
                ratio - 0.1 * (unknown_count / max(1, len(tone_durs))),
                0.0,
                1.0,
            )
        )
        if ratio < 0.6:
            warnings.append("Confidence is insufficient for some symbols (shown as '?').")
        if unknown_count:
            warnings.append("Some tone durations were ambiguous relative to estimated timing.")
        if confidence < 0.2:
            warnings.append("No reliable message detected.")
            text = ""
            confidence = 0.0

    _ = original_view  # decoding uses copies only

    times = np.arange(x.size, dtype=np.float64) / float(sample_rate)
    return MorseDecodeResult(
        text=text,
        morse_symbols=morse_symbols,
        pulse_sequence=pulse_sequence,
        carrier_hz=float(used_carrier),
        unit_seconds=float(unit),
        timing_mode=timing_mode,
        threshold=thr,
        channel=str(ChannelMode(channel).value),
        pulses=tuple(pulses),
        envelope=env,
        times_s=times,
        binary_mask=mask,
        warnings=tuple(dict.fromkeys(warnings)),
        confidence=confidence,
        diagnostics={
            "tone_count": len(tone_durs),
            "gap_count": len(gap_durs),
            "decoded_known": decoded_known,
            "decoded_total": decoded_total,
            "estimated_carrier_hz": estimated,
        },
    )


def _remove_short_runs(mask: np.ndarray, min_run: int) -> np.ndarray:
    out = mask.copy()
    n = out.size
    i = 0
    while i < n:
        j = i
        val = bool(out[i])
        while j < n and bool(out[j]) == val:
            j += 1
        if (j - i) < min_run:
            out[i:j] = False if val else out[i:j]
            # Remove short ON; keep short OFF (merge into surrounding) by setting to neighbor
            if val:
                out[i:j] = False
            else:
                # fill short gaps as ON only if both sides are ON
                left = bool(out[i - 1]) if i > 0 else False
                right = bool(out[j]) if j < n else False
                if left and right:
                    out[i:j] = True
        i = j
    return out
