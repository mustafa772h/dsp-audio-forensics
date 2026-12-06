"""Tests for DTMF keypad decoding."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from core.dtmf_decoder import (
    DTMFDecodeError,
    DTMF_FREQ_TO_SYMBOL,
    decode_dtmf,
    reject_invalid_tone_pair,
    synthesize_dtmf_sequence,
)
from core.frequency_analysis import ChannelMode

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"


def test_all_supported_digits() -> None:
    sr = 8000
    symbols = "1234567890*#ABCD"
    x = synthesize_dtmf_sequence(symbols, sample_rate=sr, tone_seconds=0.12, gap_seconds=0.08)
    result = decode_dtmf(x, sr)
    assert result.sequence == symbols


def test_multidigit_sequence_4826() -> None:
    sr = 8000
    x = synthesize_dtmf_sequence("4826", sample_rate=sr)
    result = decode_dtmf(x, sr)
    assert result.sequence == "4826"
    assert len(result.events) == 4


def test_repeated_digits_with_gaps() -> None:
    sr = 8000
    x = synthesize_dtmf_sequence("1122", sample_rate=sr, tone_seconds=0.11, gap_seconds=0.1)
    result = decode_dtmf(x, sr)
    assert result.sequence == "1122"


def test_low_high_frequency_pairs() -> None:
    sr = 8000
    x = synthesize_dtmf_sequence("5", sample_rate=sr)
    result = decode_dtmf(x, sr)
    assert len(result.events) == 1
    ev = result.events[0]
    assert ev.symbol == "5"
    assert abs(ev.low_hz - 770.0) < 1e-6
    assert abs(ev.high_hz - 1336.0) < 1e-6
    assert (ev.low_hz, ev.high_hz) in DTMF_FREQ_TO_SYMBOL


def test_reject_invalid_tone_pairs() -> None:
    assert reject_invalid_tone_pair(697.0, 1000.0) is True
    assert reject_invalid_tone_pair(697.0, 1209.0) is False
    # Single-tone signal should not decode as a valid digit.
    sr = 8000
    t = np.arange(int(0.3 * sr)) / sr
    single = 0.5 * np.sin(2 * np.pi * 697.0 * t)
    result = decode_dtmf(single, sr)
    assert result.sequence == ""


def test_silent_input() -> None:
    sr = 8000
    result = decode_dtmf(np.zeros(sr), sr)
    assert result.sequence == ""
    assert any("silent" in w.lower() or "No reliable" in w for w in result.warnings)


def test_moderate_noise() -> None:
    rng = np.random.default_rng(2)
    sr = 8000
    x = synthesize_dtmf_sequence("4826", sample_rate=sr)
    noisy = x + 0.03 * rng.standard_normal(x.shape)
    result = decode_dtmf(noisy, sr)
    assert result.sequence == "4826"


def test_very_short_signals() -> None:
    sr = 8000
    short = np.zeros(int(0.01 * sr), dtype=np.float64)
    result = decode_dtmf(short, sr)
    assert result.sequence == ""
    assert any("short" in w.lower() or "No reliable" in w for w in result.warnings)


def test_unsupported_sampling_rate() -> None:
    x = np.zeros(1000, dtype=np.float64)
    with pytest.raises(DTMFDecodeError, match="Unsupported sampling rate"):
        decode_dtmf(x, 2000)


def test_stereo_channel_analysis() -> None:
    sr = 8000
    mono = synthesize_dtmf_sequence("9", sample_rate=sr)
    stereo = np.column_stack([np.zeros_like(mono), mono])
    left = decode_dtmf(stereo, sr, channel=ChannelMode.LEFT)
    right = decode_dtmf(stereo, sr, channel=ChannelMode.RIGHT)
    assert left.sequence == ""
    assert right.sequence == "9"


def test_original_immutable() -> None:
    sr = 8000
    x = synthesize_dtmf_sequence("123", sample_rate=sr)
    before = x.copy()
    _ = decode_dtmf(x, sr)
    np.testing.assert_array_equal(x, before)


def test_sample_fixture_4826() -> None:
    path = SAMPLES / "dtmf_4826.wav"
    assert path.exists()
    data, sr = sf.read(path, always_2d=False)
    result = decode_dtmf(data, int(sr))
    assert result.sequence == "4826"
