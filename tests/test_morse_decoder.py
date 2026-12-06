"""Tests for Morse code decoding."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from core.frequency_analysis import ChannelMode
from core.morse_decoder import (
    decode_morse,
    synthesize_morse_audio,
    text_to_morse,
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"


def test_sos_decoding() -> None:
    sr = 8000
    x = synthesize_morse_audio("SOS", sample_rate=sr, carrier_hz=700, unit_seconds=0.08)
    result = decode_morse(x, sr, auto_carrier=True, auto_timing=True)
    assert result.text == "SOS"
    assert result.confidence >= 0.6
    assert abs(result.carrier_hz - 700) < 40


def test_alphabetic_message() -> None:
    sr = 8000
    x = synthesize_morse_audio("HELLO", sample_rate=sr, carrier_hz=600, unit_seconds=0.07)
    result = decode_morse(x, sr, carrier_hz=600, auto_carrier=False, auto_timing=True)
    assert result.text == "HELLO"


def test_numeric_message() -> None:
    sr = 8000
    x = synthesize_morse_audio("123", sample_rate=sr, carrier_hz=800, unit_seconds=0.075)
    result = decode_morse(x, sr, auto_carrier=True, auto_timing=True)
    assert result.text == "123"


def test_character_and_word_separation() -> None:
    sr = 8000
    x = synthesize_morse_audio("HI THERE", sample_rate=sr, carrier_hz=700, unit_seconds=0.08)
    result = decode_morse(x, sr, auto_carrier=True, auto_timing=True)
    assert result.text == "HI THERE"
    assert " " in result.text


def test_different_timing_rates() -> None:
    sr = 8000
    for unit in (0.05, 0.09, 0.12):
        x = synthesize_morse_audio("SOS", sample_rate=sr, carrier_hz=750, unit_seconds=unit)
        result = decode_morse(x, sr, auto_timing=True)
        assert result.text == "SOS", f"Failed at unit={unit}, got {result.text!r}"


def test_moderate_noise() -> None:
    rng = np.random.default_rng(0)
    sr = 8000
    x = synthesize_morse_audio("SOS", sample_rate=sr, carrier_hz=700, unit_seconds=0.09)
    noisy = x + 0.05 * rng.standard_normal(x.shape)
    result = decode_morse(noisy, sr, carrier_hz=700, auto_carrier=False, sensitivity=0.4)
    assert result.text == "SOS"


def test_silent_audio() -> None:
    sr = 8000
    silence = np.zeros(sr, dtype=np.float64)
    result = decode_morse(silence, sr)
    assert result.text == ""
    assert any("No reliable message detected" in w for w in result.warnings)


def test_ambiguous_or_invalid_timing() -> None:
    sr = 8000
    # Random noise without structured Morse timing.
    rng = np.random.default_rng(1)
    x = 0.2 * rng.standard_normal(sr)
    result = decode_morse(x, sr, auto_carrier=True, auto_timing=True)
    assert result.text == "" or "?" in result.text or result.confidence < 0.5


def test_stereo_input_handling() -> None:
    sr = 8000
    mono = synthesize_morse_audio("OK", sample_rate=sr, carrier_hz=680, unit_seconds=0.08)
    stereo = np.column_stack([mono, np.zeros_like(mono)])
    result = decode_morse(stereo, sr, channel=ChannelMode.LEFT, auto_carrier=True)
    assert result.text == "OK"
    right = decode_morse(stereo, sr, channel=ChannelMode.RIGHT, auto_carrier=True)
    assert right.text == ""


def test_original_samples_immutable() -> None:
    sr = 8000
    x = synthesize_morse_audio("SOS", sample_rate=sr)
    before = x.copy()
    _ = decode_morse(x, sr)
    np.testing.assert_array_equal(x, before)


def test_text_to_morse_roundtrip_table() -> None:
    assert text_to_morse("SOS") == "... --- ..."


def test_sample_fixture_sos() -> None:
    path = SAMPLES / "morse_sos.wav"
    assert path.exists()
    data, sr = sf.read(path, always_2d=False)
    result = decode_morse(data, int(sr))
    assert result.text == "SOS"
