"""Recreate first-party synthetic PCM-16 fixtures; no downloaded recordings.

Copyright (c) 2026 Mustafa Hazim
Proposed SPDX-License-Identifier: GPL-3.0-only; see NOTICE.md for rights status.
Run from any directory with: python scripts/generate_samples.py
"""
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.dtmf_decoder import synthesize_dtmf_sequence
from core.morse_decoder import synthesize_morse_audio


def main():
    output = ROOT / "samples"
    output.mkdir(exist_ok=True)
    rate = 44100
    tone = 0.4 * np.sin(2 * np.pi * 440 * np.arange(rate) / rate)
    fixtures = [
        ("demo_tone_440hz.wav", tone, rate),
        ("morse_sos.wav", synthesize_morse_audio(
            "SOS", sample_rate=8000, carrier_hz=700, unit_seconds=0.08,
            amplitude=0.6), 8000),
        ("dtmf_4826.wav", synthesize_dtmf_sequence(
            "4826", sample_rate=8000, tone_seconds=0.12,
            gap_seconds=0.08, amplitude=0.4), 8000),
    ]
    clean = synthesize_dtmf_sequence("4826", sample_rate=8000,
        tone_seconds=0.12, gap_seconds=0.08, amplitude=0.4)
    noisy = clean + 0.03 * np.random.default_rng(2026).normal(size=clean.shape)
    fixtures.append(("dtmf_noisy.wav", noisy, 8000))
    for name, samples, sample_rate in fixtures:
        sf.write(output / name, samples, sample_rate, format="WAV", subtype="PCM_16")
        print(name)


if __name__ == "__main__":
    main()
