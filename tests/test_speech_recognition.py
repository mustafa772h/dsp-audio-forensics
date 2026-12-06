"""Deterministic speech preparation, result, and export tests."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from core.speech_recognition import (
    SpeechRecognitionError,
    TranscriptSegment,
    TranscriptionResult,
    audio_source_identity,
    export_transcript_json,
    export_transcript_srt,
    export_transcript_txt,
    format_timestamp,
    model_directory,
    model_is_available,
    prepare_audio_source,
    transcribe_prepared,
)


def _tone(sample_rate: int, frequency: float = 440.0, duration: float = 0.2) -> np.ndarray:
    time = np.arange(int(sample_rate * duration), dtype=np.float64) / sample_rate
    return 0.25 * np.sin(2.0 * np.pi * frequency * time)


class FakeModel:
    def __init__(self, text: str = "hello world", language: str = "en") -> None:
        self.text = text
        self.language = language
        self.calls: list[dict[str, object]] = []

    def transcribe(self, audio: np.ndarray, **kwargs: object):
        self.calls.append({"audio": audio.copy(), **kwargs})
        segments = [
            SimpleNamespace(
                start=0.0,
                end=0.75,
                text=self.text,
                avg_logprob=-0.15,
                no_speech_prob=0.03,
            )
        ]
        info = SimpleNamespace(language=self.language, language_probability=0.93)
        return iter(segments), info


def test_prepare_audio_resamples_to_16khz() -> None:
    source = _tone(44_100, duration=1.0)
    prepared = prepare_audio_source(source, 44_100, source_label="Original Audio")
    assert prepared.sample_rate == 16_000
    assert prepared.samples.dtype == np.float32
    assert prepared.samples.shape == (16_000,)
    assert prepared.duration_seconds == pytest.approx(1.0)


def test_prepare_mono_and_stereo_source_selection() -> None:
    left = _tone(16_000, 300.0)
    right = _tone(16_000, 900.0)
    stereo = np.column_stack([left, right])
    np.testing.assert_allclose(
        prepare_audio_source(stereo, 16_000, source_label="Left", channel="left").samples,
        left.astype(np.float32),
    )
    np.testing.assert_allclose(
        prepare_audio_source(stereo, 16_000, source_label="Right", channel="right").samples,
        right.astype(np.float32),
    )
    np.testing.assert_allclose(
        prepare_audio_source(stereo, 16_000, source_label="Mix").samples,
        ((left + right) / 2.0).astype(np.float32),
    )


def test_preparation_does_not_mutate_original() -> None:
    source = np.column_stack([_tone(22_050), _tone(22_050, 700.0)])
    before = source.copy()
    _ = prepare_audio_source(source, 22_050, source_label="Original Audio")
    np.testing.assert_array_equal(source, before)


def test_empty_and_invalid_inputs_are_rejected() -> None:
    with pytest.raises(SpeechRecognitionError, match="empty"):
        prepare_audio_source(np.array([]), 16_000, source_label="Empty")
    with pytest.raises(SpeechRecognitionError, match="positive"):
        prepare_audio_source(np.ones(10), 0, source_label="Invalid")
    with pytest.raises(SpeechRecognitionError, match="Right channel"):
        prepare_audio_source(np.ones(10), 16_000, source_label="Mono", channel="right")


def test_silent_input_is_rejected_without_model_inference() -> None:
    prepared = prepare_audio_source(np.zeros(16_000), 16_000, source_label="Silence")
    model = FakeModel()
    with pytest.raises(SpeechRecognitionError, match="silent"):
        transcribe_prepared(model, prepared, model_name="Tiny")
    assert model.calls == []


def test_english_result_and_segment_timestamps() -> None:
    prepared = prepare_audio_source(_tone(16_000), 16_000, source_label="Original Audio")
    model = FakeModel("hello world", "en")
    result = transcribe_prepared(model, prepared, model_name="Tiny", language="en")
    assert result.text == "hello world"
    assert result.language == "en"
    assert result.language_probability == pytest.approx(0.93)
    assert result.segments[0].start == 0.0
    assert result.segments[0].end == 0.75
    assert model.calls[0]["language"] == "en"
    assert model.calls[0]["task"] == "transcribe"
    assert model.calls[0]["vad_filter"] is True


def test_arabic_unicode_and_translation_task_selection() -> None:
    prepared = prepare_audio_source(_tone(16_000), 16_000, source_label="Mid Signal")
    arabic = transcribe_prepared(
        FakeModel("مرحبا بالعالم", "ar"),
        prepared,
        model_name="Base",
        language="ar",
    )
    assert arabic.text == "مرحبا بالعالم"

    translation_model = FakeModel("hello world", "ar")
    translated = transcribe_prepared(
        translation_model,
        prepared,
        model_name="Base",
        language="ar",
        task="translate",
    )
    assert translated.is_translation
    assert translation_model.calls[0]["task"] == "translate"


def test_empty_recognition_output_is_not_fabricated() -> None:
    prepared = prepare_audio_source(_tone(16_000), 16_000, source_label="Original")
    with pytest.raises(SpeechRecognitionError, match="No reliable speech"):
        transcribe_prepared(FakeModel("   "), prepared, model_name="Tiny")


def _arabic_result() -> TranscriptionResult:
    return TranscriptionResult(
        text="ألفا برافو",
        segments=(
            TranscriptSegment(0.0, 1.25, "ألفا"),
            TranscriptSegment(1.25, 2.5, "برافو"),
        ),
        language="ar",
        language_probability=0.9,
        task="transcribe",
        model_name="tiny",
        source_label="Original Audio",
        duration_seconds=2.5,
    )


def test_txt_json_and_srt_exports_preserve_unicode() -> None:
    result = _arabic_result()
    txt = export_transcript_txt(result).decode("utf-8")
    payload = json.loads(export_transcript_json(result).decode("utf-8"))
    srt = export_transcript_srt(result).decode("utf-8")
    assert "ألفا برافو" in txt
    assert payload["text"] == "ألفا برافو"
    assert payload["segments"][1]["start"] == 1.25
    assert "00:00:00,000 --> 00:00:01,250" in srt
    assert "00:00:01,250 --> 00:00:02,500" in srt


def test_timestamp_format_handles_hour_boundary() -> None:
    assert format_timestamp(3661.234) == "01:01:01.234"
    assert format_timestamp(3661.234, srt=True) == "01:01:01,234"


def test_source_identity_changes_for_new_signal_or_source() -> None:
    first = _tone(16_000)
    second = first.copy()
    second[10] += 0.01
    id_a = audio_source_identity("Original Audio", first, 16_000)
    id_b = audio_source_identity("Original Audio", second, 16_000)
    id_c = audio_source_identity("Processed Audio", first, 16_000)
    assert len({id_a, id_b, id_c}) == 3


def test_model_cache_requires_complete_files(tmp_path) -> None:
    assert not model_is_available(tmp_path, "Tiny")
    target = model_directory(tmp_path, "Tiny")
    target.mkdir(parents=True)
    (target / "config.json").write_text("{}", encoding="utf-8")
    assert not model_is_available(tmp_path, "Tiny")
    (target / "model.bin").write_bytes(b"model")
    assert model_is_available(tmp_path, "Tiny")

