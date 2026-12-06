"""Local faster-whisper speech recognition helpers.

Model downloads are never triggered by imports, preparation, model loading, or
transcription. ``download_model_files`` is the only network-capable entry point
and is intended to be called from an explicit UI action.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy import signal

TARGET_SAMPLE_RATE = 16_000
SILENCE_RMS_THRESHOLD = 1e-6
SUPPORTED_MODELS = {"Tiny": "tiny", "Base": "base"}
SUPPORTED_LANGUAGES = {"Auto": None, "Arabic": "ar", "English": "en"}
SpeechTask = Literal["transcribe", "translate"]


class SpeechRecognitionError(RuntimeError):
    """Speech preparation, model, or inference failure."""


@dataclass(frozen=True)
class PreparedAudio:
    samples: np.ndarray
    sample_rate: int
    source_label: str
    source_id: str
    original_sample_rate: int

    @property
    def duration_seconds(self) -> float:
        return float(self.samples.size) / float(self.sample_rate)


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str
    avg_logprob: float | None = None
    no_speech_prob: float | None = None


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    segments: tuple[TranscriptSegment, ...]
    language: str
    language_probability: float | None
    task: SpeechTask
    model_name: str
    source_label: str
    duration_seconds: float

    @property
    def is_translation(self) -> bool:
        return self.task == "translate"


def _validated_audio(samples: np.ndarray, sample_rate: int) -> tuple[np.ndarray, int]:
    try:
        sr = int(sample_rate)
    except (TypeError, ValueError) as exc:
        raise SpeechRecognitionError("sample_rate must be a positive integer.") from exc
    if sr <= 0:
        raise SpeechRecognitionError("sample_rate must be positive.")
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim not in (1, 2):
        raise SpeechRecognitionError(f"Unsupported audio shape: {arr.shape}.")
    if arr.size == 0 or arr.shape[0] == 0:
        raise SpeechRecognitionError("Cannot transcribe an empty audio buffer.")
    if not np.all(np.isfinite(arr)):
        raise SpeechRecognitionError("Audio contains NaN or Inf samples.")
    return arr, sr


def prepare_audio_source(
    samples: np.ndarray,
    sample_rate: int,
    *,
    source_label: str,
    channel: Literal["mix", "left", "right"] = "mix",
    source_id: str | None = None,
) -> PreparedAudio:
    """Create mono float32 16 kHz audio without mutating or normalizing input."""
    arr, sr = _validated_audio(samples, sample_rate)
    if arr.ndim == 1:
        if channel == "right":
            raise SpeechRecognitionError("Right channel is unavailable for mono audio.")
        mono = arr.copy()
    else:
        if arr.shape[1] < 1:
            raise SpeechRecognitionError("Audio contains no channels.")
        if channel == "left":
            mono = arr[:, 0].copy()
        elif channel == "right":
            if arr.shape[1] < 2:
                raise SpeechRecognitionError("Right channel is unavailable.")
            mono = arr[:, 1].copy()
        elif channel == "mix":
            mono = np.mean(arr, axis=1, dtype=np.float64)
        else:
            raise SpeechRecognitionError(f"Unsupported channel selection: {channel}.")

    if sr != TARGET_SAMPLE_RATE:
        divisor = math.gcd(sr, TARGET_SAMPLE_RATE)
        mono = signal.resample_poly(
            mono,
            up=TARGET_SAMPLE_RATE // divisor,
            down=sr // divisor,
        )
    prepared = np.asarray(mono, dtype=np.float32)
    if prepared.size == 0 or not np.all(np.isfinite(prepared)):
        raise SpeechRecognitionError("Audio preparation produced no valid samples.")
    return PreparedAudio(
        samples=prepared,
        sample_rate=TARGET_SAMPLE_RATE,
        source_label=str(source_label),
        source_id=source_id or audio_source_identity(source_label, arr, sr),
        original_sample_rate=sr,
    )


def audio_source_identity(label: str, samples: np.ndarray, sample_rate: int) -> str:
    """Stable identity used to invalidate results when the selected signal changes."""
    arr, sr = _validated_audio(samples, sample_rate)
    contiguous = np.ascontiguousarray(arr)
    digest = hashlib.sha256(contiguous.view(np.uint8)).hexdigest()
    return f"{label}:{sr}:{arr.shape}:{digest}"


def is_silent(samples: np.ndarray, *, threshold: float = SILENCE_RMS_THRESHOLD) -> bool:
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        return True
    rms = float(np.sqrt(np.mean(np.square(arr))))
    return not np.isfinite(rms) or rms < float(threshold)


def model_directory(cache_root: str | Path, model_name: str) -> Path:
    key = _model_key(model_name)
    return Path(cache_root) / key


def _model_key(model_name: str) -> str:
    if model_name in SUPPORTED_MODELS:
        return SUPPORTED_MODELS[model_name]
    if model_name in SUPPORTED_MODELS.values():
        return model_name
    raise SpeechRecognitionError("Model must be Tiny or Base multilingual.")


def model_is_available(cache_root: str | Path, model_name: str) -> bool:
    path = model_directory(cache_root, model_name)
    return (path / "config.json").is_file() and (path / "model.bin").is_file()


def model_size_bytes(cache_root: str | Path, model_name: str) -> int:
    path = model_directory(cache_root, model_name)
    if not path.is_dir():
        return 0
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def download_model_files(cache_root: str | Path, model_name: str) -> Path:
    """Explicitly download a multilingual faster-whisper model into cache_root."""
    key = _model_key(model_name)
    target = model_directory(cache_root, key)
    target.mkdir(parents=True, exist_ok=True)
    try:
        from faster_whisper.utils import download_model

        downloaded = download_model(key, output_dir=str(target), local_files_only=False)
    except Exception as exc:  # noqa: BLE001 - convert backend/network failures
        raise SpeechRecognitionError(
            f"Unable to download the {model_name} model. Check the network and "
            "retry; an interrupted partial download is not treated as ready."
        ) from exc
    result = Path(downloaded)
    if not model_is_available(cache_root, key):
        raise SpeechRecognitionError("Model download completed without required model files.")
    return result


def load_local_model(cache_root: str | Path, model_name: str) -> Any:
    """Load a cached CPU INT8 model; never downloads missing files."""
    key = _model_key(model_name)
    path = model_directory(cache_root, key)
    if not model_is_available(cache_root, key):
        raise SpeechRecognitionError(
            f"The {model_name} model is not cached. Use the explicit download button first."
        )
    try:
        from faster_whisper import WhisperModel

        return WhisperModel(
            str(path),
            device="cpu",
            compute_type="int8",
            local_files_only=True,
        )
    except ImportError as exc:
        raise SpeechRecognitionError(
            "faster-whisper is not installed in this Python environment."
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise SpeechRecognitionError(f"Unable to load the cached {model_name} model: {exc}") from exc


def transcribe_prepared(
    model: Any,
    audio: PreparedAudio,
    *,
    model_name: str,
    language: str | None = None,
    task: SpeechTask = "transcribe",
) -> TranscriptionResult:
    """Run a supplied faster-whisper-compatible model on prepared audio."""
    if task not in ("transcribe", "translate"):
        raise SpeechRecognitionError("task must be 'transcribe' or 'translate'.")
    if language not in (None, "ar", "en"):
        raise SpeechRecognitionError("language must be Auto, Arabic, or English.")
    if is_silent(audio.samples):
        raise SpeechRecognitionError("The selected audio is silent or below the speech threshold.")
    try:
        generated, info = model.transcribe(
            audio.samples,
            language=language,
            task=task,
            beam_size=5,
            vad_filter=True,
        )
        segments = tuple(_convert_segment(segment) for segment in generated)
    except SpeechRecognitionError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise SpeechRecognitionError(f"Local speech inference failed: {exc}") from exc

    text = " ".join(segment.text.strip() for segment in segments if segment.text.strip()).strip()
    detected_language = str(getattr(info, "language", language or "unknown") or "unknown")
    probability = _optional_float(getattr(info, "language_probability", None))
    if not text:
        raise SpeechRecognitionError(
            "No reliable speech segments were detected. The recording may be silent, "
            "non-speech, too distorted, or too short."
        )
    return TranscriptionResult(
        text=text,
        segments=segments,
        language=detected_language,
        language_probability=probability,
        task=task,
        model_name=_model_key(model_name),
        source_label=audio.source_label,
        duration_seconds=audio.duration_seconds,
    )


def _convert_segment(segment: Any) -> TranscriptSegment:
    start = float(getattr(segment, "start", 0.0))
    end = float(getattr(segment, "end", start))
    if not np.isfinite(start) or not np.isfinite(end) or start < 0 or end < start:
        raise SpeechRecognitionError("Recognition returned invalid segment timestamps.")
    return TranscriptSegment(
        start=start,
        end=end,
        text=str(getattr(segment, "text", "")).strip(),
        avg_logprob=_optional_float(getattr(segment, "avg_logprob", None)),
        no_speech_prob=_optional_float(getattr(segment, "no_speech_prob", None)),
    )


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def format_timestamp(seconds: float, *, srt: bool = False) -> str:
    milliseconds = max(0, int(round(float(seconds) * 1000.0)))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    separator = "," if srt else "."
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{millis:03d}"


def export_transcript_txt(result: TranscriptionResult) -> bytes:
    title = "English machine translation" if result.is_translation else "Transcription"
    lines = [
        title,
        f"Source: {result.source_label}",
        f"Model: {result.model_name}",
        f"Language: {result.language}",
        "",
        result.text,
        "",
        "Segments:",
    ]
    lines.extend(
        f"[{format_timestamp(item.start)} --> {format_timestamp(item.end)}] {item.text}"
        for item in result.segments
    )
    return ("\n".join(lines).rstrip() + "\n").encode("utf-8")


def export_transcript_json(result: TranscriptionResult) -> bytes:
    payload = {
        "text": result.text,
        "language": result.language,
        "language_probability": result.language_probability,
        "task": result.task,
        "model": result.model_name,
        "source": result.source_label,
        "duration_seconds": result.duration_seconds,
        "segments": [asdict(item) for item in result.segments],
    }
    return (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def export_transcript_srt(result: TranscriptionResult) -> bytes:
    blocks = []
    for index, item in enumerate(result.segments, start=1):
        blocks.append(
            f"{index}\n{format_timestamp(item.start, srt=True)} --> "
            f"{format_timestamp(item.end, srt=True)}\n{item.text}"
        )
    return ("\n\n".join(blocks).rstrip() + "\n").encode("utf-8")
