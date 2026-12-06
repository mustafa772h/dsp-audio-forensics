"""Streamlit-independent linear DSP recipes with transactional, immutable revisions.

Example::

    pipeline = ProcessingPipeline.from_samples(samples, sample_rate, source_id="evidence")
    pipeline = pipeline.append("reverse")
    pipeline = pipeline.append("bandpass", low_hz=300, high_hz=3000)
    pipeline = pipeline.append("gain", gain=2)
    final_samples = pipeline.final.samples

Edits return new values: assign the returned pipeline only on success. Revisions
share the original immutable buffer; no automatic history or intermediate audio
cache is retained. An edit replays the recipe from the original. Retaining old
pipeline objects also retains their final buffers; callers must bound history.

Default limits allow a 256 MiB float64 signal buffer and an estimated 1 GiB
working set. The estimate counts original/current committed buffers, the input,
and eight times the larger operation buffer for DSP copies, FFT/filter scratch,
and immutable output storage. It is a conservative planning estimate, NOT a hard
process-RSS limit: SciPy/backend allocations, caller-owned arrays, other live
revisions, and Python metadata are outside this budget. Override ResourceLimits
explicitly for deployment capacity; this is not a streaming engine.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any
from uuid import uuid4

import numpy as np
from scipy import __version__ as scipy_version

from .audio_processing import (
    MAX_FILTER_ORDER, MAX_GAIN, MAX_NOTCH_Q, MIN_FILTER_ORDER, MIN_GAIN, MIN_NOTCH_Q,
    ProcessingError, ProcessingOperation, process_audio,
)

ENGINE_VERSION = "pipeline-v1"
# Numerical library changes must not reuse derived identities from older runtimes.
_NUMERICAL_VERSION = (ENGINE_VERSION, np.__version__, scipy_version)


class PipelineError(ProcessingError):
    """A rejected proposal; the caller's committed pipeline remains unchanged."""

    def __init__(self, message: str, *, step_id: str | None = None,
                 step_index: int | None = None) -> None:
        self.step_id = step_id
        self.step_index = step_index  # one-based recipe position, if applicable
        prefix = f"Step {step_index} ({step_id}): " if step_index is not None else ""
        super().__init__(prefix + message)


@dataclass(frozen=True)
class ResourceLimits:
    """Byte budgets for float64 buffers and estimated evaluation working set."""

    max_buffer_bytes: int = 256 * 1024 * 1024
    max_working_bytes: int = 1024 * 1024 * 1024

    def __post_init__(self) -> None:
        for name in ("max_buffer_bytes", "max_working_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise PipelineError(f"{name} must be a positive integer byte budget.")

    def check(self, buffer_bytes: int, working_bytes: int) -> None:
        if buffer_bytes > self.max_buffer_bytes:
            raise PipelineError(
                f"Signal requires {buffer_bytes} bytes; max_buffer_bytes={self.max_buffer_bytes}."
            )
        if working_bytes > self.max_working_bytes:
            raise PipelineError(
                f"Estimated working set {working_bytes} bytes exceeds "
                f"max_working_bytes={self.max_working_bytes}."
            )


def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, allow_nan=False,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _freeze(value: Any) -> Any:
    """Own immutable diagnostics, never retain a mutable DSP parameter dict."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        raise PipelineError("Processing diagnostics contain a non-finite value.")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise PipelineError(f"Unsupported diagnostic type: {type(value).__name__}.")


def _canonical_parameters(operation: ProcessingOperation,
                          parameters: Mapping[str, Any]) -> Mapping[str, int | float]:
    if operation == ProcessingOperation.SPECTRAL_REDUCTION:
        from .noise_reduction import canonical_spectral_parameters
        try:
            return MappingProxyType(canonical_spectral_parameters(parameters))
        except ProcessingError as exc:
            raise PipelineError(str(exc)) from exc
    required, defaults = {
        ProcessingOperation.REVERSE: ((), {}),
        ProcessingOperation.LOWPASS: (("cutoff_hz",), {"order": 4}),
        ProcessingOperation.HIGHPASS: (("cutoff_hz",), {"order": 4}),
        ProcessingOperation.BANDPASS: (("low_hz", "high_hz"), {"order": 4}),
        ProcessingOperation.NOTCH: (("center_hz",), {"q": 30.0}),
        ProcessingOperation.SPEED: (("speed_factor",), {}),
        ProcessingOperation.GAIN: (("gain",), {}),
    }[operation]
    if not isinstance(parameters, Mapping):
        raise PipelineError("Step parameters must be a mapping.")
    missing = set(required) - parameters.keys()
    unknown = parameters.keys() - (set(required) | defaults.keys())
    if missing or unknown:
        raise PipelineError(f"Invalid {operation.value} parameters: missing={sorted(missing)}, "
                            f"unknown={sorted(map(str, unknown))}.")
    values = {**defaults, **parameters}
    for key, value in values.items():
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise PipelineError(f"{key} must be a real number, not {type(value).__name__}.")
        if key == "order":
            if not isinstance(value, Integral):
                raise PipelineError("order must be an integer, without truncation.")
            value = int(value)
            if not MIN_FILTER_ORDER <= value <= MAX_FILTER_ORDER:
                raise PipelineError(f"order must be between {MIN_FILTER_ORDER} and {MAX_FILTER_ORDER}.")
        else:
            try:
                value = float(value)
            except (ValueError, OverflowError) as exc:
                raise PipelineError(f"{key} must be finite.") from exc
            if not math.isfinite(value):
                raise PipelineError(f"{key} must be finite.")
            if key == "gain":
                if not MIN_GAIN <= value <= MAX_GAIN:
                    raise PipelineError(f"gain must be between {MIN_GAIN} and {MAX_GAIN}.")
            elif key == "q":
                if not MIN_NOTCH_Q <= value <= MAX_NOTCH_Q:
                    raise PipelineError(f"q must be between {MIN_NOTCH_Q} and {MAX_NOTCH_Q}.")
            elif value <= 0:
                raise PipelineError(f"{key} must be positive.")
            if value == 0:
                value = 0.0  # canonicalize negative zero
        values[key] = value
    if operation == ProcessingOperation.BANDPASS and values["high_hz"] <= values["low_hz"]:
        raise PipelineError("Band-pass upper cutoff must be greater than lower cutoff.")
    return MappingProxyType(dict(sorted(values.items())))


@dataclass(frozen=True)
class ProcessingStep:
    operation: ProcessingOperation | str
    parameters: Mapping[str, Any] = field(default_factory=dict)
    step_id: str = field(default_factory=lambda: uuid4().hex)

    def __post_init__(self) -> None:
        try:
            operation = ProcessingOperation(self.operation)
        except (ValueError, TypeError) as exc:
            raise PipelineError(f"Unsupported operation: {self.operation!r}.") from exc
        if not isinstance(self.step_id, str) or not self.step_id.strip():
            raise PipelineError("step_id must be a non-empty string.")
        object.__setattr__(self, "operation", operation)
        object.__setattr__(self, "parameters", _canonical_parameters(operation, self.parameters))

    @property
    def specification(self) -> dict[str, Any]:
        """Detached, JSON-compatible recipe entry; editing it cannot edit this step."""
        return {"step_id": self.step_id, "operation": self.operation.value,
                "parameters": dict(self.parameters)}


@dataclass(frozen=True)
class SignalMetadata:
    sample_rate: int
    shape: tuple[int, ...]

    @property
    def total_samples(self) -> int:
        return self.shape[0]

    @property
    def num_channels(self) -> int:
        return 1 if len(self.shape) == 1 else self.shape[1]

    @property
    def duration_seconds(self) -> float:
        return self.total_samples / self.sample_rate

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * 8


@dataclass(frozen=True)
class AudioSnapshot:
    """Committed float64 data backed by immutable bytes, not a writable ndarray.

    Each samples access creates only a read-only array header, not a data copy.
    Changing that header's shape cannot alter committed metadata; setflags cannot
    make the byte-backed array writable. Data is copied only when committing.
    """

    _buffer: bytes = field(repr=False)
    metadata: SignalMetadata
    signal_id: str
    original_source_id: str

    @property
    def samples(self) -> np.ndarray:
        return np.frombuffer(self._buffer, dtype=np.float64).reshape(self.metadata.shape)

    @property
    def sample_rate(self) -> int:
        return self.metadata.sample_rate

    @property
    def duration_seconds(self) -> float:
        return self.metadata.duration_seconds

    @property
    def num_channels(self) -> int:
        return self.metadata.num_channels

    @property
    def total_samples(self) -> int:
        return self.metadata.total_samples


def _validate_signal(samples: np.ndarray, sample_rate: int) -> None:
    if (isinstance(sample_rate, (bool, np.bool_)) or not isinstance(sample_rate, Integral)
            or sample_rate <= 0):
        raise PipelineError("sample_rate must be a positive integer, without truncation.")
    if not isinstance(samples, np.ndarray) or samples.dtype.kind not in "fiu":
        raise PipelineError("samples must be a real numeric NumPy array.")
    if samples.ndim not in (1, 2) or samples.size == 0:
        raise PipelineError("samples must be non-empty with shape (frames,) or (frames, channels).")
    if not np.all(np.isfinite(samples)):
        raise PipelineError("samples contain NaN or Inf values.")


@dataclass(frozen=True)
class StepExecution:
    step: ProcessingStep
    input_id: str
    output_id: str
    input_metadata: SignalMetadata
    output_metadata: SignalMetadata
    measured_parameters: Mapping[str, Any]
    notes: tuple[str, ...]
    estimated_working_bytes: int


@dataclass(frozen=True)
class PipelineResult:
    revision_id: str
    original_source_id: str
    original_signal_id: str
    final_audio: AudioSnapshot
    executions: tuple[StepExecution, ...]
    numerical_version: tuple[str, ...] = _NUMERICAL_VERSION


@dataclass(frozen=True)
class ProcessingPipeline:
    """Immutable committed pipeline. Append/edit/remove/reset return a new value."""

    original: AudioSnapshot
    steps: tuple[ProcessingStep, ...]
    result: PipelineResult
    limits: ResourceLimits

    @classmethod
    def from_samples(cls, samples: np.ndarray, sample_rate: int, *,
                     source_id: str | None = None,
                     limits: ResourceLimits | None = None) -> ProcessingPipeline:
        limits = limits if limits is not None else ResourceLimits()
        if not isinstance(limits, ResourceLimits):
            raise PipelineError("limits must be ResourceLimits.")
        # Check size before dtype conversion or copying the evidence.
        if not isinstance(samples, np.ndarray):
            raise PipelineError("samples must be a real numeric NumPy array.")
        size = int(samples.size) * 8
        limits.check(size, 2 * size)  # conversion plus immutable evidence copy
        _validate_signal(samples, sample_rate)
        if source_id is not None and (not isinstance(source_id, str) or not source_id.strip()):
            raise PipelineError("source_id must be a non-empty string.")
        try:
            with np.errstate(over="ignore", invalid="ignore"):
                normalized = np.asarray(samples, dtype=np.float64)
            _validate_signal(normalized, sample_rate)
            data = normalized.tobytes(order="C")
        except MemoryError as exc:
            raise PipelineError("Unable to commit original audio within available memory.") from exc
        metadata = SignalMetadata(int(sample_rate), tuple(samples.shape))
        content = _digest({"sha256": hashlib.sha256(data).hexdigest(),
                           "shape": metadata.shape, "sample_rate": metadata.sample_rate,
                           "dtype": "float64"})
        source_id = source_id if source_id is not None else content
        identity = _digest({"source": source_id, "content": content})
        original = AudioSnapshot(data, metadata, identity, source_id)
        revision = _digest({"engine": _NUMERICAL_VERSION, "original": identity, "steps": []})
        result = PipelineResult(revision, source_id, identity, original, ())
        return cls(original, (), result, limits)

    @property
    def final(self) -> AudioSnapshot:
        return self.result.final_audio

    @property
    def revision_id(self) -> str:
        return self.result.revision_id

    def append(self, operation: ProcessingOperation | str, **parameters: Any) -> ProcessingPipeline:
        step_id = uuid4().hex
        try:
            step = ProcessingStep(operation, parameters, step_id)
        except PipelineError as exc:
            raise PipelineError(str(exc), step_id=step_id,
                                step_index=len(self.steps) + 1) from exc
        return self.recompute((*self.steps, step))

    def remove(self, step_id: str) -> ProcessingPipeline:
        self._step_index(step_id)
        return self.recompute(step for step in self.steps if step.step_id != step_id)

    def edit(self, step_id: str, **parameters: Any) -> ProcessingPipeline:
        """Patch a step's parameters, keeping its ID and filling existing values."""
        index = self._step_index(step_id)
        previous = self.steps[index]
        try:
            replacement = ProcessingStep(previous.operation,
                                         {**previous.parameters, **parameters}, previous.step_id)
        except PipelineError as exc:
            raise PipelineError(str(exc), step_id=step_id, step_index=index + 1) from exc
        return self.recompute((*self.steps[:index], replacement, *self.steps[index + 1:]))

    def reset(self) -> ProcessingPipeline:
        return self.recompute(())

    def _step_index(self, step_id: str) -> int:
        for index, step in enumerate(self.steps):
            if step.step_id == step_id:
                return index
        raise PipelineError(f"Unknown step_id: {step_id!r}.")

    def recompute(self, steps: Iterable[ProcessingStep] | None = None) -> ProcessingPipeline:
        """Preflight the full recipe, replay, then return a committed revision.

        No input/output audio cache is used. A raised PipelineError leaves self
        and every earlier revision unchanged, including when a later step fails.
        """
        recipe = self.steps if steps is None else tuple(steps)
        if any(not isinstance(step, ProcessingStep) for step in recipe):
            raise PipelineError("Recipes must contain ProcessingStep values.")
        if len({step.step_id for step in recipe}) != len(recipe):
            raise PipelineError("Step IDs must be unique within a recipe.")
        estimates = []
        meta = self.original.metadata
        # Current output remains live until caller commits the returned revision.
        retained = self.original.metadata.nbytes
        if self.final is not self.original:
            retained += self.final.metadata.nbytes
        for index, step in enumerate(recipe, start=1):
            try:
                for key in ("cutoff_hz", "low_hz", "high_hz", "center_hz"):
                    if key in step.parameters and step.parameters[key] >= meta.sample_rate / 2:
                        raise PipelineError(f"{key} must be below Nyquist ({meta.sample_rate / 2} Hz).")
                frames = meta.total_samples
                if step.operation == ProcessingOperation.SPEED:
                    ratio = frames / step.parameters["speed_factor"]
                    if not math.isfinite(ratio):
                        raise PipelineError("Speed expansion exceeds finite frame-count limits.")
                    frames = max(1, round(ratio))
                shape = (frames, *meta.shape[1:])
                output_meta = SignalMetadata(meta.sample_rate, shape)
                estimate = retained + meta.nbytes + 8 * max(meta.nbytes, output_meta.nbytes)
                if step.operation == ProcessingOperation.SPECTRAL_REDUCTION:
                    from .noise_reduction import profile_indices, estimate_spectral_working_bytes
                    _, _, window = profile_indices(meta.total_samples, meta.sample_rate, step.parameters)
                    estimate = retained + meta.nbytes + estimate_spectral_working_bytes(
                        meta.total_samples, meta.num_channels, window)
                self.limits.check(output_meta.nbytes, estimate)
                estimates.append((output_meta, estimate))
                meta = output_meta
            except (ProcessingError, ValueError, OverflowError) as exc:
                raise PipelineError(str(exc), step_id=step.step_id, step_index=index) from exc
        revision = _digest({"engine": _NUMERICAL_VERSION, "original": self.original.signal_id,
                            "steps": [step.specification for step in recipe]})
        current = self.original.samples
        current_meta = self.original.metadata
        current_id = self.original.signal_id
        executions = []
        for index, (step, (expected, estimate)) in enumerate(zip(recipe, estimates), start=1):
            try:
                # Read-only inputs protect the source and earlier results from
                # accidental writes by an operation. Existing DSP makes its own copies.
                current.setflags(write=False)
                parameters = dict(step.parameters)
                if step.operation == ProcessingOperation.SPECTRAL_REDUCTION:
                    parameters.update(max_buffer_bytes=self.limits.max_buffer_bytes,
                                      max_working_bytes=self.limits.max_working_bytes)
                processed = process_audio(current, current_meta.sample_rate,
                                          step.operation, **parameters)
                _validate_signal(processed.samples, processed.sample_rate)
                if (tuple(processed.samples.shape) != expected.shape
                        or processed.sample_rate != expected.sample_rate):
                    raise PipelineError("Operation returned unexpected sample-rate/shape metadata.")
                output_id = _digest({"engine": _NUMERICAL_VERSION, "parent": current_id,
                                     "operation": step.operation.value,
                                     "parameters": dict(step.parameters)})
                executions.append(StepExecution(
                    step, current_id, output_id, current_meta, expected,
                    _freeze(processed.parameters), tuple(processed.notes), estimate,
                ))
                current = processed.samples
                current_meta, current_id = expected, output_id
            except (ProcessingError, ValueError, TypeError, OverflowError, MemoryError) as exc:
                raise PipelineError(str(exc), step_id=step.step_id, step_index=index) from exc
        if recipe:
            # Only the final output is frozen/copied; intermediate audio is released.
            try:
                final = AudioSnapshot(np.asarray(current, dtype=np.float64).tobytes(order="C"),
                                      current_meta, current_id, self.original.original_source_id)
            except MemoryError as exc:
                raise PipelineError("Unable to commit final audio within available memory.") from exc
        else:
            final = self.original
        result = PipelineResult(revision, self.original.original_source_id,
                                self.original.signal_id, final, tuple(executions))
        return ProcessingPipeline(self.original, recipe, result, self.limits)
