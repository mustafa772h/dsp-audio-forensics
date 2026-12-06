"""Deterministic pipeline numerics, provenance, immutability and resource tests."""
import json
import os
import subprocess
import sys
import warnings
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

import core.processing_pipeline as engine
from core.audio_processing import ProcessingOperation, process_audio
from core.processing_pipeline import (
    PipelineError, ProcessingPipeline, ProcessingStep, ResourceLimits,
)


@pytest.fixture
def samples():
    t = np.arange(1600) / 8000
    return .25 * np.sin(2 * np.pi * 600 * t) + .15 * np.sin(2 * np.pi * 2600 * t)


@pytest.mark.parametrize("operation,parameters", [
    ("reverse", {}), ("lowpass", {"cutoff_hz": 1000}),
    ("highpass", {"cutoff_hz": 1000}),
    ("bandpass", {"low_hz": 300, "high_hz": 1600}),
    ("notch", {"center_hz": 600}),
    ("speed", {"speed_factor": .75}), ("gain", {"gain": 2}),
])
@pytest.mark.parametrize("stereo", [False, True])
def test_single_step_matches_dispatcher(samples, operation, parameters, stereo):
    x = np.column_stack([samples, -samples / 2]) if stereo else samples
    pipeline = ProcessingPipeline.from_samples(x, 8000).append(operation, **parameters)
    expected = process_audio(x, 8000, operation, **parameters)
    np.testing.assert_array_equal(pipeline.final.samples, expected.samples)
    assert pipeline.final.sample_rate == expected.sample_rate
    assert pipeline.final.num_channels == expected.num_channels
    execution = pipeline.result.executions[0]
    assert execution.input_metadata.total_samples == len(x)
    assert execution.output_metadata == pipeline.final.metadata
    assert execution.measured_parameters == expected.parameters


def test_reverse_bandpass_gain_direct_composition(samples):
    steps = (ProcessingStep("reverse"), ProcessingStep("bandpass", {"low_hz": 300, "high_hz": 1600}),
             ProcessingStep("gain", {"gain": 2}))
    pipeline = ProcessingPipeline.from_samples(samples, 8000, source_id="case-1").recompute(steps)
    direct = samples
    for step in steps:
        direct = process_audio(direct, 8000, step.operation, **step.parameters).samples
    np.testing.assert_array_equal(pipeline.final.samples, direct)
    assert len(pipeline.result.executions) == 3
    for previous, following in zip(pipeline.result.executions, pipeline.result.executions[1:]):
        assert following.input_id == previous.output_id
        assert following.input_metadata == previous.output_metadata
    assert pipeline.result.executions[-1].output_id == pipeline.final.signal_id


def test_operation_order_matches_mathematics(samples):
    # Speed shifts the 600 Hz tone across a fixed lowpass cutoff.
    original = ProcessingPipeline.from_samples(samples, 8000)
    a = original.append("speed", speed_factor=2).append("lowpass", cutoff_hz=900)
    b = original.append("lowpass", cutoff_hz=900).append("speed", speed_factor=2)
    direct_a = process_audio(process_audio(samples, 8000, "speed", speed_factor=2).samples,
                             8000, "lowpass", cutoff_hz=900).samples
    direct_b = process_audio(process_audio(samples, 8000, "lowpass", cutoff_hz=900).samples,
                             8000, "speed", speed_factor=2).samples
    np.testing.assert_array_equal(a.final.samples, direct_a)
    np.testing.assert_array_equal(b.final.samples, direct_b)
    assert not np.allclose(a.final.samples, b.final.samples)
    assert a.final.signal_id != b.final.signal_id


def test_preservation_and_immutable_buffers_parameters_and_metadata(samples):
    before = samples.copy()
    params = {"gain": 2}
    step = ProcessingStep("gain", params)
    params["gain"] = 7
    original = ProcessingPipeline.from_samples(samples, 8000, source_id="evidence")
    pipeline = original.recompute((step,))
    samples[:] = 0  # caller-owned array is independent from original evidence
    np.testing.assert_array_equal(original.final.samples, before)
    np.testing.assert_array_equal(pipeline.final.samples, before * 2)
    for snapshot in (pipeline.original, pipeline.final):
        with pytest.raises(ValueError):
            snapshot.samples[0] = 1
        with pytest.raises(ValueError):
            snapshot.samples.setflags(write=True)
        view = snapshot.samples
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            view.shape = (len(before), 1)
        assert snapshot.samples.shape == before.shape
    with pytest.raises(TypeError):
        step.parameters["gain"] = 3
    with pytest.raises(TypeError):
        pipeline.result.executions[0].measured_parameters["gain"] = 3
    with pytest.raises(FrozenInstanceError):
        step.step_id = "changed"
    spec = step.specification
    spec["parameters"]["gain"] = 7
    assert step.parameters["gain"] == 2
    assert pipeline.original is original.original
    assert pipeline.original.original_source_id == "evidence"


def test_failed_proposals_preserve_committed_revision(samples):
    pipeline = ProcessingPipeline.from_samples(samples, 8000).append("reverse").append("gain", gain=2)
    result = pipeline.result
    output = pipeline.final.samples.copy()
    for action in (
        lambda: pipeline.append("unknown"),
        lambda: pipeline.append("bandpass", low_hz=2000, high_hz=1000),
        lambda: pipeline.append("lowpass", cutoff_hz=5000),
        lambda: pipeline.edit(pipeline.steps[1].step_id, gain=np.nan),
        lambda: pipeline.remove("missing"),
    ):
        with pytest.raises(PipelineError):
            action()
        assert pipeline.result is result
        np.testing.assert_array_equal(pipeline.final.samples, output)
    with pytest.raises(PipelineError, match="Nyquist") as failure:
        pipeline.append("lowpass", cutoff_hz=5000)
    assert failure.value.step_index == 3
    assert failure.value.step_id


def test_later_runtime_failure_does_not_commit_partial_recipe(samples):
    pipeline = ProcessingPipeline.from_samples(samples, 8000).append("gain", gain=2)
    old = pipeline.final
    steps = (*pipeline.steps, ProcessingStep("speed", {"speed_factor": 1600}),
             ProcessingStep("lowpass", {"cutoff_hz": 1000}))
    with pytest.raises(PipelineError, match="too short") as failure:
        pipeline.recompute(steps)
    assert failure.value.step_index == 3
    assert pipeline.final is old
    assert len(pipeline.steps) == 1


def test_remove_edit_reset_and_detached_revision_history(samples):
    original = ProcessingPipeline.from_samples(samples, 8000)
    first = original.append("reverse").append("gain", gain=2).append("lowpass", cutoff_hz=1000)
    edited = first.edit(first.steps[1].step_id, gain=.5)
    assert edited.steps[1].step_id == first.steps[1].step_id
    expected = process_audio(samples[::-1] * .5, 8000, "lowpass", cutoff_hz=1000).samples
    np.testing.assert_array_equal(edited.final.samples, expected)
    assert edited.result.executions[2].input_id != first.result.executions[2].input_id
    removed = first.remove(first.steps[0].step_id)
    expected = process_audio(samples * 2, 8000, "lowpass", cutoff_hz=1000).samples
    np.testing.assert_array_equal(removed.final.samples, expected)
    assert len(first.steps) == 3
    reset = first.reset()
    assert reset.steps == () and reset.result.executions == ()
    assert reset.final is original.original
    assert reset.revision_id == original.revision_id


@pytest.mark.parametrize("factor", [.5, .75, 1, 1.25, 2, 10000])
def test_varispeed_metadata_and_pitch(samples, factor):
    pipeline = ProcessingPipeline.from_samples(samples, 8000).append("speed", speed_factor=factor)
    assert pipeline.final.total_samples == max(1, round(len(samples) / factor))
    assert pipeline.final.duration_seconds == pipeline.final.total_samples / 8000
    assert pipeline.final.sample_rate == 8000
    assert pipeline.result.executions[0].measured_parameters["pitch_shift"] is True


def test_varispeed_shifts_tone_frequency():
    t = np.arange(8000) / 8000
    x = np.sin(2 * np.pi * 400 * t)
    result = ProcessingPipeline.from_samples(x, 8000).append("speed", speed_factor=2).final
    f = np.fft.rfftfreq(result.total_samples, 1 / result.sample_rate)
    assert f[np.argmax(abs(np.fft.rfft(result.samples))) ] == pytest.approx(800)


def test_gain_keeps_overrange_data():
    pipeline = ProcessingPipeline.from_samples(np.array([.8, -.7]), 8000).append("gain", gain=4)
    np.testing.assert_array_equal(pipeline.final.samples, [3.2, -2.8])


def test_reproducible_recipe_and_source_sensitive_identities(samples):
    step = ProcessingStep("gain", {"gain": 2}, step_id="fixed")
    a = ProcessingPipeline.from_samples(samples, 8000, source_id="a").recompute((step,))
    b = ProcessingPipeline.from_samples(samples.copy(), 8000, source_id="a").recompute((step,))
    again = a.recompute()
    assert a.revision_id == b.revision_id == again.revision_id
    assert a.final.signal_id == b.final.signal_id == again.final.signal_id
    np.testing.assert_array_equal(a.final.samples, b.final.samples)
    assert a.original.original_source_id == "a"
    for changed in (
        ProcessingPipeline.from_samples(samples, 8000, source_id="b"),
        ProcessingPipeline.from_samples(samples + .001, 8000, source_id="a"),
        ProcessingPipeline.from_samples(samples, 16000, source_id="a"),
    ):
        result = changed.recompute((step,))
        assert result.final.signal_id != a.final.signal_id
        assert result.revision_id != a.revision_id
    assert ProcessingPipeline.from_samples(samples, 8000).original.signal_id == ProcessingPipeline.from_samples(samples.copy(), 8000).original.signal_id


def test_default_parameters_and_numpy_numbers_are_canonical(samples):
    a = ProcessingStep("lowpass", {"cutoff_hz": np.float32(1000)}, "fixed")
    b = ProcessingStep("lowpass", {"order": np.int64(4), "cutoff_hz": 1000.0}, "fixed")
    assert a.specification == b.specification
    assert json.dumps(a.specification, sort_keys=True) == json.dumps(b.specification, sort_keys=True)
    source = ProcessingPipeline.from_samples(samples, 8000)
    assert source.recompute((a,)).revision_id == source.recompute((b,)).revision_id


@pytest.mark.parametrize("operation,parameters", [
    ("reverse", {"extra": 1}), ("gain", {}), ("gain", {"gain": "2"}),
    ("gain", {"gain": True}), ("gain", {"gain": np.inf}),
    ("gain", {"gain": -1}), ("gain", {"gain": 9}),
    ("speed", {"speed_factor": 0}), ("speed", {"speed_factor": np.nan}),
    ("lowpass", {"cutoff_hz": 1000, "order": 4.5}),
    ("lowpass", {"cutoff_hz": 1000, "order": 4.0}),
    ("lowpass", {"cutoff_hz": 1000, "order": True}),
    ("lowpass", {"cutoff_hz": 1000, "order": 11}),
    ("lowpass", {"cutoff_hz": [1000]}),
    ("notch", {"center_hz": 600, "q": 0}),
    ("notch", {"center_hz": 600, "q": np.inf}),
])
def test_invalid_parameters_rejected(operation, parameters):
    with pytest.raises(PipelineError):
        ProcessingStep(operation, parameters)


@pytest.mark.parametrize("x,rate", [
    (np.zeros(0), 8000), (np.zeros((4, 0)), 8000),
    (np.zeros((2, 2, 2)), 8000), (np.array([np.nan]), 8000),
    (np.array([np.inf]), 8000), (np.ones(4), 0), (np.ones(4), 8000.5),
    (np.ones(4), True), (np.array([1j]), 8000), (np.array(["1"]), 8000),
])
def test_invalid_sources_rejected(x, rate):
    with pytest.raises(PipelineError):
        ProcessingPipeline.from_samples(x, rate)


def test_noncontiguous_stereo_and_integer_sources():
    x = np.arange(40, dtype=np.int16).reshape(20, 2)[::2]
    before = x.copy()
    pipeline = ProcessingPipeline.from_samples(x, 8000).append("reverse")
    np.testing.assert_array_equal(x, before)
    np.testing.assert_array_equal(pipeline.final.samples, before[::-1])
    assert pipeline.final.num_channels == 2
    assert pipeline.final.samples.dtype == np.float64


def test_resource_preflight_rejects_before_any_dsp_allocation(monkeypatch):
    original = ProcessingPipeline.from_samples(np.ones((100, 2)), 8000,
        limits=ResourceLimits(max_buffer_bytes=3200, max_working_bytes=100000))
    def forbidden(*args, **kwargs):
        pytest.fail("DSP must not execute when full recipe preflight fails")
    monkeypatch.setattr(engine, "process_audio", forbidden)
    for factor in (.01, 1e-320):
        with pytest.raises(PipelineError):
            original.recompute((ProcessingStep("reverse"), ProcessingStep("speed", {"speed_factor": factor})))
    assert original.final is original.original


def test_working_memory_budget_and_input_budget(monkeypatch):
    with pytest.raises(PipelineError, match="max_buffer_bytes"):
        ProcessingPipeline.from_samples(np.ones(100), 8000,
            limits=ResourceLimits(max_buffer_bytes=100, max_working_bytes=10000))
    source = ProcessingPipeline.from_samples(np.ones(100), 8000,
        limits=ResourceLimits(max_buffer_bytes=800, max_working_bytes=7999))
    with pytest.raises(PipelineError, match="max_working_bytes"):
        source.append("reverse")
    boundary = ProcessingPipeline.from_samples(np.ones(100), 8000,
        limits=ResourceLimits(max_buffer_bytes=800, max_working_bytes=8000))
    assert boundary.append("reverse").final.total_samples == 100


def test_duplicate_step_ids_and_invalid_recipe(samples):
    source = ProcessingPipeline.from_samples(samples, 8000)
    step = ProcessingStep("reverse")
    with pytest.raises(PipelineError, match="unique"):
        source.recompute((step, step))
    with pytest.raises(PipelineError, match="ProcessingStep"):
        source.recompute(("reverse",))


def test_dispatcher_input_is_readonly_and_failure_is_transactional(samples, monkeypatch):
    source = ProcessingPipeline.from_samples(samples, 8000)
    def bad_operation(x, *args, **kwargs):
        x[0] = 99
    monkeypatch.setattr(engine, "process_audio", bad_operation)
    with pytest.raises(PipelineError, match="read-only"):
        source.append("reverse")
    np.testing.assert_array_equal(source.final.samples, samples)


def test_unexpected_operation_output_rejected(samples, monkeypatch):
    source = ProcessingPipeline.from_samples(samples, 8000)
    original_dispatcher = engine.process_audio
    def wrong_rate(x, rate, operation, **parameters):
        return original_dispatcher(x, rate * 2, operation, **parameters)
    monkeypatch.setattr(engine, "process_audio", wrong_rate)
    with pytest.raises(PipelineError, match="unexpected"):
        source.append("reverse")
    assert source.steps == ()


def test_no_streamlit_import_required():
    script = """
import sys
from importlib.abc import MetaPathFinder
class RejectStreamlit(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == 'streamlit':
            raise AssertionError('Pipeline imported Streamlit')
sys.meta_path.insert(0, RejectStreamlit())
import numpy as np
from core.processing_pipeline import ProcessingPipeline
p = ProcessingPipeline.from_samples(np.array([.1, .2]), 8000).append('gain', gain=2)
assert p.final.samples.tolist() == [.2, .4]
assert 'streamlit' not in sys.modules
"""
    completed = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True,
                               text=True, timeout=30,
                               env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    assert completed.returncode == 0, completed.stderr


def test_recipe_json_roundtrip_keeps_stable_steps_and_results(samples):
    a = ProcessingPipeline.from_samples(samples, 8000).append("reverse").append("gain", gain=2)
    entries = json.loads(json.dumps([step.specification for step in a.steps]))
    recipe = tuple(ProcessingStep(**entry) for entry in entries)
    b = a.recompute(recipe)
    assert a.revision_id == b.revision_id
    assert a.final.signal_id == b.final.signal_id
    np.testing.assert_array_equal(a.final.samples, b.final.samples)
    assert a.result.numerical_version[0] == engine.ENGINE_VERSION


@pytest.mark.parametrize("limit", [0, -1, True, 1.5, "100"])
def test_invalid_resource_limits(limit):
    with pytest.raises(PipelineError):
        ResourceLimits(max_buffer_bytes=limit)


def test_preflight_counts_channels_for_expansion():
    limits = ResourceLimits(max_buffer_bytes=1600, max_working_bytes=100000)
    x = np.ones((100, 2))
    source = ProcessingPipeline.from_samples(x, 8000, limits=limits)
    with pytest.raises(PipelineError, match="max_buffer_bytes"):
        source.append("speed", speed_factor=.5)
    assert source.final.samples.nbytes == 1600


def test_no_extra_snapshot_per_step_and_original_is_shared(samples):
    source = ProcessingPipeline.from_samples(samples, 8000)
    revised = source.append("reverse").append("gain", gain=2)
    assert revised.original is source.original
    assert not any(hasattr(execution, "samples") for execution in revised.result.executions)
    assert np.shares_memory(revised.final.samples, revised.final.samples)


def test_extremely_short_reverse_gain_work_but_filter_fails():
    source = ProcessingPipeline.from_samples(np.array([.5]), 8000)
    committed = source.append("reverse").append("gain", gain=2)
    np.testing.assert_array_equal(committed.final.samples, [1])
    with pytest.raises(PipelineError, match="too short"):
        committed.append("lowpass", cutoff_hz=1000)
    np.testing.assert_array_equal(committed.final.samples, [1])
