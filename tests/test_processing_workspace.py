"""Workspace integration: real DSP recipes, safe exports and Streamlit actions."""
import io
from dataclasses import replace

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import app
import core.processing_workspace as adapter
from core.audio_loader import load_audio_from_bytes
from core.audio_processing import ProcessingError, process_audio
from core.dtmf_decoder import decode_dtmf, synthesize_dtmf_sequence
from core.morse_decoder import decode_morse, synthesize_morse_audio
from core.processing_pipeline import PipelineError, ResourceLimits
from core.processing_workspace import ProcessingWorkspace
from core.speech_recognition import prepare_audio_source


@pytest.fixture
def samples():
    t = np.arange(1600) / 8000
    return .4 * np.sin(2 * np.pi * 600 * t) + .1 * np.sin(2 * np.pi * 2400 * t)


def make(samples, **kwargs):
    return ProcessingWorkspace.create(samples, 8000, source_id="evidence", **kwargs)


def assert_export(workspace):
    loaded = load_audio_from_bytes(workspace.export.wav_bytes, "final.wav")
    expected = workspace.pipeline.final.samples
    if workspace.normalize_export and np.max(abs(expected)) > 1:
        expected = expected / np.max(abs(expected))
    np.testing.assert_allclose(loaded.samples, expected, atol=1 / 32768)
    assert loaded.sample_rate == workspace.pipeline.final.sample_rate
    assert loaded.num_channels == workspace.pipeline.final.num_channels


def test_sequential_workspace_direct_composition_and_history(samples):
    before = samples.copy()
    workspace = make(samples)
    direct = samples
    for operation, parameters in [("reverse", {}), ("bandpass", {"low_hz": 300, "high_hz": 1600}),
                                  ("gain", {"gain": 2})]:
        workspace = workspace.append(operation, **parameters)
        direct = process_audio(direct, 8000, operation, **parameters).samples
        np.testing.assert_array_equal(workspace.pipeline.final.samples, direct)
        assert_export(workspace)
    assert len(workspace.pipeline.steps) == 3
    assert len(workspace.undo_recipes) == 3
    assert all(isinstance(recipe, tuple) for recipe in workspace.undo_recipes)
    assert all(not hasattr(step, "samples") for recipe in workspace.undo_recipes for step in recipe)
    np.testing.assert_array_equal(samples, before)


def test_undo_redo_reset_export_and_branching(samples):
    a = make(samples)
    b = a.append("reverse")
    c = b.append("gain", gain=4)
    d = c.append("speed", speed_factor=2)
    assert d.undo().pipeline.revision_id == c.pipeline.revision_id
    assert d.undo().undo().pipeline.revision_id == b.pipeline.revision_id
    assert d.undo().redo().pipeline.revision_id == d.pipeline.revision_id
    for workspace in (a, b, c, d, d.undo(), d.undo().redo(), d.reset()):
        assert_export(workspace)
    reset = d.reset()
    assert reset.pipeline.steps == ()
    np.testing.assert_array_equal(reset.pipeline.final.samples, samples)
    assert reset.undo().pipeline.revision_id == d.pipeline.revision_id
    branch = d.undo().append("gain", gain=.5)
    assert branch.redo_recipes == ()
    assert branch.redo() is branch
    assert a.undo() is a


def test_edit_middle_remove_and_failed_revision(samples):
    workspace = make(samples).append("reverse").append("gain", gain=2).append("lowpass", cutoff_hz=1500)
    gain = workspace.pipeline.steps[1]
    edited = workspace.edit(gain.step_id, gain=.5)
    expected = process_audio(samples[::-1] * .5, 8000, "lowpass", cutoff_hz=1500).samples
    np.testing.assert_array_equal(edited.pipeline.final.samples, expected)
    assert edited.undo().pipeline.revision_id == workspace.pipeline.revision_id
    removed = workspace.remove(gain.step_id)
    expected = process_audio(samples[::-1], 8000, "lowpass", cutoff_hz=1500).samples
    np.testing.assert_array_equal(removed.pipeline.final.samples, expected)
    result = workspace.pipeline.result
    exported = workspace.export
    with pytest.raises(PipelineError):
        workspace.append("bandpass", low_hz=3000, high_hz=1000)
    assert workspace.pipeline.result is result and workspace.export is exported


def test_export_preparation_failure_does_not_commit(samples, monkeypatch):
    workspace = make(samples).append("reverse")
    def fail(*args, **kwargs):
        raise ProcessingError("encoding failed")
    monkeypatch.setattr(adapter, "prepare_audio_export", fail)
    with pytest.raises(ProcessingError, match="encoding failed"):
        workspace.append("gain", gain=2)
    assert len(workspace.pipeline.steps) == 1
    assert len(workspace.undo_recipes) == 1


def test_stereo_speed_and_float_export(samples):
    x = np.column_stack([samples, -.5 * samples])
    workspace = make(x).append("gain", gain=8).append("reverse").append("speed", speed_factor=.5)
    assert workspace.pipeline.final.samples.shape == (3200, 2)
    assert workspace.pipeline.final.duration_seconds == .4
    assert load_audio_from_bytes(workspace.export.wav_bytes, "final.wav").subtype == "FLOAT"
    assert workspace.export.preview_normalized
    assert_export(workspace)
    normalized = workspace.set_export_normalization(True)
    assert normalized.pipeline is workspace.pipeline
    assert normalized.undo_recipes is workspace.undo_recipes
    assert_export(normalized)
    assert_export(normalized.undo())
    assert_export(normalized.undo().redo())
    assert np.max(abs(workspace.pipeline.final.samples)) > 1


def test_bounded_recipe_history_and_step_limit(samples):
    workspace = make(samples, max_history=2, max_steps=4)
    for _ in range(4):
        workspace = workspace.append("reverse")
    assert len(workspace.undo_recipes) == 2
    with pytest.raises(PipelineError, match="4 active steps"):
        workspace.append("reverse")
    for _ in range(2):
        workspace = workspace.undo()
        assert len(workspace.undo_recipes) + len(workspace.redo_recipes) == 2
    assert len(workspace.pipeline.steps) == 2
    assert workspace.undo() is workspace


@pytest.mark.parametrize("limits", [ResourceLimits(max_buffer_bytes=12800, max_working_bytes=500000),
                                   ResourceLimits(max_buffer_bytes=25600, max_working_bytes=200000)])
def test_workspace_preserves_engine_resource_limits(samples, limits):
    workspace = make(samples, limits=limits)
    with pytest.raises(PipelineError):
        workspace.append("speed", speed_factor=.01)
    assert workspace.pipeline.steps == ()


class State(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


def test_authoritative_mapping_and_failed_action_keeps_valid_results(samples, monkeypatch):
    state = State()
    monkeypatch.setattr(app.st, "session_state", state)
    app._init_processing_state("file1")
    workspace = make(samples).append("reverse")
    app._commit_workspace(workspace)
    assert state.processed_audio is workspace.pipeline.final
    state.update(decode_result="valid", speech_result="valid")
    assert not app._workspace_action("append", "gain", gain=99)
    assert state.workspace is workspace
    assert state.decode_result == state.speech_result == "valid"
    assert app._workspace_action("append", "gain", gain=2)
    assert state.decode_result is None and state.speech_result is None
    assert state.processed_wav_bytes is state.workspace.export.wav_bytes
    state.update(decode_result="valid", speech_result="valid")
    assert app._workspace_action("set_export_normalization", True)
    assert state.decode_result == state.speech_result == "valid"
    audio = load_audio_from_bytes(workspace.export.wav_bytes, "audio.wav")
    decoded, rate, _ = app._resolve_decode_source(audio, "Processed Audio")
    speech, speech_rate, _ = app._resolve_speech_source(audio, "Processed Audio")
    np.testing.assert_array_equal(decoded, state.workspace.pipeline.final.samples)
    np.testing.assert_array_equal(speech, decoded)
    assert rate == speech_rate == 8000
    prepared = prepare_audio_source(speech, rate, source_label="Processed Audio")
    assert prepared.sample_rate == 16000
    app._init_processing_state("file2")
    assert state.workspace is None and state.processed_audio is None
    assert state.processed_wav_bytes is None and state.speech_result is None
    assert state.decode_result is None and state.workspace_comparisons is None


@pytest.mark.parametrize("kind", ["morse", "dtmf"])
def test_final_signal_decoder_integration(kind):
    x = synthesize_morse_audio("SOS") if kind == "morse" else synthesize_dtmf_sequence("4826")
    workspace = make(x[::-1].copy()).append("reverse").append("gain", gain=.5)
    if kind == "morse":
        assert decode_morse(workspace.pipeline.final.samples, 8000).text == "SOS"
    else:
        assert decode_dtmf(workspace.pipeline.final.samples, 8000).sequence == "4826"


UI_SCRIPT = """
import app
from core.audio_loader import load_audio_from_path
app._init_processing_state('fixture')
audio = load_audio_from_path('samples/morse_sos.wav')
app._render_processing_tab(audio, b'')
app._render_decoder_tab(audio)
"""


def select_operation(at, word):
    widget = at.selectbox(key="proc_method")
    widget.select(next(label for label in widget.options if word in label)).run(timeout=20)


def test_ui_sequential_history_edits_navigation_and_comparison(monkeypatch):
    at = AppTest.from_string(UI_SCRIPT).run(timeout=20)
    at.button(key="proc_apply").click().run(timeout=20)
    first = at.session_state["workspace"].pipeline.revision_id
    select_operation(at, "Band")
    at.number_input(key="proc_low").set_value(300)
    at.number_input(key="proc_high").set_value(2000)
    at.button(key="proc_apply").click().run(timeout=20)
    second = at.session_state["workspace"].pipeline.revision_id
    select_operation(at, "Gain")
    at.slider(key="proc_gain").set_value(2)
    at.button(key="proc_apply").click().run(timeout=20)
    workspace = at.session_state["workspace"]
    assert len(workspace.pipeline.steps) == 3
    assert_export(workspace)
    # Select/edit the middle step using its real stable ID.
    step = workspace.pipeline.steps[1]
    at.selectbox(key="proc_edit_step").set_value(step.step_id).run()
    prefix = f"edit_{workspace.pipeline.revision_id[:16]}_{step.step_id}"
    at.number_input(key=f"{prefix}_high").set_value(1500)
    at.button(key="proc_save_edit").click().run(timeout=20)
    assert at.session_state["workspace"].pipeline.steps[1].parameters["high_hz"] == 1500
    assert_export(at.session_state["workspace"])
    at.button(key="proc_undo").click().run(timeout=20)
    assert at.session_state["workspace"].pipeline.revision_id == workspace.pipeline.revision_id
    at.button(key="proc_undo").click().run(timeout=20)
    assert at.session_state["workspace"].pipeline.revision_id == second
    at.button(key="proc_redo").click().run(timeout=20)
    assert at.session_state["workspace"].pipeline.revision_id == workspace.pipeline.revision_id
    at.button(key="proc_compare").click().run(timeout=20)
    assert at.session_state["workspace_comparisons"][0] == workspace.pipeline.revision_id
    assert len(at.session_state["workspace_comparisons"][1]) == 2
    # An unrelated widget rerun must not execute any pipeline DSP.
    def forbidden(*args, **kwargs):
        pytest.fail("Unrelated UI rerun executed DSP")
    import core.processing_pipeline as engine
    monkeypatch.setattr(engine, "process_audio", forbidden)
    at.checkbox(key="proc_compare_spec").check().run(timeout=20)
    assert not at.exception
    monkeypatch.undo()
    at.button(key="proc_compare").click().run(timeout=20)
    figures = at.session_state["workspace_comparisons"][1]
    assert len(figures) == 4
    assert figures[2].data[0].zmin == figures[3].data[0].zmin
    assert figures[2].data[0].zmax == figures[3].data[0].zmax
    at.button(key="proc_remove").click().run(timeout=20)
    assert len(at.session_state["workspace"].pipeline.steps) == 2
    assert at.session_state["workspace_comparisons"] is None
    at.button(key="proc_reset").click().run(timeout=20)
    assert at.session_state["workspace"].pipeline.steps == ()
    assert at.session_state["processed_audio"] is None
    assert_export(at.session_state["workspace"])
    assert not at.exception


def test_ui_failed_step_preserves_decoding_then_revision_clears_it():
    at = AppTest.from_string(UI_SCRIPT).run(timeout=20)
    at.button(key="proc_apply").click().run()
    at.button(key="dec_run_morse").click().run()
    before = at.session_state["workspace"]
    result = at.session_state["decode_result"]
    select_operation(at, "Band")
    at.number_input(key="proc_low").set_value(3000)
    at.number_input(key="proc_high").set_value(1000)
    at.button(key="proc_apply").click().run()
    assert at.session_state["workspace"].pipeline.revision_id == before.pipeline.revision_id
    assert at.session_state["decode_result"] == result
    assert at.error and "Processing failed" in at.error[0].value
    at.button(key="proc_undo").click().run()
    assert at.session_state["decode_result"] is None
    assert not at.exception


FULL_UI_SCRIPT = """
import io
import numpy as np
import soundfile as sf
import app
import streamlit as st
frames = 1600
x = np.column_stack([np.sin(2*np.pi*600*np.arange(frames)/8000)*.4,
                     np.sin(2*np.pi*900*np.arange(frames)/8000)*.3])
buffer = io.BytesIO()
sf.write(buffer, x, 8000, format='WAV')
class Upload:
    name = 'stereo.wav'
    def getvalue(self): return buffer.getvalue()
original_uploader = app.st.file_uploader
try:
    app.st.file_uploader = lambda *args, **kwargs: Upload()
    app.main()
finally:
    app.st.file_uploader = original_uploader
"""


def test_full_ui_final_fft_spectrogram_wave_stereo_and_speech_sources():
    at = AppTest.from_string(FULL_UI_SCRIPT).run(timeout=20)
    select_operation(at, "Speed")
    at.select_slider(key="proc_speed").set_value(2.0)
    at.button(key="proc_apply").click().run(timeout=20)
    for key in ("fft_source", "spec_source", "wave_source", "stereo_source"):
        at.selectbox(key=key).select("Final Processed Audio").run(timeout=20)
        assert not at.exception
    assert at.session_state["workspace"].pipeline.final.total_samples == 800
    assert at.number_input(key="fft_end").value == pytest.approx(.1)
    at.selectbox(key="speech_source").select("Processed Audio").run(timeout=20)
    at.selectbox(key="dec_source").select("Processed Audio").run(timeout=20)
    assert at.session_state["processed_audio"] is at.session_state["workspace"].pipeline.final
    assert not at.exception


def test_ui_speech_uses_final_samples_and_revision_invalidates_transcript(monkeypatch):
    from tests.test_speech_recognition import FakeModel
    model = FakeModel()
    monkeypatch.setattr(app, "model_is_available", lambda *args: True)
    monkeypatch.setattr(app, "_cached_speech_model", lambda *args: model)
    at = AppTest.from_string(FULL_UI_SCRIPT).run(timeout=20)
    select_operation(at, "Gain")
    at.slider(key="proc_gain").set_value(2)
    at.button(key="proc_apply").click().run(timeout=20)
    at.selectbox(key="speech_source").select("Processed Audio").run(timeout=20)
    at.button(key="speech_transcribe").click().run(timeout=20)
    final = at.session_state["workspace"].pipeline.final
    expected = prepare_audio_source(final.samples, final.sample_rate, source_label="Processed Audio")
    np.testing.assert_array_equal(model.calls[-1]["audio"], expected.samples)
    assert at.session_state["speech_result"].source_label == "Processed Audio"
    at.button(key="proc_apply").click().run(timeout=20)
    assert at.session_state["speech_result"] is None
    assert not at.exception


def test_ui_new_upload_clears_recipe_history_exports_and_sources():
    script = FULL_UI_SCRIPT.replace("name = 'stereo.wav'",
             "name = 'stereo-' + str(st.session_state.get('upload_version', 0)) + '.wav'")
    at = AppTest.from_string(script).run(timeout=20)
    at.button(key="proc_apply").click().run(timeout=20)
    previous = at.session_state["workspace"].pipeline.original.signal_id
    at.session_state["upload_version"] = 1
    at.run(timeout=20)
    workspace = at.session_state["workspace"]
    assert workspace.pipeline.original.signal_id != previous
    assert workspace.pipeline.steps == ()
    assert workspace.undo_recipes == workspace.redo_recipes == ()
    assert at.session_state["processed_audio"] is None
    assert at.session_state["processed_wav_bytes"] is None
    assert at.session_state["decode_result"] is None
    assert at.session_state["speech_result"] is None
    assert at.selectbox(key="fft_source").value == "Original Audio"
    assert not at.exception


def test_ui_new_step_after_undo_clears_redo_and_refreshes_export():
    at = AppTest.from_string(UI_SCRIPT).run(timeout=20)
    at.button(key="proc_apply").click().run(timeout=20)
    at.button(key="proc_apply").click().run(timeout=20)
    at.button(key="proc_undo").click().run(timeout=20)
    assert not at.button(key="proc_redo").disabled
    select_operation(at, "Gain")
    at.slider(key="proc_gain").set_value(2)
    at.button(key="proc_apply").click().run(timeout=20)
    assert at.button(key="proc_redo").disabled
    assert at.session_state["workspace"].redo_recipes == ()
    assert_export(at.session_state["workspace"])
    at.button(key="proc_undo").click().run(timeout=20)
    assert_export(at.session_state["workspace"])
    at.button(key="proc_redo").click().run(timeout=20)
    assert_export(at.session_state["workspace"])
    assert not at.exception


def test_live_single_operation_state_migrates_to_pipeline_once(samples, monkeypatch):
    state = State()
    monkeypatch.setattr(app.st, "session_state", state)
    app._init_processing_state("file")
    legacy = process_audio(samples, 8000, "gain", gain=2)
    app._commit_processing_result(legacy)
    source = make(samples)
    audio = load_audio_from_bytes(source.export.wav_bytes, "original.wav")
    workspace = app._ensure_workspace(audio)
    assert len(workspace.pipeline.steps) == 1
    assert workspace.pipeline.steps[0].parameters["gain"] == 2
    np.testing.assert_array_equal(workspace.pipeline.final.samples, audio.samples * 2)
    assert app._ensure_workspace(audio) is workspace
    assert state.processed_audio is workspace.pipeline.final
