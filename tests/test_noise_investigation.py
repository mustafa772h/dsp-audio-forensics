"""Measured synthetic restoration tests and transactional Streamlit workflows."""
import numpy as np
import pytest
from scipy import signal
from streamlit.testing.v1 import AppTest

import app
import core.noise_reduction as reduction
from core.audio_loader import load_audio_from_bytes, load_audio_from_path
from core.audio_processing import ProcessingError, apply_notch, process_audio
from core.frequency_analysis import ChannelMode, FrequencyAnalysisError
from core.noise_analysis import analyze_noise, measure_band_attenuation
from core.noise_reduction import spectral_noise_reduce, estimate_spectral_working_bytes
from core.processing_pipeline import ProcessingPipeline, ProcessingStep, PipelineError, ResourceLimits
from core.processing_workspace import ProcessingWorkspace


@pytest.fixture
def mixture():
    sr = 8000
    t = np.arange(3 * sr) / sr
    rng = np.random.default_rng(2026)
    clean = .3 * np.sin(2 * np.pi * 600 * t) + .15 * np.sin(2 * np.pi * 1200 * t)
    clean[:4000] = 0
    noisy = clean + .15 * rng.normal(size=t.size)
    return sr, clean, noisy


def test_known_tones_detected_without_classifying_useful_tone_as_noise():
    sr = 8000
    t = np.arange(sr * 3) / sr
    x = .5*np.sin(2*np.pi*1000*t) + .3*np.sin(2*np.pi*600*t)
    x += .02*np.random.default_rng(4).normal(size=t.size)
    before = x.copy()
    result = analyze_noise(x, sr)
    for frequency in (600, 1000):
        candidate = min(result.candidates, key=lambda c: abs(c.frequency_hz-frequency))
        assert candidate.frequency_hz == pytest.approx(frequency, abs=2)
        assert candidate.persistence >= .95 and candidate.persistent
        assert candidate.half_prominence_bandwidth_hz > 0
    expected_f, expected_psd = signal.welch(x, fs=sr, window="hann", nperseg=2048,
        noverlap=1024, detrend=False, scaling="density")
    np.testing.assert_array_equal(result.frequencies_hz, expected_f)
    np.testing.assert_allclose(result.psd, expected_psd, rtol=1e-12)
    np.testing.assert_array_equal(x, before)
    assert result.median_background_psd_db is not None


def test_tone_persistence_distinguishes_intermittent_burst():
    sr=8000
    t=np.arange(sr*4)/sr
    x=.02*np.random.default_rng(10).normal(size=t.size)
    x[:sr] += .5*np.sin(2*np.pi*1000*t[:sr])
    result=analyze_noise(x,sr)
    candidate=min(result.candidates,key=lambda c:abs(c.frequency_hz-1000))
    assert .1 < candidate.persistence < .5
    assert not candidate.persistent


def test_short_observation_does_not_invent_persistence():
    t=np.arange(2048)/8000
    result=analyze_noise(np.sin(2*np.pi*1000*t),8000)
    assert result.segment_count == 1
    assert result.candidates and all(c.persistence is None for c in result.candidates)


def test_notch_measured_attenuation_and_separate_useful_tone():
    sr=8000;t=np.arange(24000)/sr
    x=.5*np.sin(2*np.pi*1000*t)+.3*np.sin(2*np.pi*600*t)
    restored=apply_notch(x,sr,center_hz=1000,q=30).samples
    target=measure_band_attenuation(x,restored,sr,1000,bandwidth_hz=1000/30)
    useful=measure_band_attenuation(x,restored,sr,600,bandwidth_hz=20)
    assert target.attenuation_db > 40
    assert abs(useful.attenuation_db) < .1
    assert target.attenuation_db == pytest.approx(10*np.log10(target.before_power/target.after_power))


def test_controlled_broadband_snr_improvement(mixture):
    sr,clean,noisy=mixture
    restored=spectral_noise_reduce(noisy,sr,noise_start_s=0,noise_end_s=.5)
    selected=slice(5024,-1024)  # exclude the speech-like onset and recording edges
    signal_power=np.sum(clean[selected]**2)
    snr_before=10*np.log10(signal_power/np.sum((noisy[selected]-clean[selected])**2))
    snr_after=10*np.log10(signal_power/np.sum((restored.samples[selected]-clean[selected])**2))
    assert snr_after-snr_before > 6
    assert restored.samples.shape == noisy.shape
    assert restored.sample_rate == sr
    assert restored.parameters["profile_end_index"] == 4000
    assert restored.parameters["profile_sha256"]
    assert restored.parameters["profile_speech_band_power_fraction"][0] > 0


@pytest.mark.parametrize("frames", [32, 33, 127, 1024, 1025, 8001])
@pytest.mark.parametrize("stereo", [False, True])
def test_stft_istft_exact_length_and_reconstruction(frames, stereo):
    x=np.random.default_rng(13).normal(size=frames)
    if stereo:
        x=np.column_stack([x,-.5*x])
    before=x.copy()
    r=spectral_noise_reduce(x,8000,noise_start_s=0,noise_end_s=frames/8000,strength=0)
    assert r.samples.shape == x.shape
    np.testing.assert_allclose(r.samples,x,atol=2e-14)
    np.testing.assert_array_equal(x,before)
    assert r.parameters["effective_nperseg"] <= frames
    assert signal.check_NOLA("hann",r.parameters["effective_nperseg"],r.parameters["noverlap"])


def test_stereo_is_processed_per_channel_without_crosstalk(mixture):
    sr,_,x=mixture
    stereo=np.column_stack([x,-.5*x])
    result=spectral_noise_reduce(stereo,sr,noise_start_s=0,noise_end_s=.5)
    mono=spectral_noise_reduce(x,sr,noise_start_s=0,noise_end_s=.5)
    np.testing.assert_allclose(result.samples[:,0],mono.samples,atol=1e-14)
    np.testing.assert_allclose(result.samples[:,1],-.5*mono.samples,atol=1e-14)
    diagnostic=analyze_noise(stereo,sr,channel=ChannelMode.LEFT)
    assert diagnostic.candidates


@pytest.mark.parametrize("n", [0,1,2,3,4,16,31])
def test_short_and_empty_contract(n):
    x=np.zeros(n)
    observation=analyze_noise(x,8000)
    assert observation.information and not observation.candidates
    with pytest.raises(ProcessingError):
        spectral_noise_reduce(x,8000,noise_start_s=0,noise_end_s=max(n,1)/8000)


def test_silent_signal_has_no_fake_noise_floor_or_attenuation():
    x=np.zeros(8000)
    result=analyze_noise(x,8000)
    assert result.candidates == () and result.median_background_psd_db is None
    restored=spectral_noise_reduce(x,8000,noise_start_s=0,noise_end_s=.25)
    np.testing.assert_array_equal(restored.samples,x)
    measured=measure_band_attenuation(x,x,8000,1000,bandwidth_hz=30)
    assert measured.attenuation_db is None


@pytest.mark.parametrize("invalid", [np.nan,np.inf,-np.inf])
@pytest.mark.parametrize("function", [analyze_noise,spectral_noise_reduce])
def test_nonfinite_rejected(invalid,function):
    x=np.zeros(8000);x[100]=invalid
    kwargs={"noise_start_s":0,"noise_end_s":.25} if function is spectral_noise_reduce else {}
    with pytest.raises((ProcessingError,FrequencyAnalysisError),match="NaN or Inf"):
        function(x,8000,**kwargs)


@pytest.mark.parametrize("change", [
    {"noise_start_s":-.1}, {"noise_end_s":0}, {"noise_end_s":np.inf},
    {"strength":np.nan}, {"strength":True}, {"strength":5},
    {"attenuation_db":-1}, {"nperseg":1024.0}, {"nperseg":33},
    {"smooth_time_frames":2}, {"smooth_frequency_bins":33}, {"unknown":1},
])
def test_invalid_spectral_parameters(change):
    parameters={"noise_start_s":0,"noise_end_s":.25,**change}
    with pytest.raises(ProcessingError):
        spectral_noise_reduce(np.zeros(8000),8000,**parameters)
    with pytest.raises(PipelineError):
        ProcessingStep("spectral_reduction",parameters)


def test_profile_bounds_and_short_interval_fail_transactionally(mixture):
    sr,_,x=mixture
    workspace=ProcessingWorkspace.create(x,sr,source_id="evidence").append("reverse")
    for params in ({"noise_start_s":0,"noise_end_s":4},
                   {"noise_start_s":0,"noise_end_s":.001}):
        with pytest.raises(PipelineError):
            workspace.append("spectral_reduction",**params)
        assert len(workspace.pipeline.steps)==1
        assert workspace.pipeline.final.samples.flags.writeable is False


def test_pipeline_undo_redo_edit_remove_export_and_decoder_sources(mixture):
    sr,_,x=mixture
    original=x.copy()
    workspace=ProcessingWorkspace.create(x,sr,source_id="evidence")
    workspace=workspace.append("spectral_reduction",noise_start_s=0,noise_end_s=.5)
    restored=workspace.pipeline.final.samples.copy()
    workspace=workspace.append("gain",gain=2)
    np.testing.assert_array_equal(workspace.pipeline.final.samples,restored*2)
    assert workspace.undo().pipeline.steps[-1].operation.value == "spectral_reduction"
    np.testing.assert_array_equal(workspace.undo().redo().pipeline.final.samples,restored*2)
    entry=workspace.pipeline.steps[0]
    changed=workspace.edit(entry.step_id,strength=0)
    np.testing.assert_allclose(changed.pipeline.final.samples,x*2,atol=2e-14)
    np.testing.assert_array_equal(workspace.remove(entry.step_id).pipeline.final.samples,x*2)
    loaded=load_audio_from_bytes(workspace.export.wav_bytes,"restored.wav")
    np.testing.assert_allclose(loaded.samples,restored*2,atol=1/32768)
    np.testing.assert_array_equal(x,original)
    from tests.test_processing_workspace import State
    state=State()
    from unittest.mock import patch
    with patch.object(app.st,"session_state",state):
        app._commit_workspace(workspace)
        audio=load_audio_from_bytes(workspace.export.wav_bytes,"input.wav")
        decoded,_,_=app._resolve_decode_source(audio,"Processed Audio")
        speech,_,_=app._resolve_speech_source(audio,"Processed Audio")
        np.testing.assert_array_equal(decoded,workspace.pipeline.final.samples)
        np.testing.assert_array_equal(speech,decoded)


def test_resource_preflight_happens_before_stft(monkeypatch):
    x=np.zeros(8000)
    estimate=estimate_spectral_working_bytes(len(x),1,1024)
    limits=ResourceLimits(max_buffer_bytes=x.nbytes,max_working_bytes=estimate-1)
    pipeline=ProcessingPipeline.from_samples(x,8000,limits=limits)
    def forbidden(*args,**kwargs):
        pytest.fail("STFT allocated despite resource limit")
    monkeypatch.setattr(reduction.signal,"stft",forbidden)
    with pytest.raises(PipelineError,match="max_working_bytes"):
        pipeline.append("spectral_reduction",noise_start_s=0,noise_end_s=.5)
    with pytest.raises(ProcessingError,match="resource budget"):
        spectral_noise_reduce(x,8000,noise_start_s=0,noise_end_s=.5,max_working_bytes=100)
    with pytest.raises(ProcessingError,match="resource budget"):
        analyze_noise(x,8000,max_working_bytes=100)


def test_dispatcher_matches_direct_spectral_operation(mixture):
    sr,_,x=mixture
    direct=spectral_noise_reduce(x,sr,noise_start_s=0,noise_end_s=.5)
    dispatched=process_audio(x,sr,"spectral_reduction",noise_start_s=0,noise_end_s=.5)
    np.testing.assert_array_equal(direct.samples,dispatched.samples)


UI_SCRIPT = """
import numpy as np
import app
from core.audio_processing import export_wav_bytes
from core.audio_loader import load_audio_from_bytes
app._init_processing_state('noise-fixture')
sr=8000
t=np.arange(16000)/sr
x=.3*np.sin(2*np.pi*1000*t)+.12*np.sin(2*np.pi*600*t)
x += .05*np.random.default_rng(5).normal(size=len(t))
audio=load_audio_from_bytes(export_wav_bytes(x,sr),'noisy.wav')
app._render_processing_tab(audio,b'')
"""


def test_ui_diagnostics_explicit_notch_review_and_undo():
    at=AppTest.from_string(UI_SCRIPT).run(timeout=20)
    assert at.button(key="noise_apply_notch").disabled
    at.button(key="noise_analyze").click().run(timeout=20)
    assert at.session_state["workspace"].pipeline.steps == ()
    assert at.session_state["noise_diagnostics"][2].candidates
    at.checkbox(key="noise_notch_approve").check().run()
    at.button(key="noise_apply_notch").click().run(timeout=20)
    assert len(at.session_state["workspace"].pipeline.steps)==1
    assert at.session_state["noise_diagnostics"] is None
    at.button(key="noise_review_step").click().run(timeout=20)
    review=at.session_state["noise_comparison"]
    assert len(review[1])==3 and review[4].attenuation_db > 20
    assert review[2]
    at.button(key="proc_undo").click().run(timeout=20)
    assert at.session_state["workspace"].pipeline.steps==()
    assert at.session_state["noise_comparison"] is None
    at.button(key="proc_redo").click().run(timeout=20)
    assert len(at.session_state["workspace"].pipeline.steps)==1
    assert not at.exception


def test_ui_spectral_profile_edit_and_failed_step_recovery():
    at=AppTest.from_string(UI_SCRIPT).run(timeout=20)
    revision=at.session_state["workspace"].pipeline.revision_id
    prefix=f"noise_profile_{revision[:16]}"
    assert at.button(key="noise_apply_spectral").disabled
    at.checkbox(key=f"{prefix}_profile_confirm").check().run()
    at.number_input(key=f"{prefix}_noise_end").set_value(.25)
    at.button(key="noise_apply_spectral").click().run(timeout=20)
    workspace=at.session_state["workspace"]
    assert workspace.pipeline.steps[0].operation.value=="spectral_reduction"
    step=workspace.pipeline.steps[0]
    edit_prefix=f"edit_{workspace.pipeline.revision_id[:16]}_{step.step_id}"
    at.checkbox(key=f"{edit_prefix}_profile_confirm").check().run()
    at.slider(key=f"{edit_prefix}_noise_strength").set_value(0)
    at.button(key="proc_save_edit").click().run(timeout=20)
    assert at.session_state["workspace"].pipeline.steps[0].parameters["strength"]==0
    workspace=at.session_state["workspace"]
    prefix=f"noise_profile_{workspace.pipeline.revision_id[:16]}"
    at.checkbox(key=f"{prefix}_profile_confirm").check().run()
    at.number_input(key=f"{prefix}_noise_end").set_value(100)
    at.button(key="noise_apply_spectral").click().run(timeout=20)
    assert at.session_state["workspace"].pipeline.revision_id==workspace.pipeline.revision_id
    assert at.session_state["processed_error"]
    assert not at.exception


def test_provided_noisy_dtmf_is_only_observed_not_erased():
    from core.dtmf_decoder import decode_dtmf
    audio=load_audio_from_path("samples/dtmf_noisy.wav")
    before=audio.samples.copy()
    result=analyze_noise(audio.samples,audio.sample_rate)
    assert result.segment_count > 0
    assert decode_dtmf(audio.samples,audio.sample_rate).sequence == "4826"
    np.testing.assert_array_equal(audio.samples,before)


def test_editing_prior_speed_cannot_silently_move_profile_outside_signal(mixture):
    sr,_,x=mixture
    workspace=ProcessingWorkspace.create(x,sr,source_id="evidence")
    workspace=workspace.append("speed",speed_factor=2).append("spectral_reduction",
                  noise_start_s=0,noise_end_s=.5)
    revision=workspace.pipeline.revision_id
    with pytest.raises(PipelineError,match="duration"):
        workspace.edit(workspace.pipeline.steps[0].step_id,speed_factor=10)
    assert workspace.pipeline.revision_id == revision
    assert workspace.pipeline.final.total_samples == len(x)//2


def test_ui_notch_approval_resets_when_settings_change():
    at=AppTest.from_string(UI_SCRIPT).run(timeout=20)
    at.checkbox(key="noise_notch_approve").check().run()
    assert not at.button(key="noise_apply_notch").disabled
    at.number_input(key="noise_notch_q").set_value(20).run()
    assert at.button(key="noise_apply_notch").disabled
    assert not at.checkbox(key="noise_notch_approve").value


def test_overrange_spectral_pipeline_export_remains_float(mixture):
    sr,_,x=mixture
    workspace=ProcessingWorkspace.create(x,sr,source_id="evidence")
    workspace=workspace.append("spectral_reduction",noise_start_s=0,noise_end_s=.5).append("gain",gain=8)
    assert np.max(abs(workspace.pipeline.final.samples)) > 1
    loaded=load_audio_from_bytes(workspace.export.wav_bytes,"float.wav")
    assert loaded.subtype == "FLOAT"
    np.testing.assert_allclose(loaded.samples,workspace.pipeline.final.samples,atol=2e-7)
    assert workspace.export.preview_normalized


def test_analysis_stereo_cancellation_is_a_channel_choice_not_erasure():
    sr=8000;t=np.arange(16000)/sr
    tone=np.sin(2*np.pi*1000*t)
    stereo=np.column_stack([tone,-tone])
    left=analyze_noise(stereo,sr,channel=ChannelMode.LEFT)
    mixed=analyze_noise(stereo,sr,channel=ChannelMode.MIX)
    assert left.candidates
    assert mixed.candidates == () and mixed.median_background_psd_db is None
