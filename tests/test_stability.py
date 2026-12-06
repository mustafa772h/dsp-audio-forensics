"""Phase 7.0 scientific and state regression tests; no model downloads."""
import io
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from streamlit.testing.v1 import AppTest

import app
from core.audio_loader import AudioLoadError, load_audio_from_bytes
from core.audio_processing import (
    ProcessingError, apply_gain, reverse_audio, export_wav_bytes, prepare_audio_export,
)
from core.dtmf_decoder import _frame_dtmf_decision, _goertzel_power, decode_dtmf, synthesize_dtmf_sequence
from core.frequency_analysis import ChannelMode, FrequencyAnalysisError, compute_fft_spectrum, compute_spectrogram
from core.morse_decoder import decode_morse
from core.stereo_analysis import separate_stereo, export_component_wav


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_wav_rejected_without_changing_evidence(value):
    buffer = io.BytesIO()
    sf.write(buffer, np.array([0.0, value, 0.2]), 8000, format="WAV", subtype="FLOAT")
    evidence = buffer.getvalue()
    with pytest.raises(AudioLoadError, match="NaN or Inf"):
        load_audio_from_bytes(evidence, "invalid.wav")
    assert buffer.getvalue() == evidence


@pytest.mark.parametrize("function", [compute_fft_spectrum, compute_spectrogram, decode_morse, decode_dtmf])
def test_direct_analysis_refuses_nonfinite(function):
    with pytest.raises(FrequencyAnalysisError, match="NaN or Inf"):
        function(np.array([0.0, np.nan]), 8000)


@pytest.mark.parametrize("n", range(5))
def test_short_stft_has_truthful_settings(n):
    x = np.arange(n, dtype=float)
    result = compute_spectrogram(x, 8000)
    if n < 2:
        assert result.information and result.magnitude_db.shape == (0, 0)
        assert (result.nperseg, result.noverlap, result.hop_length) == (0, 0, 0)
    else:
        from scipy.signal import stft
        f, t, z = stft(x, fs=8000, window="hann", nperseg=n,
                       noverlap=n // 2, boundary=None, padded=False)
        assert result.nperseg == n
        assert result.noverlap == n // 2
        np.testing.assert_array_equal(result.frequencies_hz, f)
        np.testing.assert_array_equal(result.times_s, t)
        assert result.magnitude_db.shape == z.shape
    np.testing.assert_array_equal(x, np.arange(n))


def test_short_stft_rejects_invalid_explicit_overlap():
    with pytest.raises(FrequencyAnalysisError, match="noverlap"):
        compute_spectrogram(np.ones(2), 8000, noverlap=2)


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 255, 256, 500, 1000, 1500, 2047, 8000])
def test_window_defaults_are_valid_options(n):
    assert app._spectrogram_window_default(n) in (256, 512, 1024, 2048, 4096, 8192)


@pytest.mark.parametrize("operation", [lambda x: reverse_audio(x, 8000), lambda x: apply_gain(x, 8000, 2)])
def test_export_policy_depends_on_samples_not_operation(operation):
    original = np.array([1.5, -1.4, 0.25])
    before = original.copy()
    result = operation(original)
    exported = prepare_audio_export(result.samples, result.sample_rate)
    loaded = load_audio_from_bytes(exported.wav_bytes, "result.wav")
    preview = load_audio_from_bytes(exported.preview_wav, "preview.wav")
    assert loaded.subtype == "FLOAT"
    np.testing.assert_allclose(loaded.samples, result.samples, atol=1e-6)
    assert exported.preview_normalized
    assert np.max(np.abs(preview.samples)) <= 1.0
    np.testing.assert_array_equal(original, before)


def test_pcm_export_requires_explicit_overrange_policy():
    x = np.array([1.5, -1.5])
    with pytest.raises(ProcessingError, match="clipping"):
        export_wav_bytes(x, 8000, subtype="PCM_16")
    assert load_audio_from_bytes(export_wav_bytes(x, 8000), "auto.wav").subtype == "FLOAT"
    exported = prepare_audio_export(x, 8000, peak_normalize=True)
    loaded = load_audio_from_bytes(exported.wav_bytes, "normalized.wav")
    assert loaded.subtype == "PCM_16"
    np.testing.assert_allclose(loaded.samples, x / 1.5, atol=1 / 32768)
    np.testing.assert_array_equal(x, [1.5, -1.5])


def test_float32_overflow_is_rejected():
    with pytest.raises(ProcessingError, match="FLOAT32"):
        export_wav_bytes(np.array([1e100]), 8000)


def test_stereo_export_uses_same_safe_policy():
    x = np.array([[1.5, -1.5], [0.2, -0.2]])
    result = separate_stereo(x, 8000)
    loaded = load_audio_from_bytes(export_component_wav(result, "side"), "side.wav")
    assert loaded.subtype == "FLOAT"
    np.testing.assert_allclose(loaded.samples, result.side)


@pytest.mark.parametrize("amplitude_ratio,accepted", [(1, True), (2, True), (3, True), (5, False)])
def test_dtmf_twist_is_power_db(amplitude_ratio, accepted):
    t = np.arange(320) / 8000
    frame = (amplitude_ratio * np.sin(2 * np.pi * 697 * t)
             + np.sin(2 * np.pi * 1209 * t)) * np.hanning(320)
    symbol, _, _, low, high, _ = _frame_dtmf_decision(frame, 8000, energy_threshold=0)
    measured_twist = abs(10 * np.log10(low / high))
    assert (measured_twist <= 12) == accepted
    assert (symbol == "1") == accepted


def test_dtmf_event_powers_are_actual_best_frame_measurements():
    x = synthesize_dtmf_sequence("1", sample_rate=8000)
    result = decode_dtmf(x, 8000)
    assert result.sequence == "1"
    event = result.events[0]
    candidates = []
    for start in range(0, len(x) - 320 + 1, 120):
        frame = x[start:start + 320] * np.hanning(320)
        decision = _frame_dtmf_decision(frame, 8000, energy_threshold=result.diagnostics["energy_threshold"])
        if decision[0] == "1":
            candidates.append((decision[5], decision[3], decision[4]))
    _, low, high = max(candidates, key=lambda value: value[0])
    assert event.low_power == pytest.approx(low)
    assert event.high_power == pytest.approx(high)
    assert low > 0 and high > 0


def test_goertzel_power_matches_dft_bin():
    frame = np.random.default_rng(7).normal(size=320)
    k = int(0.5 + len(frame) * 697 / 8000)
    expected = abs(np.fft.rfft(frame)[k]) ** 2 / len(frame) ** 2
    assert _goertzel_power(frame, 8000, 697) == pytest.approx(expected)


class State(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


def test_decoder_identity_and_transactional_state(monkeypatch):
    state = State()
    monkeypatch.setattr(app.st, "session_state", state)
    app._init_processing_state("file")
    x = np.arange(100, dtype=float) / 100
    def identity(samples=x, kind="morse", channel=ChannelMode.MONO, settings=None, rate=8000, label="Original"):
        return app._decoder_request_identity(samples, rate, label, kind, channel, settings or {"sensitivity": .35})
    first = identity()
    app._sync_decoder_request(first)
    state.update(decode_result="old", decode_kind="morse", decode_error="old error")
    app._sync_decoder_request(first)
    assert state.decode_result == "old"
    for changed in [identity(samples=x + .01), identity(kind="dtmf"),
                    identity(channel=ChannelMode.LEFT), identity(settings={"sensitivity": .4}),
                    identity(rate=16000), identity(label="Processed")]:
        state.update(decode_result="old", decode_kind="morse", decode_error="old")
        app._sync_decoder_request(changed)
        assert state.decode_result is None and state.decode_kind is None and state.decode_error is None
    result = reverse_audio(x, 8000)
    app._commit_processing_result(result)
    previous_bytes = state.processed_wav_bytes
    state.update(decode_result="valid", speech_result="valid")
    broken = SimpleNamespace(samples=np.array([np.nan]), sample_rate=8000)
    with pytest.raises(ProcessingError):
        app._commit_processing_result(broken)
    assert state.processed_audio is result and state.processed_wav_bytes == previous_bytes
    assert state.decode_result == state.speech_result == "valid"
    app._clear_processed()
    assert state.processed_audio is None and state.decode_result is None and state.speech_result is None


@pytest.mark.parametrize("frames", [1, 2, 3, 4, 1000])
def test_streamlit_initializes_for_short_recordings(frames):
    script = f"""
import io
import numpy as np
import soundfile as sf
import app
buffer = io.BytesIO()
sf.write(buffer, np.zeros({frames}), 8000, format='WAV', subtype='PCM_16')
class Upload:
    name = 'short.wav'
    def getvalue(self): return buffer.getvalue()
original_uploader = app.st.file_uploader
try:
    app.st.file_uploader = lambda *args, **kwargs: Upload()
    app.main()
finally:
    app.st.file_uploader = original_uploader
"""
    at = AppTest.from_string(script).run(timeout=20)
    assert not at.exception


def test_streamlit_processing_failure_retains_valid_export_and_reset():
    script = """
import app
from core.audio_loader import load_audio_from_path
app._init_processing_state('fixture')
audio = load_audio_from_path('samples/morse_sos.wav')
app._render_processing_tab(audio, b'')
app._render_decoder_tab(audio)
"""
    at = AppTest.from_string(script).run(timeout=20)
    assert not at.exception
    at.button(key="proc_apply").click().run()
    previous = at.session_state["processed_wav_bytes"]
    at.button(key="dec_run_morse").click().run()
    assert at.session_state["decode_result"] is not None
    at.slider(key="dec_sens").set_value(.4).run()
    assert at.session_state["decode_result"] is None
    at.button(key="dec_run_morse").click().run()
    at.selectbox(key="dec_source").select("Processed Audio").run()
    assert at.session_state["decode_result"] is None
    at.button(key="dec_run_morse").click().run()
    at.selectbox(key="dec_kind").select("DTMF").run()
    assert at.session_state["decode_result"] is None
    at.button(key="dec_run_dtmf").click().run()
    assert at.session_state["decode_kind"] == "dtmf"
    at.selectbox(key="dec_kind").select("Morse Code").run()
    assert at.session_state["decode_result"] is None
    # Find the existing label rather than couple the test to its display spelling.
    operation = at.selectbox(key="proc_method")
    operation.select(next(v for v in operation.options if "Band" in v)).run()
    at.number_input(key="proc_low").set_value(3000)
    at.number_input(key="proc_high").set_value(1000)
    at.button(key="proc_apply").click().run()
    assert not at.exception
    assert at.session_state["processed_error"]
    assert at.session_state["processed_wav_bytes"] == previous
    at.button(key="proc_reset").click().run()
    assert at.session_state["processed_audio"] is None
    assert at.session_state["decode_result"] is None


def test_dtmf_ambiguous_low_group_is_not_a_message():
    t = np.arange(2400) / 8000
    x = sum(np.sin(2 * np.pi * f * t) for f in (697, 770, 1209))
    assert decode_dtmf(x, 8000).sequence == ""
