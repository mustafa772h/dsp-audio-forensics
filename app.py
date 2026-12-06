"""DSP Audio Forensics System — Streamlit interface with sequential processing workspace.

Audio is processed by the Streamlit server: on this computer when launched
locally, or on the host server in a remote deployment. Model downloads and
Google Fonts may require network access.
"""

from __future__ import annotations

import hashlib
import json
import html
from dataclasses import replace
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core.processing_workspace import ProcessingWorkspace
from core.noise_analysis import analyze_noise, measure_band_attenuation
from core.noise_reduction import estimate_spectral_working_bytes

from core.audio_loader import (
    AudioData,
    AudioLoadError,
    compute_signal_statistics,
    downsample_for_display,
    load_audio_from_bytes,
)
from core.audio_processing import (
    ProcessedAudio,
    ProcessingError,
    ProcessingOperation,
    SPEED_FACTORS,
    prepare_audio_export,
)
from core.dtmf_decoder import DTMFDecodeError, DTMFDecodeResult, decode_dtmf
from core.frequency_analysis import (
    ChannelMode,
    FrequencyAnalysisError,
    available_channel_modes,
    compute_fft_spectrum,
    compute_spectrogram,
    downsample_spectrum_for_display,
    select_channel,
    slice_frequency_range,
)
from core.morse_decoder import (
    MorseDecodeError,
    MorseDecodeResult,
    decode_morse,
    estimate_morse_carrier,
)
from core.phonetic_decoder import interpret_phonetic_transcript
from core.speech_recognition import (
    SpeechRecognitionError,
    TranscriptionResult,
    audio_source_identity,
    download_model_files,
    export_transcript_json,
    export_transcript_srt,
    export_transcript_txt,
    load_local_model,
    model_directory,
    model_is_available,
    model_size_bytes,
    prepare_audio_source,
    transcribe_prepared,
)
from core.stereo_analysis import (
    StereoAnalysisError,
    StereoComponent,
    reconstruct_from_mid_side,
    separate_stereo,
)

APP_TITLE = "DSP Audio Forensics System"
APP_DESCRIPTION = (
    "A cybersecurity audio forensics workstation for analyzing external "
    "audio files, inspecting signal characteristics, and recovering "
    "hidden spectral patterns with digital signal processing."
)
MODEL_CACHE_ROOT = Path(__file__).resolve().parent / "models" / "faster-whisper"

CHANNEL_LABELS = {
    ChannelMode.MONO: "Mono",
    ChannelMode.LEFT: "Left Channel",
    ChannelMode.RIGHT: "Right Channel",
    ChannelMode.MIX: "Mono Mix",
}

PROCESS_LABELS = {
    ProcessingOperation.REVERSE: "Reverse Audio",
    ProcessingOperation.LOWPASS: "Low-Pass Filter",
    ProcessingOperation.HIGHPASS: "High-Pass Filter",
    ProcessingOperation.BANDPASS: "Band-Pass Filter",
    ProcessingOperation.NOTCH: "Notch Filter",
    ProcessingOperation.SPEED: "Playback Speed (Varispeed)",
    ProcessingOperation.GAIN: "Amplitude Scaling (Audio Gain)",
    ProcessingOperation.SPECTRAL_REDUCTION: "Spectral Noise Reduction",
}

STEREO_SIGNAL_LABELS = {
    StereoComponent.LEFT: "Left Channel",
    StereoComponent.RIGHT: "Right Channel",
    StereoComponent.MID: "Mid Signal  (L+R)/2",
    StereoComponent.SIDE: "Side Signal  (L−R)/2",
}


def _file_fingerprint(raw: bytes, file_name: str) -> str:
    digest = hashlib.sha256(raw).hexdigest()[:16]
    return f"{file_name}:{len(raw)}:{digest}"


def _clear_decode_state() -> None:
    for key in ("decode_result", "decode_error", "decode_kind", "decode_request_id"):
        if st.session_state.get(key) is not None:
            st.session_state[key] = None


def _decoder_request_identity(samples, sample_rate, source_label, kind, channel, settings):
    source_id = audio_source_identity(source_label, samples, sample_rate)
    parameters = json.dumps(
        {"kind": kind, "channel": channel.value, "settings": settings},
        sort_keys=True, allow_nan=False, separators=(",", ":"),
    )
    return source_id + ":" + parameters


def _sync_decoder_request(request_id: str) -> None:
    if st.session_state.get("decode_request_id") != request_id:
        _clear_decode_state()
        st.session_state.decode_request_id = request_id


def _commit_processing_result(result: ProcessedAudio, *, peak_normalize=False) -> None:
    # Compatibility helper for standalone single-result callers only.
    if st.session_state.get("workspace") is not None:
        raise ProcessingError("Use the committed workspace for pipeline results.")
    # Encode first; no committed state changes if processing/encoding fails.
    exported = prepare_audio_export(result.samples, result.sample_rate,
                                    peak_normalize=peak_normalize)
    st.session_state.update(
        processed_audio=result, processed_wav_bytes=exported.wav_bytes,
        processed_preview_wav=exported.preview_wav,
        processed_preview_normalized=exported.preview_normalized,
        processed_export_subtype=exported.subtype, processed_error=None,
    )
    _clear_decode_state()
    _clear_transcription_state()


def _commit_workspace(workspace: ProcessingWorkspace) -> None:
    """One authoritative source, with aliases for established decoder consumers."""
    old = st.session_state.get("workspace")
    changed = old is None or old.pipeline.revision_id != workspace.pipeline.revision_id
    active = bool(workspace.pipeline.steps)
    st.session_state.update(
        workspace=workspace,
        processed_audio=workspace.pipeline.final if active else None,
        processed_wav_bytes=workspace.export.wav_bytes if active else None,
        processed_preview_wav=workspace.export.preview_wav if active else None,
        processed_preview_normalized=workspace.export.preview_normalized,
        processed_export_subtype=workspace.export.subtype, processed_error=None,
    )
    if changed:
        st.session_state.workspace_comparisons = None
        st.session_state.analysis_cache = {}
        st.session_state.noise_diagnostics = None
        st.session_state.noise_review = None
        st.session_state.noise_comparison = None
        _clear_decode_state()
        _clear_transcription_state()


def _ensure_workspace(audio: AudioData) -> ProcessingWorkspace:
    workspace = st.session_state.get("workspace")
    if workspace is None:
        legacy = st.session_state.get("processed_audio")
        workspace = ProcessingWorkspace.create(
            audio.samples, audio.sample_rate,
            source_id=st.session_state.get("proc_file_id", audio.file_name),
        )
        # Migrate a live pre-workspace single-operation session once. Ignore
        # measured output fields: only canonical input parameters enter the recipe.
        if isinstance(legacy, ProcessedAudio):
            names = {
                ProcessingOperation.REVERSE: (),
                ProcessingOperation.LOWPASS: ("cutoff_hz", "order"),
                ProcessingOperation.HIGHPASS: ("cutoff_hz", "order"),
                ProcessingOperation.BANDPASS: ("low_hz", "high_hz", "order"),
                ProcessingOperation.NOTCH: ("center_hz", "q"),
                ProcessingOperation.SPEED: ("speed_factor",),
                ProcessingOperation.GAIN: ("gain",),
            }[legacy.operation]
            workspace = workspace.append(legacy.operation,
                        **{name: legacy.parameters[name] for name in names})
        _commit_workspace(workspace)
    return workspace


def _workspace_action(action: str, *args, **parameters) -> bool:
    try:
        workspace = st.session_state.workspace
        proposed = getattr(workspace, action)(*args, **parameters)
        if proposed is not workspace:
            _commit_workspace(proposed)
        else:
            st.session_state.processed_error = None
        return True
    except (ProcessingError, ValueError, MemoryError) as exc:
        st.session_state.processed_error = str(exc)
        return False


def _analysis_source(audio: AudioData, key: str) -> AudioData:
    options = ["Original Audio"]
    workspace = st.session_state.get("workspace")
    if workspace is not None:
        options.append("Final Processed Audio")
    selected = st.selectbox("Audio Source", options, key=f"{key}_source")
    identity = (st.session_state.get("proc_file_id", audio.file_name), selected,
                workspace.pipeline.revision_id if selected != "Original Audio" else "original")
    if st.session_state.get(f"{key}_view_identity") != identity:
        # A new source can have different duration/Nyquist/widget bounds.
        for widget in list(st.session_state):
            if widget.startswith(f"{key}_") and widget != f"{key}_source":
                del st.session_state[widget]
        st.session_state[f"{key}_view_identity"] = identity
    if selected == "Original Audio":
        return audio
    final = workspace.pipeline.final
    return replace(audio, file_name=f"final_{audio.file_name}", samples=final.samples,
                   sample_rate=final.sample_rate, total_samples=final.total_samples,
                   num_channels=final.num_channels, duration_seconds=final.duration_seconds)


def _cached_frequency_analysis(kind: str, audio: AudioData, **parameters):
    """One session-local result per tool; cache at most 16 MiB per result."""
    identity = (st.session_state.get(f"{kind}_view_identity"),
                json.dumps(parameters, sort_keys=True))
    cache = st.session_state.setdefault("analysis_cache", {})
    previous = cache.get(kind)
    if previous and previous[0] == identity:
        return previous[1]
    function = compute_fft_spectrum if kind == "fft" else compute_spectrogram
    result = function(audio.samples, audio.sample_rate, **parameters)
    size = sum(value.nbytes for value in vars(result).values() if isinstance(value, np.ndarray))
    cache.pop(kind, None)
    if size <= 16 * 1024 * 1024:
        cache[kind] = (identity, result)
    return result


def _spectrogram_window_default(total_samples: int) -> int:
    options = (256, 512, 1024, 2048, 4096, 8192)
    target = min(2048, max(1, total_samples))
    return max((value for value in options if value <= target), default=256)


def _init_processing_state(file_id: str) -> None:
    if st.session_state.get("proc_file_id") != file_id:
        for key in list(st.session_state):
            if key.startswith(("proc_", "edit_", "fft_", "spec_", "wave_", "stereo_", "dec_", "speech_", "noise_")):
                del st.session_state[key]
        st.session_state.workspace = None
        st.session_state.loaded_audio = None
        st.session_state.loaded_audio_id = None
        st.session_state.analysis_cache = {}
        st.session_state.workspace_comparisons = None
        st.session_state.proc_file_id = file_id
        st.session_state.processed_audio = None
        st.session_state.processed_wav_bytes = None
        st.session_state.processed_error = None
        st.session_state.decode_result = None
        st.session_state.decode_error = None
        st.session_state.decode_kind = None
        st.session_state.decode_request_id = None
        st.session_state.processed_preview_wav = None
        st.session_state.processed_preview_normalized = False
        st.session_state.processed_export_subtype = "PCM_16"
        _clear_transcription_state()


def _clear_transcription_state() -> None:
    st.session_state.speech_result = None
    st.session_state.speech_translation = None
    st.session_state.speech_error = None
    st.session_state.speech_request_id = None


def _clear_processed() -> None:
    if st.session_state.get("workspace") is not None:
        _commit_workspace(st.session_state.workspace.reset())
        return
    st.session_state.processed_audio = None
    st.session_state.processed_wav_bytes = None
    st.session_state.processed_error = None
    st.session_state.decode_result = None
    st.session_state.decode_error = None
    st.session_state.decode_kind = None
    st.session_state.decode_request_id = None
    st.session_state.processed_preview_wav = None
    st.session_state.processed_preview_normalized = False
    st.session_state.processed_export_subtype = "PCM_16"
    _clear_transcription_state()


@st.cache_resource(show_spinner=False)
def _cached_speech_model(cache_root: str, model_name: str):
    """Keep a local CPU model loaded across Streamlit reruns."""
    return load_local_model(cache_root, model_name)


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

        :root {
            --bg-0: #0b1220;
            --bg-1: #111a2b;
            --bg-2: #172033;
            --line: #243049;
            --text: #e6edf7;
            --muted: #9aa8c1;
            --accent: #3dd6c6;
            --accent-2: #5b8cff;
            --warn: #f0b429;
            --danger: #ff6b6b;
        }

        .stApp {
            background:
                radial-gradient(1200px 600px at 10% -10%, #1a2744 0%, transparent 55%),
                radial-gradient(900px 500px at 100% 0%, #13283a 0%, transparent 50%),
                linear-gradient(180deg, var(--bg-0), #080d18 100%);
            color: var(--text);
            font-family: 'IBM Plex Sans', sans-serif;
        }

        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1140px;
        }

        h1, h2, h3, h4 {
            font-family: 'IBM Plex Sans', sans-serif !important;
            letter-spacing: 0.01em;
        }

        .hero-title {
            font-size: 2.05rem;
            font-weight: 600;
            margin: 0 0 0.35rem 0;
            color: var(--text);
        }

        .hero-sub {
            color: var(--muted);
            font-size: 1.0rem;
            line-height: 1.55;
            max-width: 48rem;
            margin-bottom: 0.85rem;
        }

        .section-label {
            color: var(--accent);
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            margin-bottom: 0.35rem;
        }

        .card {
            background: linear-gradient(180deg, var(--bg-1), var(--bg-2));
            border: 1px solid var(--line);
            border-radius: 12px;
            padding: 0.95rem 1rem;
            min-height: 92px;
        }

        .card-label {
            color: var(--muted);
            font-size: 0.78rem;
            font-family: 'JetBrains Mono', monospace;
            margin-bottom: 0.35rem;
        }

        .card-value {
            color: var(--text);
            font-size: 1.15rem;
            font-weight: 600;
            word-break: break-word;
        }

        div[data-testid="stFileUploader"] {
            background: rgba(17, 26, 43, 0.65);
            border: 1px dashed #31506f;
            border-radius: 12px;
            padding: 0.6rem 0.8rem;
        }

        div[data-testid="stMetric"] {
            background: linear-gradient(180deg, var(--bg-1), var(--bg-2));
            border: 1px solid var(--line);
            border-radius: 12px;
            padding: 0.65rem 0.8rem;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 0.35rem;
            border-bottom: 1px solid #243049;
        }

        .stTabs [data-baseweb="tab"] {
            background: rgba(17, 26, 43, 0.7);
            border: 1px solid #243049;
            border-radius: 10px 10px 0 0;
            color: #9aa8c1;
            padding: 0.45rem 0.9rem;
        }

        .stTabs [aria-selected="true"] {
            background: rgba(61, 214, 198, 0.12);
            color: #e6edf7 !important;
            border-color: #3dd6c6;
        }

        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.3f} s"
    minutes = int(seconds // 60)
    rem = seconds - (minutes * 60)
    return f"{minutes}m {rem:.2f}s"


def _meta_card(label: str, value: str) -> None:
    st.markdown(
        f"""
        <div class="card">
            <div class="card-label">{html.escape(str(label))}</div>
            <div class="card-value">{html.escape(str(value))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _channel_selector(audio: AudioData, key_prefix: str) -> ChannelMode:
    modes = available_channel_modes(audio.num_channels)
    labels = [CHANNEL_LABELS[m] for m in modes]
    choice = st.selectbox(
        "Analysis Channel",
        options=labels,
        index=0,
        key=f"{key_prefix}_channel",
        help="Select which channel to analyze. Original audio is never modified.",
    )
    return modes[labels.index(choice)]


def _build_waveform_figure(
    audio: AudioData,
    channel: ChannelMode | None = None,
) -> go.Figure:
    if channel is None:
        plot_samples = audio.samples
        labels: list[str] | None = None
    else:
        plot_samples = select_channel(audio.samples, channel, copy=True)
        labels = [CHANNEL_LABELS[channel]]

    time_axis, display = downsample_for_display(plot_samples, audio.sample_rate)

    fig = go.Figure()
    accent_palette = ["#3dd6c6", "#5b8cff", "#f0b429", "#ff8fab"]

    if display.ndim == 1:
        fig.add_trace(
            go.Scattergl(
                x=time_axis,
                y=display,
                mode="lines",
                name=labels[0] if labels else "Mono",
                line={"color": accent_palette[0], "width": 1.2},
                hovertemplate="Time: %{x:.4f}s<br>Amplitude: %{y:.5f}<extra></extra>",
            )
        )
    else:
        for ch in range(display.shape[1]):
            fig.add_trace(
                go.Scattergl(
                    x=time_axis,
                    y=display[:, ch],
                    mode="lines",
                    name=f"Channel {ch + 1}",
                    line={
                        "color": accent_palette[ch % len(accent_palette)],
                        "width": 1.15,
                    },
                    hovertemplate=(
                        "Time: %{x:.4f}s<br>Amplitude: %{y:.5f}<extra></extra>"
                    ),
                )
            )

    fig.update_layout(
        title={
            "text": "Waveform",
            "x": 0.01,
            "xanchor": "left",
            "font": {"size": 16, "color": "#e6edf7"},
        },
        xaxis_title="Time (seconds)",
        yaxis_title="Amplitude",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(11,18,32,0.55)",
        font={"color": "#c9d4e5", "family": "IBM Plex Sans"},
        margin={"l": 55, "r": 20, "t": 50, "b": 50},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
        },
        hovermode="x unified",
        height=420,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#243049", zeroline=False)
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#243049",
        zeroline=True,
        zerolinecolor="#31506f",
    )
    return fig


def _build_fft_figure(
    frequencies: np.ndarray,
    magnitudes: np.ndarray,
    *,
    scale: str,
    dominant_hz: float | None,
    title: str,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=frequencies,
            y=magnitudes,
            mode="lines",
            name="Magnitude Spectrum",
            line={"color": "#3dd6c6", "width": 1.25},
            hovertemplate=(
                "Frequency: %{x:.2f} Hz<br>"
                "Magnitude: %{y:.4f}<extra></extra>"
            ),
        )
    )

    if dominant_hz is not None and frequencies.size > 0:
        # Draw a marker at the closest bin for visual emphasis.
        idx = int(np.argmin(np.abs(frequencies - dominant_hz)))
        fig.add_trace(
            go.Scattergl(
                x=[float(frequencies[idx])],
                y=[float(magnitudes[idx])],
                mode="markers",
                name=f"Dominant ≈ {dominant_hz:.2f} Hz",
                marker={"color": "#f0b429", "size": 10, "symbol": "diamond"},
                hovertemplate=(
                    f"Dominant: {dominant_hz:.2f} Hz<br>"
                    "Magnitude: %{y:.4f}<extra></extra>"
                ),
            )
        )
        fig.add_vline(
            x=dominant_hz,
            line_width=1,
            line_dash="dot",
            line_color="#f0b429",
            opacity=0.7,
        )

    y_title = "Magnitude (dB re 1.0 FS)" if scale == "db" else "Magnitude (linear)"
    fig.update_layout(
        title={
            "text": title,
            "x": 0.01,
            "xanchor": "left",
            "font": {"size": 16, "color": "#e6edf7"},
        },
        xaxis_title="Frequency (Hz)",
        yaxis_title=y_title,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(11,18,32,0.55)",
        font={"color": "#c9d4e5", "family": "IBM Plex Sans"},
        margin={"l": 60, "r": 20, "t": 55, "b": 50},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
        },
        hovermode="x unified",
        height=440,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#243049", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#243049", zeroline=False)
    return fig


def _build_spectrogram_figure(
    times: np.ndarray,
    frequencies: np.ndarray,
    magnitude_db: np.ndarray,
    *,
    title: str,
) -> go.Figure:
    fig = go.Figure(
        data=go.Heatmap(
            x=times,
            y=frequencies,
            z=magnitude_db,
            colorscale="Viridis",
            colorbar={
                "title": {"text": "dB re 1.0 FS", "side": "right"},
                "thickness": 14,
            },
            hovertemplate=(
                "Time: %{x:.4f}s<br>"
                "Frequency: %{y:.1f} Hz<br>"
                "Magnitude: %{z:.1f} dB"
                "<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title={
            "text": title,
            "x": 0.01,
            "xanchor": "left",
            "font": {"size": 16, "color": "#e6edf7"},
        },
        xaxis_title="Time (seconds)",
        yaxis_title="Frequency (Hz)",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(11,18,32,0.55)",
        font={"color": "#c9d4e5", "family": "IBM Plex Sans"},
        margin={"l": 60, "r": 20, "t": 55, "b": 50},
        height=480,
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    return fig


def _render_metadata(audio: AudioData) -> None:
    st.markdown('<div class="section-label">Audio Metadata</div>', unsafe_allow_html=True)
    row1 = st.columns(4)
    with row1[0]:
        _meta_card("File Name", audio.file_name)
    with row1[1]:
        _meta_card("File Format", audio.file_format)
    with row1[2]:
        _meta_card("Sample Rate", f"{audio.sample_rate:,} Hz")
    with row1[3]:
        _meta_card("Duration", _format_duration(audio.duration_seconds))

    row2 = st.columns(3)
    with row2[0]:
        _meta_card("Channels", f"{audio.num_channels} ({audio.channels_label})")
    with row2[1]:
        _meta_card("Total Samples", f"{audio.total_samples:,}")
    with row2[2]:
        _meta_card("File Size", audio.file_size_human)


def _render_statistics(audio: AudioData) -> None:
    stats = compute_signal_statistics(audio.samples)
    st.markdown('<div class="section-label">Signal Statistics</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Minimum Amplitude", f"{stats['min_amplitude']:.6f}")
    c2.metric("Maximum Amplitude", f"{stats['max_amplitude']:.6f}")
    c3.metric("RMS Amplitude", f"{stats['rms_amplitude']:.6f}")
    c4.metric("Peak Amplitude", f"{stats['peak_amplitude']:.6f}")


def _render_overview(audio: AudioData, raw: bytes) -> None:
    _render_metadata(audio)
    st.markdown('<div class="section-label">Audio Playback</div>', unsafe_allow_html=True)
    st.caption("Original signal — unmodified local preview.")
    st.audio(raw, format="audio/wav")
    _render_statistics(audio)


def _render_waveform_tab(audio: AudioData) -> None:
    audio = _analysis_source(audio, "wave")
    st.markdown('<div class="section-label">Waveform Visualization</div>', unsafe_allow_html=True)
    channel = _channel_selector(audio, "waveform")
    st.caption(
        "Interactive Plotly waveform with zoom/pan. Large files are "
        "downsampled for display only; analysis uses the original samples."
    )
    st.plotly_chart(
        _build_waveform_figure(audio, channel=channel),
        use_container_width=True,
    )


def _render_fft_tab(audio: AudioData) -> None:
    audio = _analysis_source(audio, "fft")
    st.markdown('<div class="section-label">FFT Frequency Analysis</div>', unsafe_allow_html=True)
    st.caption(
        "One-sided Hann-windowed FFT. Magnitude dB uses reference 1.0 full-scale "
        "(20·log₁₀(|X|/1.0)). Display downsampling never changes the sample rate."
    )

    duration = float(audio.duration_seconds)
    nyquist = audio.sample_rate / 2.0

    c1, c2, c3 = st.columns(3)
    with c1:
        channel = _channel_selector(audio, "fft")
    with c2:
        scale_label = st.selectbox(
            "Magnitude Scale",
            options=["dB", "Linear"],
            index=0,
            key="fft_scale",
        )
        scale = "db" if scale_label == "dB" else "linear"
    with c3:
        st.metric("Nyquist", f"{nyquist:,.1f} Hz")

    seg_cols = st.columns(2)
    with seg_cols[0]:
        start_s = st.number_input(
            "Segment Start (s)",
            min_value=0.0,
            max_value=max(duration, 0.0),
            value=0.0,
            step=0.01,
            key="fft_start",
        )
    with seg_cols[1]:
        default_end = duration if duration > 0 else 0.01
        end_s = st.number_input(
            "Segment End (s)",
            min_value=0.0,
            max_value=max(duration, 0.01),
            value=float(default_end),
            step=0.01,
            key="fft_end",
        )

    f_cols = st.columns(2)
    with f_cols[0]:
        f_min = st.number_input(
            "Display Freq Min (Hz)",
            min_value=0.0,
            max_value=float(nyquist),
            value=0.0,
            step=10.0,
            key="fft_fmin",
        )
    with f_cols[1]:
        f_max = st.number_input(
            "Display Freq Max (Hz)",
            min_value=0.0,
            max_value=float(nyquist),
            value=float(nyquist),
            step=10.0,
            key="fft_fmax",
        )

    try:
        fft = _cached_frequency_analysis(
            "fft", audio,
            channel=channel,
            start_s=float(start_s),
            end_s=float(end_s),
        )

        freqs, mags = slice_frequency_range(
            fft.frequencies_hz,
            fft.magnitudes(scale),  # type: ignore[arg-type]
            f_min=float(f_min),
            f_max=float(f_max),
        )
        freqs_d, mags_d = downsample_spectrum_for_display(freqs, mags)
    except (FrequencyAnalysisError, ValueError, AssertionError) as exc:
        st.error(f"FFT analysis failed: {exc}")
        return

    m1, m2, m3, m4 = st.columns(4)
    if fft.is_silent or fft.dominant_frequency_hz is None:
        m1.metric("Dominant Frequency", "Silent / N/A")
    else:
        m1.metric("Dominant Frequency", f"{fft.dominant_frequency_hz:.2f} Hz")
    m2.metric("Segment Length", f"{fft.segment_length_samples:,} samples")
    m3.metric("Segment Duration", f"{(fft.segment_end_s - fft.segment_start_s):.4f} s")
    m4.metric("Freq. Resolution ≈", f"{fft.frequency_resolution_hz:.3f} Hz")

    if fft.is_silent:
        st.warning("Selected segment appears silent. No dominant tone is reported.")

    st.plotly_chart(
        _build_fft_figure(
            freqs_d,
            mags_d,
            scale=scale,
            dominant_hz=fft.dominant_frequency_hz,
            title=f"FFT Spectrum — {CHANNEL_LABELS[channel]}",
        ),
        use_container_width=True,
    )


def _render_spectrogram_tab(audio: AudioData) -> None:
    audio = _analysis_source(audio, "spec")
    st.markdown('<div class="section-label">Spectrogram (STFT)</div>', unsafe_allow_html=True)
    st.caption(
        "Short-Time Fourier Transform with Hann window. Color scale is "
        "magnitude in dB re 1.0 full-scale. Useful for spotting CTF spectral "
        "drawings — automatic text recovery is not claimed in this phase."
    )

    nyquist = audio.sample_rate / 2.0
    max_nperseg = int(min(16384, max(16, audio.total_samples)))

    c1, c2, c3 = st.columns(3)
    with c1:
        channel = _channel_selector(audio, "spec")
    with c2:
        nperseg = st.select_slider(
            "Window Size (nperseg)",
            options=[256, 512, 1024, 2048, 4096, 8192],
            value=_spectrogram_window_default(audio.total_samples),
            key="spec_nperseg",
        )
        nperseg = int(min(int(nperseg), max_nperseg))
    with c3:
        overlap_pct = st.slider(
            "Overlap (%)",
            min_value=0,
            max_value=90,
            value=50,
            step=5,
            key="spec_overlap",
        )

    f_cols = st.columns(2)
    with f_cols[0]:
        f_min = st.number_input(
            "Display Freq Min (Hz)",
            min_value=0.0,
            max_value=float(nyquist),
            value=0.0,
            step=10.0,
            key="spec_fmin",
        )
    with f_cols[1]:
        f_max = st.number_input(
            "Display Freq Max (Hz)",
            min_value=0.0,
            max_value=float(nyquist),
            value=float(min(nyquist, 8000.0 if nyquist >= 8000 else nyquist)),
            step=10.0,
            key="spec_fmax",
        )

    try:
        spec = _cached_frequency_analysis(
            "spec", audio,
            channel=channel,
            nperseg=int(nperseg),
            overlap_ratio=float(overlap_pct) / 100.0,
        )
        if spec.information:
            st.info(spec.information)
            return

        freqs, z = slice_frequency_range(
            spec.frequencies_hz,
            spec.magnitude_db,
            f_min=float(f_min),
            f_max=float(f_max),
        )
    except (FrequencyAnalysisError, ValueError) as exc:
        st.error(f"Spectrogram analysis failed: {exc}")
        return

    info1, info2, info3, info4 = st.columns(4)
    info1.metric("Window", f"{spec.nperseg} samples")
    info2.metric("Overlap", f"{spec.noverlap} samples")
    info3.metric("Hop", f"{spec.hop_length} samples")
    info4.metric(
        "Grid",
        f"{z.shape[1]} × {z.shape[0]} (t×f)"
        + (" · decimated" if spec.display_decimated else ""),
    )

    if spec.is_silent:
        st.warning("Signal appears silent. Spectrogram may show only the noise floor.")

    if freqs.size == 0 or z.size == 0:
        st.warning("No spectrogram bins fall inside the selected frequency range.")
        return

    st.plotly_chart(
        _build_spectrogram_figure(
            spec.times_s,
            freqs,
            z,
            title=f"Spectrogram — {CHANNEL_LABELS[channel]}",
        ),
        use_container_width=True,
    )


def _build_comparison_waveform(
    original: np.ndarray,
    processed: np.ndarray,
    sample_rate: int,
    processed_sample_rate: int | None = None,
) -> go.Figure:
    t_o, d_o = downsample_for_display(original, sample_rate)
    t_p, d_p = downsample_for_display(processed, processed_sample_rate or sample_rate)

    fig = go.Figure()
    # Plot mono mix for multi-channel comparison clarity.
    y_o = d_o if d_o.ndim == 1 else np.mean(d_o, axis=1)
    y_p = d_p if d_p.ndim == 1 else np.mean(d_p, axis=1)

    fig.add_trace(
        go.Scattergl(
            x=t_o,
            y=y_o,
            mode="lines",
            name="Original",
            line={"color": "#5b8cff", "width": 1.15},
            opacity=0.9,
        )
    )
    fig.add_trace(
        go.Scattergl(
            x=t_p,
            y=y_p,
            mode="lines",
            name="Processed",
            line={"color": "#3dd6c6", "width": 1.15},
            opacity=0.9,
        )
    )
    fig.update_layout(
        title={
            "text": "Waveform Comparison",
            "x": 0.01,
            "xanchor": "left",
            "font": {"size": 16, "color": "#e6edf7"},
        },
        xaxis_title="Time (seconds)",
        yaxis_title="Amplitude",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(11,18,32,0.55)",
        font={"color": "#c9d4e5", "family": "IBM Plex Sans"},
        margin={"l": 55, "r": 20, "t": 55, "b": 50},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 1, "xanchor": "right"},
        hovermode="x unified",
        height=400,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#243049")
    fig.update_yaxes(showgrid=True, gridcolor="#243049", zeroline=True, zerolinecolor="#31506f")
    return fig


def _build_comparison_fft(
    original: np.ndarray,
    processed: np.ndarray,
    sample_rate: int,
    processed_sample_rate: int | None = None,
    *, channel: ChannelMode | None = None,
) -> go.Figure:
    channel = channel or (ChannelMode.MONO if original.ndim == 1 else ChannelMode.MIX)
    fft_o = compute_fft_spectrum(original, sample_rate, channel=channel)
    fft_p = compute_fft_spectrum(processed, processed_sample_rate or sample_rate, channel=channel)

    nyquist = min(sample_rate, processed_sample_rate or sample_rate) / 2.0
    f_max = min(nyquist, 8000.0 if nyquist >= 8000 else nyquist)
    fo, mo = slice_frequency_range(fft_o.frequencies_hz, fft_o.magnitude_db, 0.0, f_max)
    fp, mp = slice_frequency_range(fft_p.frequencies_hz, fft_p.magnitude_db, 0.0, f_max)
    fo, mo = downsample_spectrum_for_display(fo, mo)
    fp, mp = downsample_spectrum_for_display(fp, mp)

    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=fo,
            y=mo,
            mode="lines",
            name="Original",
            line={"color": "#5b8cff", "width": 1.2},
        )
    )
    fig.add_trace(
        go.Scattergl(
            x=fp,
            y=mp,
            mode="lines",
            name="Processed",
            line={"color": "#3dd6c6", "width": 1.2},
        )
    )
    fig.update_layout(
        title={
            "text": "FFT Comparison (dB re 1.0 FS)",
            "x": 0.01,
            "xanchor": "left",
            "font": {"size": 16, "color": "#e6edf7"},
        },
        xaxis_title="Frequency (Hz)",
        yaxis_title="Magnitude (dB)",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(11,18,32,0.55)",
        font={"color": "#c9d4e5", "family": "IBM Plex Sans"},
        margin={"l": 60, "r": 20, "t": 55, "b": 50},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 1, "xanchor": "right"},
        hovermode="x unified",
        height=400,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#243049")
    fig.update_yaxes(showgrid=True, gridcolor="#243049")
    return fig


def _processing_parameters(op, sample_rate, *, prefix="proc", defaults=None, duration=None):
    defaults = defaults or {}
    nyquist = sample_rate / 2.0
    cutoff_hz = low_hz = high_hz = center_hz = q = speed_factor = gain = None
    order = defaults.get("order", 4)

    if op == ProcessingOperation.SPECTRAL_REDUCTION:
        duration = float(duration) if duration is not None else float(defaults.get("noise_end_s", 1.0))
        start = st.number_input("Noise-only interval start (s)", min_value=0.0,
            value=float(defaults.get("noise_start_s", 0.0)), step=.01, key=f"{prefix}_noise_start")
        end = st.number_input("Noise-only interval end (s)", min_value=0.0,
            value=float(defaults.get("noise_end_s", min(.25, duration))), step=.01,
            key=f"{prefix}_noise_end")
        strength = st.slider("Noise estimate multiplier", 0.0, 4.0,
            value=float(defaults.get("strength", 1.5)), step=.1, key=f"{prefix}_noise_strength")
        attenuation = st.slider("Maximum spectral attenuation (dB)", 0.0, 60.0,
            value=float(defaults.get("attenuation_db", 18.0)), step=1.0, key=f"{prefix}_noise_attenuation")
        window = st.selectbox("Restoration STFT window (samples)", [256, 512, 1024, 2048, 4096],
            index=[256, 512, 1024, 2048, 4096].index(defaults.get("nperseg", 1024)),
            key=f"{prefix}_noise_window")
        frequency_smoothing = st.select_slider("Frequency smoothing (bins)", options=list(range(1, 32, 2)),
            value=int(defaults.get("smooth_frequency_bins", 3)), key=f"{prefix}_noise_smooth_f")
        time_smoothing = st.select_slider("Time smoothing (frames)", options=list(range(1, 102, 2)),
            value=int(defaults.get("smooth_time_frames", 5)), key=f"{prefix}_noise_smooth_t")
        st.warning("Select a noise-only interval in the signal entering this step. Speech or encoded "
                   "tones in the profile may be removed. Noise sharing 300-3400 Hz can overlap speech; "
                   "this method cannot separate overlapping sources. Review the interval after earlier edits.")
        st.checkbox("I designated this interval as noise-only", key=f"{prefix}_profile_confirm")
        return {"noise_start_s": start, "noise_end_s": end, "strength": strength,
                "attenuation_db": attenuation, "nperseg": int(window),
                "smooth_frequency_bins": frequency_smoothing, "smooth_time_frames": time_smoothing}
    if op in (
        ProcessingOperation.LOWPASS,
        ProcessingOperation.HIGHPASS,
    ):
        c1, c2 = st.columns(2)
        default_cut = min(2000.0, nyquist * 0.4)
        with c1:
            cutoff_hz = st.number_input(
                "Cutoff Frequency (Hz)",
                min_value=1.0,
                max_value=float(max(nyquist - 1.0, 1.0)),
                value=float(defaults.get("cutoff_hz", default_cut)),
                step=10.0,
                key=f"{prefix}_cutoff",
            )
        with c2:
            order = int(
                st.slider("Filter Order", min_value=1, max_value=10, value=int(defaults.get("order", 4)), key=f"{prefix}_order")
            )
    elif op == ProcessingOperation.BANDPASS:
        c1, c2, c3 = st.columns(3)
        with c1:
            low_hz = st.number_input(
                "Lower Cutoff (Hz)",
                min_value=1.0,
                max_value=float(max(nyquist - 2.0, 1.0)),
                value=float(defaults.get("low_hz", min(300.0, nyquist * 0.1))),
                step=10.0,
                key=f"{prefix}_low",
            )
        with c2:
            high_hz = st.number_input(
                "Upper Cutoff (Hz)",
                min_value=1.0,
                max_value=float(max(nyquist - 1.0, 1.0)),
                value=float(defaults.get("high_hz", min(3000.0, nyquist * 0.45))),
                step=10.0,
                key=f"{prefix}_high",
            )
        with c3:
            order = int(
                st.slider("Filter Order", min_value=1, max_value=10, value=int(defaults.get("order", 4)), key=f"{prefix}_bp_order")
            )
    elif op == ProcessingOperation.NOTCH:
        c1, c2 = st.columns(2)
        with c1:
            center_hz = st.number_input(
                "Center Frequency (Hz)",
                min_value=1.0,
                max_value=float(max(nyquist - 1.0, 1.0)),
                value=float(defaults.get("center_hz", min(50.0, nyquist * 0.1))),
                step=1.0,
                key=f"{prefix}_notch_f",
            )
        with c2:
            q = st.number_input(
                "Quality Factor (Q)",
                min_value=1.0,
                max_value=100.0,
                value=float(defaults.get("q", 30.0)),
                step=1.0,
                key=f"{prefix}_notch_q",
            )
    elif op == ProcessingOperation.SPEED:
        speed_factor = st.select_slider(
            "Speed Factor (varispeed — pitch changes with speed)",
            options=sorted(set(SPEED_FACTORS) | {float(defaults.get("speed_factor", 1.0))}),
            value=float(defaults.get("speed_factor", 1.0)),
            key=f"{prefix}_speed",
        )
    elif op == ProcessingOperation.REVERSE:
        st.info("Reverses sample order in time. Useful for CTF challenges with backward speech.")
    elif op == ProcessingOperation.GAIN:
        st.caption(
            "Amplitude scaling uses y[n] = G × x[n]. This is **not** noise reduction. "
            "Samples are never clipped or auto-normalized after gain."
        )
        gain = st.slider(
            "Gain Factor (G)",
            min_value=0.0,
            max_value=8.0,
            value=float(defaults.get("gain", 1.0)),
            step=0.05,
            key=f"{prefix}_gain",
            help="0.0 = mute, 1.0 = original, 2.0 = double amplitude.",
        )
        st.write(
            {
                "0.0x": "Mute",
                "0.5x": "Half amplitude",
                "1.0x": "Original amplitude",
                "2.0x": "Double amplitude",
                "4.0x": "Quadruple amplitude",
            }
        )
    values = {"cutoff_hz": cutoff_hz, "low_hz": low_hz, "high_hz": high_hz,
              "order": order, "center_hz": center_hz, "q": q,
              "speed_factor": speed_factor, "gain": gain}
    keys = {
        ProcessingOperation.REVERSE: (), ProcessingOperation.LOWPASS: ("cutoff_hz", "order"),
        ProcessingOperation.HIGHPASS: ("cutoff_hz", "order"),
        ProcessingOperation.BANDPASS: ("low_hz", "high_hz", "order"),
        ProcessingOperation.NOTCH: ("center_hz", "q"),
        ProcessingOperation.SPEED: ("speed_factor",), ProcessingOperation.GAIN: ("gain",),
    }[op]
    return {key: values[key] for key in keys}


def _render_processing_tab(audio: AudioData, raw: bytes) -> None:
    st.markdown('<div class="section-label">Audio Processing Workspace</div>', unsafe_allow_html=True)
    try:
        workspace = _ensure_workspace(audio)
    except (ProcessingError, MemoryError) as exc:
        st.error(f"Unable to initialize processing workspace: {exc}")
        return
    st.caption("Choose Operation > Configure > Add Step > Review Result. Each new step uses "
               "the latest committed output. Original evidence is preserved. Varispeed changes pitch.")
    selected = st.selectbox("Processing Method", list(PROCESS_LABELS.values()), key="proc_method")
    operation = list(PROCESS_LABELS)[list(PROCESS_LABELS.values()).index(selected)]
    parameters = _processing_parameters(operation, workspace.pipeline.final.sample_rate,
                                         duration=workspace.pipeline.final.duration_seconds)
    if st.button("Add Processing Step", type="primary", key="proc_apply",
        disabled=operation == ProcessingOperation.SPECTRAL_REDUCTION
                 and not st.session_state.get("proc_profile_confirm", False)):
        _workspace_action("append", operation, **parameters)
        st.rerun()
    columns = st.columns(3)
    for column, label, action, disabled in (
        (columns[0], "Undo", "undo", not workspace.undo_recipes),
        (columns[1], "Redo", "redo", not workspace.redo_recipes),
        (columns[2], "Reset to Original", "reset", not workspace.pipeline.steps),
    ):
        if column.button(label, key=f"proc_{action}", disabled=disabled):
            _workspace_action(action)
            st.rerun()
    if st.session_state.get("processed_error"):
        st.error(f"Processing failed: {st.session_state.processed_error}")
        st.info("The last successful revision remains active. Correct the settings and try again.")

    pipeline = workspace.pipeline
    final = pipeline.final
    st.markdown('<div class="section-label">Processing History</div>', unsafe_allow_html=True)
    st.caption("Original recording followed by committed steps below. Every listed step completed successfully.")
    for index, execution in enumerate(pipeline.result.executions, 1):
        step = execution.step
        parameters_text = ", ".join(f"{key}={value:g}" for key, value in step.parameters.items())
        output = execution.output_metadata
        measured = execution.measured_parameters
        detail = (f"peak={measured['processed_peak']:.6f}" if "processed_peak" in measured
                  else f"{output.total_samples:,} frames")
        st.write(f"{index}. **{PROCESS_LABELS[step.operation]}** {parameters_text} | Success | "
                 f"{output.duration_seconds:.4f} s | {output.sample_rate:,} Hz | "
                 f"{output.num_channels} channel(s) | {detail}")
    if pipeline.steps:
        step_ids = [step.step_id for step in pipeline.steps]
        edit_id = st.selectbox("Step to edit or remove", step_ids, key="proc_edit_step",
            format_func=lambda value: f"{step_ids.index(value) + 1}. "
                f"{PROCESS_LABELS[pipeline.steps[step_ids.index(value)].operation]}")
        step = pipeline.steps[step_ids.index(edit_id)]
        with st.expander("Edit selected step"):
            revised = _processing_parameters(step.operation, final.sample_rate,
                prefix=f"edit_{pipeline.revision_id[:16]}_{step.step_id}", defaults=step.parameters,
                duration=pipeline.result.executions[step_ids.index(edit_id)].input_metadata.duration_seconds)
            if st.button("Save Step Changes", key="proc_save_edit",
                disabled=step.operation == ProcessingOperation.SPECTRAL_REDUCTION and not st.session_state.get(
                    f"edit_{pipeline.revision_id[:16]}_{step.step_id}_profile_confirm", False)):
                _workspace_action("edit", step.step_id, **revised)
                st.rerun()
        if st.button("Remove Selected Step", key="proc_remove"):
            _workspace_action("remove", step.step_id)
            st.rerun()

    if pipeline.result.executions:
        last_execution = pipeline.result.executions[-1]
        if last_execution.step.operation == ProcessingOperation.SPECTRAL_REDUCTION:
            measured = last_execution.measured_parameters
            st.write({"Effective restoration window": measured["effective_nperseg"],
                      "Profile windows": measured["profile_segment_count"],
                      "Profile sample bounds": [measured["profile_start_index"], measured["profile_end_index"]],
                      "Profile power fraction in 300-3400 Hz, per channel":
                          list(measured["profile_speech_band_power_fraction"])})
            for note in last_execution.notes:
                st.caption(note)

    stats_o = compute_signal_statistics(pipeline.original.samples)
    stats_p = compute_signal_statistics(final.samples)
    st.markdown('<div class="section-label">Current Result</div>', unsafe_allow_html=True)
    st.write({"Active steps": len(pipeline.steps), "Duration (s)": final.duration_seconds,
              "Sample rate (Hz)": final.sample_rate, "Channels": final.num_channels,
              "Peak": stats_p["peak_amplitude"], "Revision": pipeline.revision_id[:16]})
    original_col, final_col = st.columns(2)
    with original_col:
        st.caption("Original Audio")
        st.audio(raw or prepare_audio_export(pipeline.original.samples,
                 pipeline.original.sample_rate).preview_wav, format="audio/wav")
        st.write({"RMS": stats_o["rms_amplitude"], "Peak": stats_o["peak_amplitude"]})
    with final_col:
        st.caption("Final Processed Audio" if pipeline.steps else "Current Signal - Original")
        if workspace.export.preview_normalized:
            st.caption("Listening preview is peak-normalized; analytical samples remain unchanged.")
        st.audio(workspace.export.preview_wav, format="audio/wav")
        st.write({"RMS": stats_p["rms_amplitude"], "Peak": stats_p["peak_amplitude"]})
    st.caption("Each waveform uses its real time axis. Reversal and varispeed change temporal "
               "correspondence; lower RMS does not establish improved audio quality.")
    normalize = st.checkbox("Peak-normalize over-range audio before PCM_16 export (explicit, optional)",
                            value=workspace.normalize_export, key="proc_export_norm")
    if normalize != workspace.normalize_export:
        if _workspace_action("set_export_normalization", normalize):
            st.rerun()
        else:
            st.error("Export settings were not changed. The previous download remains valid; "
                     "uncheck normalization to keep its settings.")
    st.download_button("Download Final Audio", data=workspace.export.wav_bytes,
        file_name=f"final_{pipeline.revision_id[:12]}_{audio.file_name}",
        mime="audio/wav", key="proc_download")
    st.caption(f"Export encoding: {workspace.export.subtype}. "
               "Analytical samples are never clipped or normalized.")
    st.caption(f"Undo/redo retains up to {workspace.max_history} recipe revisions; "
               f"{workspace.max_steps} active steps maximum. DSP budget: "
               f"{pipeline.limits.max_buffer_bytes // (1024**2)} MiB per buffer, "
               f"{pipeline.limits.max_working_bytes // (1024**2)} MiB estimated working set.")

    # Session-local, bounded plot cache. No cross-user audio/plot cache.
    include_spectrogram = st.checkbox("Include Spectrogram Comparison", key="proc_compare_spec")
    if st.button("Refresh Waveform / FFT Comparison", key="proc_compare"):
        try:
            figures = (
                _build_comparison_waveform(pipeline.original.samples, final.samples,
                    pipeline.original.sample_rate, final.sample_rate),
                _build_comparison_fft(pipeline.original.samples, final.samples,
                    pipeline.original.sample_rate, final.sample_rate),
            )
            if include_spectrogram:
                specs = [compute_spectrogram(signal.samples, signal.sample_rate,
                         channel=ChannelMode.MONO if signal.num_channels == 1 else ChannelMode.MIX,
                         nperseg=2048, overlap_ratio=.5) for signal in (pipeline.original, final)]
                usable = [spec for spec in specs if not spec.information]
                if len(usable) == 2:
                    low = min(float(np.min(spec.magnitude_db)) for spec in specs)
                    high = max(low + 1.0, max(float(np.max(spec.magnitude_db)) for spec in specs))
                    for label, spec in zip(("Original", "Final Processed"), specs):
                        figure = _build_spectrogram_figure(spec.times_s, spec.frequencies_hz,
                                 spec.magnitude_db, title=f"{label} Spectrogram")
                        figure.update_traces(zmin=low, zmax=high)
                        figure.update_yaxes(range=[0, min(pipeline.original.sample_rate,
                                                         final.sample_rate) / 2])
                        figures += (figure,)
                else:
                    st.info("At least two samples are needed for a spectrogram comparison.")
            st.session_state.workspace_comparisons = (pipeline.revision_id, figures)
        except (ProcessingError, FrequencyAnalysisError, ValueError, MemoryError) as exc:
            st.error(f"Comparison unavailable: {exc}")
    comparison = st.session_state.get("workspace_comparisons")
    if comparison and comparison[0] == pipeline.revision_id:
        for figure in comparison[1]:
            st.plotly_chart(figure, use_container_width=True)
    else:
        st.info("Refresh comparisons to view the original and final waveform and FFT. "
                "FFT uses the same Hann window and 1.0 amplitude reference; bin spacing "
                "can differ when duration changes.")

    _render_noise_investigation(workspace)


def _apply_noise_step(operation, parameters, channel):
    before_recipe = st.session_state.workspace.pipeline.steps
    if _workspace_action("append", operation, **parameters):
        st.session_state.noise_review = (
            st.session_state.workspace.pipeline.revision_id, before_recipe, operation,
            dict(parameters), channel,
        )
    st.rerun()


def _render_noise_investigation(workspace: ProcessingWorkspace) -> None:
    pipeline = workspace.pipeline
    final = pipeline.final
    revision = pipeline.revision_id
    with st.expander("Noise Investigation", expanded=True):
        st.warning("Potential interference is not confirmed noise. Morse, DTMF, FSK and MFSK "
                   "tones may encode evidence. Detection never removes tones automatically.")
        modes = available_channel_modes(final.num_channels)
        mode = st.selectbox("Noise analysis channel", modes, format_func=lambda item: CHANNEL_LABELS[item],
                            key="noise_channel")
        st.caption("Read-only diagnostics analyze the current committed signal. PSD units are "
                   "amplitude squared/Hz; FFT amplitude uses a separate scale.")
        if st.button("Analyze Noise", key="noise_analyze"):
            try:
                result = analyze_noise(final.samples, final.sample_rate, channel=mode,
                    max_buffer_bytes=pipeline.limits.max_buffer_bytes,
                    max_working_bytes=pipeline.limits.max_working_bytes)
                st.session_state.noise_diagnostics = (revision, mode, result)
            except (ProcessingError, FrequencyAnalysisError, ValueError, MemoryError) as exc:
                st.session_state.noise_diagnostics = None
                st.error(f"Noise diagnostics failed: {exc}")
        saved = st.session_state.get("noise_diagnostics")
        result = saved[2] if saved and saved[:2] == (revision, mode) else None
        target = min(50.0, final.sample_rate / 4)
        if result is not None:
            st.info(result.information)
            st.write({"Frequency bin spacing (Hz)": result.resolution_hz,
                      "Welch segments": result.segment_count,
                      "Median spectral background (dB re 1 amplitude squared/Hz)": result.median_background_psd_db})
            if result.candidates:
                st.dataframe([{"Candidate (Hz)": c.frequency_hz, "Peak PSD (dB/Hz)": c.peak_psd_db,
                    "Prominence (dB)": c.prominence_db,
                    "Half-prominence width (Hz)": c.half_prominence_bandwidth_hz,
                    "Persistence fraction": c.persistence, "Persistent": c.persistent}
                    for c in result.candidates], hide_index=True)
                candidate = st.selectbox("Candidate to investigate", list(range(len(result.candidates))),
                    format_func=lambda i: f"{result.candidates[i].frequency_hz:.2f} Hz (potential interference)",
                    key=f"noise_candidate_{revision[:16]}")
                target = result.candidates[candidate].frequency_hz
            if result.frequencies_hz.size:
                figure = go.Figure(go.Scatter(x=result.frequencies_hz,
                    y=10 * np.log10(np.maximum(result.psd, np.finfo(float).tiny)), name="Welch PSD"))
                figure.update_layout(template="plotly_dark", title="Measured Power Spectral Density",
                                     xaxis_title="Frequency (Hz)", yaxis_title="dB re 1 amplitude squared/Hz")
                for candidate in result.candidates[:5]:
                    figure.add_vline(x=candidate.frequency_hz, line_dash="dot")
                st.plotly_chart(figure, use_container_width=True)
                fft = _build_fft_figure(result.fft_frequencies_hz, result.fft_magnitude_db,
                    scale="db", dominant_hz=None, title="Current Signal FFT - Tone Candidates")
                spec = _build_spectrogram_figure(result.times_s, result.spectrogram_frequencies_hz,
                    result.spectrogram_db, title="Candidate Persistence - Segment PSD (dB/Hz)")
                for candidate in result.candidates[:5]:
                    fft.add_vline(x=candidate.frequency_hz, line_dash="dot")
                    spec.add_hline(y=candidate.frequency_hz, line_dash="dot")
                spec.update_traces(colorbar_title="PSD dB/Hz")
                st.plotly_chart(fft, use_container_width=True)
                st.plotly_chart(spec, use_container_width=True)
        st.markdown("**Targeted tonal reduction - existing zero-phase notch**")
        target = st.number_input("Notch target frequency (Hz)", min_value=.01,
            max_value=max(.01, final.sample_rate / 2 - .01), value=float(target),
            key=f"noise_target_{revision[:16]}_{target:.3f}")
        q = st.number_input("Notch Q (center frequency / single-pass bandwidth)",
                            min_value=1.0, max_value=100.0, value=30.0, key="noise_notch_q")
        st.caption(f"Configured single-pass bandwidth: {target / q:.3f} Hz. Forward/backward "
                   "filtering squares the magnitude response; measured attenuation is reported separately.")
        configuration = (revision, target, q)
        if st.session_state.get("noise_notch_configuration") != configuration:
            st.session_state.noise_notch_approve = False
            st.session_state.noise_notch_configuration = configuration
        approved = st.checkbox("I reviewed this tone and approve the configured notch", key="noise_notch_approve")
        if st.button("Add Approved Notch Step", key="noise_apply_notch", disabled=not approved):
            _apply_noise_step(ProcessingOperation.NOTCH, {"center_hz": target, "q": q}, mode)
        st.markdown("**Stationary spectral noise reduction - user-designated profile**")
        prefix = f"noise_profile_{revision[:16]}"
        parameters = _processing_parameters(ProcessingOperation.SPECTRAL_REDUCTION,
            final.sample_rate, prefix=prefix, duration=final.duration_seconds)
        if st.button("Add Spectral Reduction Step", key="noise_apply_spectral",
                     disabled=not st.session_state.get(f"{prefix}_profile_confirm", False)):
            _apply_noise_step(ProcessingOperation.SPECTRAL_REDUCTION, parameters, mode)

        review = st.session_state.get("noise_review")
        if review and review[0] == revision:
            st.caption("Review compares the input and output of the most recent noise step. "
                       "The removed signal is a difference, not verified isolated noise.")
            if st.button("Review Last Noise Step", key="noise_review_step"):
                try:
                    # Estimate additional comparison/residual buffers before replay or STFT.
                    review_estimate = (pipeline.original.metadata.nbytes + 4 * final.metadata.nbytes
                        + estimate_spectral_working_bytes(final.total_samples, final.num_channels,
                                                         min(1024, final.total_samples)))
                    pipeline.limits.check(final.metadata.nbytes, review_estimate)
                    before = pipeline.recompute(review[1]).final
                    after = final
                    if before.samples.shape != after.samples.shape or before.sample_rate != after.sample_rate:
                        raise ProcessingError("Difference preview requires aligned, equal-length signals.")
                    measurement = None
                    if review[2] == ProcessingOperation.NOTCH:
                        measurement = measure_band_attenuation(before.samples, after.samples,
                            after.sample_rate, review[3]["center_hz"],
                            bandwidth_hz=review[3]["center_hz"] / review[3]["q"], channel=review[4])
                    figures = [_build_comparison_fft(before.samples, after.samples, before.sample_rate, channel=review[4])]
                    figures[0].update_layout(title="Before / After Selected Noise Step - FFT")
                    figures[0].data[0].name = "Before Noise Step"
                    figures[0].data[1].name = "After Noise Step"
                    specs = [compute_spectrogram(item.samples, item.sample_rate, channel=review[4],
                             nperseg=1024, overlap_ratio=.75) for item in (before, after)]
                    if all(spec.magnitude_db.size for spec in specs):
                        low = min(float(np.min(spec.magnitude_db)) for spec in specs)
                        high = max(low + 1, max(float(np.max(spec.magnitude_db)) for spec in specs))
                        for label, spec in zip(("Before Noise Step", "After Noise Step"), specs):
                            fig = _build_spectrogram_figure(spec.times_s, spec.frequencies_hz,
                                spec.magnitude_db, title=label)
                            fig.update_traces(zmin=low, zmax=high)
                            figures.append(fig)
                    removed = before.samples - after.samples
                    preview = prepare_audio_export(removed, after.sample_rate)
                    st.session_state.noise_comparison = (revision, figures, preview.preview_wav,
                                                        preview.preview_normalized, measurement)
                except (ProcessingError, FrequencyAnalysisError, ValueError, MemoryError) as exc:
                    st.error(f"Noise-step review failed: {exc}")
        comparison = st.session_state.get("noise_comparison")
        if comparison and comparison[0] == revision:
            for figure in comparison[1]:
                st.plotly_chart(figure, use_container_width=True)
            st.caption("Removed-signal listening preview (input minus output). "
                       + ("Peak-normalized preview only." if comparison[3] else "No normalization applied."))
            st.audio(comparison[2], format="audio/wav")
            measured = comparison[4]
            if measured is not None:
                st.write({"Before band power": measured.before_power, "After band power": measured.after_power,
                          "Measured band attenuation (dB)": measured.attenuation_db,
                          "Measurement band (Hz)": [measured.lower_hz, measured.upper_hz],
                          "Welch bin spacing (Hz)": measured.resolution_hz})
            st.caption("No clean reference is available: these are spectral changes, not an SNR or quality improvement.")


def _render_stereo_tab(audio: AudioData) -> None:
    audio = _analysis_source(audio, "stereo")
    st.markdown('<div class="section-label">Stereo Forensics</div>', unsafe_allow_html=True)
    st.caption(
        "Sample-aligned Mid/Side analysis for recovering content mixed across "
        "the left and right channels. The uploaded samples are never modified."
    )

    if audio.num_channels != 2:
        st.warning(
            "Stereo Forensics requires exactly two channels. "
            f"The current recording is {audio.channels_label}."
        )
        return

    try:
        separation = separate_stereo(audio.samples, audio.sample_rate)
    except StereoAnalysisError as exc:
        st.error(f"Stereo separation failed: {exc}")
        return

    st.markdown(
        '<div class="section-label">Selected Stereo Information</div>',
        unsafe_allow_html=True,
    )
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Sample Rate", f"{audio.sample_rate:,} Hz")
    m2.metric("Duration", f"{audio.duration_seconds:.3f} s")
    m3.metric("Channels", str(audio.num_channels))
    m4.metric("Left RMS", f"{separation.left_rms:.6f}")
    m5.metric("Right RMS", f"{separation.right_rms:.6f}")

    if separation.correlation is None:
        st.info(
            "Left/right correlation is undefined because at least one channel "
            "is silent or constant."
        )
    else:
        st.metric("Left / Right Correlation", f"{separation.correlation:.6f}")

    reconstructed_left, reconstructed_right = reconstruct_from_mid_side(
        separation.mid,
        separation.side,
    )
    max_error = max(
        float(np.max(np.abs(reconstructed_left - separation.left))),
        float(np.max(np.abs(reconstructed_right - separation.right))),
    )
    reconstruction_ok = np.allclose(reconstructed_left, separation.left) and np.allclose(
        reconstructed_right,
        separation.right,
    )
    if reconstruction_ok:
        st.caption(
            "Mid/Side reconstruction verified: L = Mid + Side and "
            f"R = Mid - Side (maximum absolute error {max_error:.3e})."
        )
    else:
        st.warning(f"Mid/Side reconstruction check failed (maximum error {max_error:.3e}).")

    st.markdown('<div class="section-label">Available Signals</div>', unsafe_allow_html=True)
    components = list(STEREO_SIGNAL_LABELS.keys())
    labels = list(STEREO_SIGNAL_LABELS.values())
    selected_label = st.selectbox(
        "Derived Signal",
        labels,
        key="stereo_component",
    )
    component = components[labels.index(selected_label)]
    derived = separation.component(component)
    derived_rms = float(np.sqrt(np.mean(np.square(derived, dtype=np.float64))))
    derived_peak = float(np.max(np.abs(derived)))

    try:
        exported = prepare_audio_export(derived, audio.sample_rate)
        wav_bytes = exported.wav_bytes
        export_subtype = exported.subtype
    except (ProcessingError, StereoAnalysisError) as exc:
        st.error(f"Unable to prepare separated WAV: {exc}")
        return

    s1, s2, s3 = st.columns(3)
    s1.metric("Selected Signal", selected_label)
    s2.metric("Peak Amplitude", f"{derived_peak:.6f}")
    s3.metric("RMS", f"{derived_rms:.6f}")
    if export_subtype == "FLOAT":
        st.warning(
            "This signal exceeds normalized full scale. Download uses FLOAT32 WAV; "
            "the listening preview is peak-normalized. Analytical samples are unchanged."
        )
    else:
        st.caption("Playback and download use PCM_16 WAV; no normalization is applied.")

    st.audio(exported.preview_wav, format="audio/wav")

    derived_audio = AudioData(
        file_name=f"{component.value}_{audio.file_name}",
        file_format="WAV",
        sample_rate=audio.sample_rate,
        duration_seconds=separation.duration_seconds,
        num_channels=1,
        total_samples=separation.total_samples,
        file_size_bytes=len(wav_bytes),
        samples=derived,
        subtype=export_subtype,
    )
    st.plotly_chart(
        _build_waveform_figure(derived_audio),
        use_container_width=True,
    )

    fft = compute_fft_spectrum(
        derived,
        audio.sample_rate,
        channel=ChannelMode.MONO,
    )
    fft_f, fft_m = downsample_spectrum_for_display(
        fft.frequencies_hz,
        fft.magnitude_db,
    )
    st.plotly_chart(
        _build_fft_figure(
            fft_f,
            fft_m,
            scale="db",
            dominant_hz=fft.dominant_frequency_hz,
            title=f"{selected_label} - FFT Spectrum",
        ),
        use_container_width=True,
    )

    spectrogram = compute_spectrogram(
        derived,
        audio.sample_rate,
        channel=ChannelMode.MONO,
    )
    if spectrogram.information:
        st.info(spectrogram.information)
    else:
        st.plotly_chart(
            _build_spectrogram_figure(
                spectrogram.times_s,
                spectrogram.frequencies_hz,
                spectrogram.magnitude_db,
                title=f"{selected_label} - Spectrogram",
            ),
            use_container_width=True,
        )

    source_stem = audio.file_name[:-4] if audio.file_name.lower().endswith(".wav") else audio.file_name
    st.download_button(
        "Download Separated Signal",
        data=wav_bytes,
        file_name=f"{source_stem}_{component.value}.wav",
        mime="audio/wav",
        key=f"stereo_download_{component.value}",
    )
    st.caption(f"Export encoding: {export_subtype}; sample rate: {audio.sample_rate:,} Hz.")


def _speech_source_options(audio: AudioData) -> list[str]:
    options = ["Original Audio"]
    if st.session_state.get("processed_audio") is not None:
        options.append("Processed Audio")
    if audio.num_channels == 2:
        options.extend(["Left Channel", "Right Channel", "Mid Signal", "Side Signal"])
    return options


def _resolve_speech_source(
    audio: AudioData,
    source_label: str,
) -> tuple[np.ndarray, int, str]:
    if source_label == "Original Audio":
        samples, sample_rate = audio.samples, audio.sample_rate
    elif source_label == "Processed Audio":
        processed: ProcessedAudio | None = st.session_state.get("processed_audio")
        if processed is None:
            raise SpeechRecognitionError(
                "Processed Audio is unavailable. Apply an operation in Audio Processing first."
            )
        samples, sample_rate = processed.samples, processed.sample_rate
    else:
        if audio.num_channels != 2:
            raise SpeechRecognitionError("Stereo-derived speech sources require stereo audio.")
        separation = separate_stereo(audio.samples, audio.sample_rate)
        component_by_label = {
            "Left Channel": StereoComponent.LEFT,
            "Right Channel": StereoComponent.RIGHT,
            "Mid Signal": StereoComponent.MID,
            "Side Signal": StereoComponent.SIDE,
        }
        try:
            component = component_by_label[source_label]
        except KeyError as exc:
            raise SpeechRecognitionError(f"Unsupported audio source: {source_label}.") from exc
        samples, sample_rate = separation.component(component), separation.sample_rate
    identity = audio_source_identity(source_label, samples, sample_rate)
    return samples, sample_rate, identity


def _render_transcript_result(result: TranscriptionResult, *, prefix: str) -> None:
    is_arabic = result.language == "ar" and not result.is_translation
    heading = "English Translation" if result.is_translation else "Original-Language Transcript"
    st.markdown(f'<div class="section-label">{heading}</div>', unsafe_allow_html=True)
    if result.is_translation:
        st.warning("This English translation is machine-generated and may be imperfect.")
    if is_arabic:
        safe_text = html.escape(result.text)
        st.markdown(
            f'<div dir="rtl" style="text-align:right;font-size:1.15rem;line-height:1.9;'
            f'padding:1rem;background:#111a2b;border:1px solid #243049;border-radius:8px">'
            f'{safe_text}</div>',
            unsafe_allow_html=True,
        )
    st.text_area(
        heading,
        value=result.text,
        height=140,
        key=f"{prefix}_copyable_text",
        help="Select and copy this text as needed.",
    )

    st.markdown('<div class="section-label">Timestamped Segments</div>', unsafe_allow_html=True)
    st.dataframe(
        [
            {"Start (s)": round(item.start, 3), "End (s)": round(item.end, 3), "Text": item.text}
            for item in result.segments
        ],
        use_container_width=True,
        hide_index=True,
    )
    d1, d2, d3 = st.columns(3)
    d1.download_button(
        "Download TXT",
        export_transcript_txt(result),
        file_name=f"{prefix}.txt",
        mime="text/plain; charset=utf-8",
        key=f"{prefix}_txt",
    )
    d2.download_button(
        "Download JSON",
        export_transcript_json(result),
        file_name=f"{prefix}.json",
        mime="application/json",
        key=f"{prefix}_json",
    )
    d3.download_button(
        "Download SRT",
        export_transcript_srt(result),
        file_name=f"{prefix}.srt",
        mime="application/x-subrip",
        key=f"{prefix}_srt",
    )


def _render_phonetic_analysis(text: str) -> None:
    interpretation = interpret_phonetic_transcript(text)
    st.markdown('<div class="section-label">Optional CTF Phonetic Analysis</div>', unsafe_allow_html=True)
    st.caption(
        "This is a candidate interpretation only. It recognizes explicit NATO words and "
        "spoken digits, preserves unknown tokens as [?word?], and does not confirm a flag."
    )
    if not interpretation.tokens:
        st.info("No alphabetic words or digits were available for phonetic interpretation.")
        return
    st.write(
        [
            {
                "Recognized word": item.spoken,
                "Interpretation": item.interpreted or f"[?{item.spoken}?]",
            }
            for item in interpretation.tokens
        ]
    )
    st.text_input(
        "Candidate Extracted Sequence",
        value=interpretation.candidate_sequence,
        key="speech_phonetic_candidate",
    )
    if interpretation.unknown_count:
        st.warning(
            f"{interpretation.unknown_count} token(s) were not recognized and remain explicit."
        )


def _render_speech_tab(audio: AudioData) -> None:
    st.markdown('<div class="section-label">Speech-to-Text</div>', unsafe_allow_html=True)
    st.caption(
        "Fully local faster-whisper inference on CPU using INT8. Audio is never sent to a "
        "cloud transcription service. Accuracy depends on language, accent, model size, "
        "speech quality, background noise, and prior DSP processing."
    )

    source_label = st.selectbox(
        "Audio Source",
        _speech_source_options(audio),
        key="speech_source",
        help="Processed filtering can help or harm recognition; compare results rather than assuming improvement.",
    )
    c1, c2 = st.columns(2)
    language_label = c1.selectbox(
        "Language",
        ["Auto", "Arabic", "English"],
        key="speech_language",
    )
    model_label = c2.selectbox(
        "Multilingual Model",
        ["Tiny", "Base"],
        key="speech_model",
    )
    language_code = {"Auto": None, "Arabic": "ar", "English": "en"}[language_label]

    available = model_is_available(MODEL_CACHE_ROOT, model_label)
    model_path = model_directory(MODEL_CACHE_ROOT, model_label)
    if available:
        size_mib = model_size_bytes(MODEL_CACHE_ROOT, model_label) / (1024.0 * 1024.0)
        st.success(
            f"{model_label} multilingual model is cached locally ({size_mib:.1f} MiB). "
            "CPU INT8 inference is ready."
        )
    else:
        st.info(
            f"{model_label} is not cached at `{model_path}`. No model download occurs "
            "until you press the button below."
        )
        if st.button(f"Download {model_label} Model", key="speech_download_model"):
            try:
                with st.spinner(f"Downloading {model_label} multilingual model..."):
                    download_model_files(MODEL_CACHE_ROOT, model_label)
                _cached_speech_model.clear()
                st.success("Model download completed and was cached for offline reuse.")
                st.rerun()
            except SpeechRecognitionError as exc:
                st.error(str(exc))

    try:
        source_samples, source_rate, source_id = _resolve_speech_source(audio, source_label)
        request_id = f"{source_id}:{model_label}:{language_label}"
    except SpeechRecognitionError as exc:
        st.error(str(exc))
        return

    if st.session_state.get("speech_request_id") not in (None, request_id):
        _clear_transcription_state()

    if source_samples.shape[0] / float(source_rate) > 30.0 * 60.0:
        st.warning("This recording exceeds 30 minutes; CPU transcription may take substantial time and memory.")
    st.caption(
        f"Selected source: **{source_label}** · input sample rate: {source_rate:,} Hz · "
        "recognition input: mono 16,000 Hz via polyphase resampling."
    )

    previous: TranscriptionResult | None = st.session_state.get("speech_result")
    translate_disabled = (
        previous is None
        or language_code == "en"
        or previous.language == "en"
    )
    b1, b2 = st.columns(2)
    transcribe_clicked = b1.button(
        "Transcribe",
        type="primary",
        disabled=not available,
        key="speech_transcribe",
    )
    translate_clicked = b2.button(
        "Translate to English",
        disabled=not available or translate_disabled,
        key="speech_translate",
        help="First transcribe the source. Whisper translation then supports non-English speech to English only.",
    )

    if transcribe_clicked or translate_clicked:
        st.session_state.speech_error = None
        if translate_clicked:
            st.session_state.speech_translation = None
        else:
            st.session_state.speech_result = None
            st.session_state.speech_translation = None
        try:
            prepared = prepare_audio_source(
                source_samples,
                source_rate,
                source_label=source_label,
                source_id=source_id,
            )
            with st.spinner("Loading local model and analyzing speech..."):
                model = _cached_speech_model(str(MODEL_CACHE_ROOT), model_label)
                result = transcribe_prepared(
                    model,
                    prepared,
                    model_name=model_label,
                    language=language_code,
                    task="translate" if translate_clicked else "transcribe",
                )
            st.session_state.speech_request_id = request_id
            st.session_state.speech_error = None
            if translate_clicked:
                st.session_state.speech_translation = result
            else:
                st.session_state.speech_result = result
                st.session_state.speech_translation = None
        except SpeechRecognitionError as exc:
            st.session_state.speech_error = str(exc)

    if st.session_state.get("speech_error"):
        st.error(f"Speech analysis failed: {st.session_state.speech_error}")

    result = st.session_state.get("speech_result")
    translation = st.session_state.get("speech_translation")
    if result is not None:
        probability = (
            f" ({result.language_probability:.1%} confidence)"
            if result.language_probability is not None
            else ""
        )
        st.metric("Detected Language", f"{result.language}{probability}")
        _render_transcript_result(result, prefix="transcription")
        if st.checkbox("Analyze transcript as NATO phonetic alphabet", key="speech_phonetic"):
            _render_phonetic_analysis(result.text)
    if translation is not None:
        _render_transcript_result(translation, prefix="english_translation")


def _resolve_decode_source(
    audio: AudioData,
    source_label: str,
) -> tuple[np.ndarray, int, str]:
    if source_label == "Original Audio":
        return audio.samples, audio.sample_rate, "original"
    processed: ProcessedAudio | None = st.session_state.get("processed_audio")
    if processed is None:
        raise ProcessingError("Processed audio is not available. Apply a processing operation first.")
    return processed.samples, processed.sample_rate, "processed"


def _build_morse_figure(result: MorseDecodeResult, samples_1d: np.ndarray, sample_rate: int) -> go.Figure:
    t, wave = downsample_for_display(samples_1d, sample_rate)
    # Align envelope/mask to same display stride roughly via interpolation indices
    env = result.envelope
    mask = result.binary_mask.astype(np.float64)
    if env.size == samples_1d.size and wave.size != env.size:
        idx = np.linspace(0, env.size - 1, num=wave.size).astype(int)
        env_d = env[idx]
        mask_d = mask[idx]
        thr = np.full_like(env_d, result.threshold)
    else:
        te, env_d = downsample_for_display(env, sample_rate)
        t = te
        mask_d = result.binary_mask
        if mask_d.size != env_d.size:
            idx = np.linspace(0, mask_d.size - 1, num=env_d.size).astype(int)
            mask_d = mask_d.astype(np.float64)[idx]
        else:
            mask_d = mask_d.astype(np.float64)
        thr = np.full_like(env_d, result.threshold)
        wave = wave if wave.size == env_d.size else env_d * 0

    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(x=t, y=wave if wave.size == t.size else env_d, mode="lines", name="Waveform",
                     line={"color": "#5b8cff", "width": 1.0}, opacity=0.7)
    )
    fig.add_trace(
        go.Scattergl(x=t[: env_d.size], y=env_d, mode="lines", name="Tone Envelope",
                     line={"color": "#3dd6c6", "width": 1.3})
    )
    fig.add_trace(
        go.Scattergl(x=t[: thr.size], y=thr, mode="lines", name="Threshold",
                     line={"color": "#f0b429", "width": 1.0, "dash": "dot"})
    )
    fig.add_trace(
        go.Scattergl(
            x=t[: mask_d.size],
            y=mask_d * (float(np.max(env_d)) if env_d.size else 1.0) * 0.9,
            mode="lines",
            name="Detected ON",
            line={"color": "#ff8fab", "width": 1.0},
            opacity=0.55,
        )
    )
    fig.update_layout(
        title={"text": "Morse Detection Overlay", "x": 0.01, "xanchor": "left",
               "font": {"size": 16, "color": "#e6edf7"}},
        xaxis_title="Time (seconds)",
        yaxis_title="Amplitude / Envelope",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(11,18,32,0.55)",
        font={"color": "#c9d4e5", "family": "IBM Plex Sans"},
        margin={"l": 55, "r": 20, "t": 55, "b": 50},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 1, "xanchor": "right"},
        height=420,
    )
    return fig


def _build_dtmf_timeline(result: DTMFDecodeResult, samples_1d: np.ndarray, sample_rate: int) -> go.Figure:
    t, wave = downsample_for_display(samples_1d, sample_rate)
    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(x=t, y=wave, mode="lines", name="Waveform",
                     line={"color": "#5b8cff", "width": 1.0})
    )
    for ev in result.events:
        fig.add_vrect(
            x0=ev.start_s,
            x1=ev.end_s,
            fillcolor="rgba(61,214,198,0.18)",
            line_width=0,
            annotation_text=ev.symbol,
            annotation_position="top left",
            annotation_font_color="#3dd6c6",
        )
    fig.update_layout(
        title={"text": "DTMF Symbol Timeline", "x": 0.01, "xanchor": "left",
               "font": {"size": 16, "color": "#e6edf7"}},
        xaxis_title="Time (seconds)",
        yaxis_title="Amplitude",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(11,18,32,0.55)",
        font={"color": "#c9d4e5", "family": "IBM Plex Sans"},
        margin={"l": 55, "r": 20, "t": 55, "b": 50},
        height=380,
    )
    return fig


def _build_dtmf_segment_spectrum(
    samples_1d: np.ndarray,
    sample_rate: int,
    event,
) -> go.Figure:
    channel = ChannelMode.MONO
    # Use event window
    fft = compute_fft_spectrum(
        samples_1d,
        sample_rate,
        channel=channel,
        start_s=event.start_s,
        end_s=event.end_s,
    )
    freqs, mags = slice_frequency_range(fft.frequencies_hz, fft.magnitude_db, 500.0, 1800.0)
    freqs, mags = downsample_spectrum_for_display(freqs, mags)
    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(x=freqs, y=mags, mode="lines", name="Segment Spectrum",
                     line={"color": "#3dd6c6", "width": 1.2})
    )
    for f, label in ((event.low_hz, "Low"), (event.high_hz, "High")):
        fig.add_vline(x=f, line_dash="dot", line_color="#f0b429",
                      annotation_text=f"{label} {f:.0f} Hz", annotation_font_color="#f0b429")
    fig.update_layout(
        title={"text": f"Spectrum — symbol '{event.symbol}'", "x": 0.01, "xanchor": "left",
               "font": {"size": 16, "color": "#e6edf7"}},
        xaxis_title="Frequency (Hz)",
        yaxis_title="Magnitude (dB)",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(11,18,32,0.55)",
        font={"color": "#c9d4e5", "family": "IBM Plex Sans"},
        margin={"l": 55, "r": 20, "t": 55, "b": 50},
        height=360,
    )
    return fig


def _render_decoder_tab(audio: AudioData) -> None:
    st.markdown('<div class="section-label">Message Decoder</div>', unsafe_allow_html=True)
    st.caption(
        "Morse and DTMF recover **encoded** keypad/tone messages via DSP. "
        "This is not cryptographic decryption and will not invent unsupported flags. "
        "If evidence is weak, the result is: No reliable message detected."
    )

    processed_available = st.session_state.get("processed_audio") is not None
    source_options = ["Original Audio"]
    if processed_available:
        source_options.append("Processed Audio")

    c1, c2 = st.columns(2)
    with c1:
        decoder_kind = st.selectbox("Decoder", options=["Morse Code", "DTMF"], key="dec_kind")
    with c2:
        source_label = st.selectbox(
            "Input Source",
            options=source_options,
            key="dec_source",
            help="Processed Audio uses the committed final pipeline result from the Audio Processing tab.",
        )

    if source_label == "Processed Audio" and not processed_available:
        st.warning("Processed audio is unavailable. Apply a processing operation first.")
        return

    try:
        src_samples_preview, src_sr_preview, _ = _resolve_decode_source(audio, source_label)
        n_ch = 1 if np.asarray(src_samples_preview).ndim == 1 else int(src_samples_preview.shape[1])
    except (ProcessingError, ValueError) as exc:
        _clear_decode_state()
        st.error(f"Decoder source unavailable: {exc}")
        return

    modes = available_channel_modes(n_ch)
    labels = [CHANNEL_LABELS[m] for m in modes]
    choice = st.selectbox(
        "Analysis Channel",
        options=labels,
        index=0,
        key="dec_channel",
        help="Select which channel to decode. Original audio is never modified.",
    )
    channel = modes[labels.index(choice)]

    run = False
    if decoder_kind == "Morse Code":
        nyquist = float(src_sr_preview) / 2.0
        try:
            src_samples, src_sr, _ = _resolve_decode_source(audio, source_label)
            est = estimate_morse_carrier(src_samples, src_sr, channel=channel)
        except Exception:  # noqa: BLE001
            est = None
            src_sr = src_sr_preview

        m1, m2, m3 = st.columns(3)
        with m1:
            auto_carrier = st.checkbox("Auto carrier estimate", value=True, key="dec_auto_car")
            default_car = float(est) if est else float(min(700.0, nyquist * 0.25))
            carrier = st.number_input(
                "Carrier Frequency (Hz)",
                min_value=50.0,
                max_value=float(max(nyquist - 1.0, 51.0)),
                value=default_car,
                step=10.0,
                key="dec_carrier",
                disabled=auto_carrier,
            )
        with m2:
            auto_timing = st.checkbox("Auto timing estimate", value=True, key="dec_auto_tim")
            unit = st.number_input(
                "Timing Unit (seconds)",
                min_value=0.01,
                max_value=1.0,
                value=0.08,
                step=0.01,
                key="dec_unit",
                disabled=auto_timing,
            )
        with m3:
            sensitivity = st.slider(
                "Detection Sensitivity",
                min_value=0.10,
                max_value=0.80,
                value=0.35,
                step=0.05,
                key="dec_sens",
                help="Lower values detect weaker tones (more sensitive).",
            )
        run = st.button("Run Decoder", type="primary", key="dec_run_morse")
        request_id = _decoder_request_identity(
            src_samples_preview, src_sr_preview, source_label, "morse", channel,
            {"auto_carrier": auto_carrier, "carrier_hz": None if auto_carrier else float(carrier),
             "auto_timing": auto_timing, "unit_seconds": None if auto_timing else float(unit),
             "sensitivity": float(sensitivity), "bandwidth_hz": 200.0},
        )
        _sync_decoder_request(request_id)
        if run:
            try:
                samples, sr, _src = _resolve_decode_source(audio, source_label)
                # Channel modes for processed may still use audio.num_channels shape
                result = decode_morse(
                    samples,
                    sr,
                    channel=channel,
                    carrier_hz=None if auto_carrier else float(carrier),
                    auto_carrier=auto_carrier,
                    unit_seconds=None if auto_timing else float(unit),
                    auto_timing=auto_timing,
                    sensitivity=float(sensitivity),
                )
                st.session_state.decode_result = result
                st.session_state.decode_kind = "morse"
                st.session_state.decode_error = None
            except (MorseDecodeError, ProcessingError, FrequencyAnalysisError, ValueError) as exc:
                st.session_state.decode_error = str(exc)
                st.session_state.decode_result = None
                st.session_state.decode_kind = None

    else:  # DTMF
        st.caption("Uses Goertzel detection on standard DTMF low/high frequency pairs.")
        run = st.button("Run Decoder", type="primary", key="dec_run_dtmf")
        request_id = _decoder_request_identity(
            src_samples_preview, src_sr_preview, source_label, "dtmf", channel,
            {"window_seconds": 0.04, "hop_seconds": 0.015,
             "min_tone_seconds": 0.05, "energy_threshold": None},
        )
        _sync_decoder_request(request_id)
        if run:
            try:
                samples, sr, _src = _resolve_decode_source(audio, source_label)
                result = decode_dtmf(samples, sr, channel=channel)
                st.session_state.decode_result = result
                st.session_state.decode_kind = "dtmf"
                st.session_state.decode_error = None
            except (DTMFDecodeError, ProcessingError, FrequencyAnalysisError, ValueError) as exc:
                st.session_state.decode_error = str(exc)
                st.session_state.decode_result = None
                st.session_state.decode_kind = None

    if st.session_state.get("decode_error"):
        st.error(f"Decoder failed: {st.session_state.decode_error}")

    kind = st.session_state.get("decode_kind")
    result = st.session_state.get("decode_result")
    if (result is None or kind != ("morse" if decoder_kind == "Morse Code" else "dtmf")
            or st.session_state.get("decode_request_id") != request_id):
        return

    st.markdown('<div class="section-label">Results</div>', unsafe_allow_html=True)

    if kind == "morse":
        morse_result: MorseDecodeResult = result
        decoded_text = morse_result.text or "No reliable message detected"
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Decoded Text", decoded_text if len(decoded_text) < 24 else decoded_text[:21] + "…")
        r2.metric("Carrier", f"{morse_result.carrier_hz:.1f} Hz")
        r3.metric("Timing Unit", f"{morse_result.unit_seconds:.4f} s")
        r4.metric("Confidence", f"{morse_result.confidence:.2f}")

        st.text_area("Decoded Text (copyable)", value=decoded_text, height=80, key=f"dec_text_morse_{hashlib.sha256(request_id.encode()).hexdigest()}")
        st.code(morse_result.morse_symbols or "(none)", language=None)
        st.caption(f"Pulse sequence: `{morse_result.pulse_sequence or '(none)'}`")
        for w in morse_result.warnings:
            st.warning(w)

        try:
            samples, sr, _ = _resolve_decode_source(audio, source_label)
            wave = select_channel(samples, channel, copy=True)
            st.plotly_chart(_build_morse_figure(morse_result, wave, sr), use_container_width=True)
        except Exception as exc:  # noqa: BLE001
            st.info(f"Visualization unavailable: {exc}")

        export_body = (
            f"Decoder: Morse\n"
            f"Text: {decoded_text}\n"
            f"Morse: {morse_result.morse_symbols}\n"
            f"Carrier_Hz: {morse_result.carrier_hz}\n"
            f"Unit_s: {morse_result.unit_seconds}\n"
            f"Confidence: {morse_result.confidence}\n"
        )
        st.download_button(
            "Download Decoded Result (TXT)",
            data=export_body.encode("utf-8"),
            file_name="morse_decoded.txt",
            mime="text/plain",
            key="dec_dl_morse",
        )

    elif kind == "dtmf":
        dtmf_result: DTMFDecodeResult = result
        seq = dtmf_result.sequence or "No reliable message detected"
        st.metric("Detected Sequence", seq)
        st.text_area("Decoded Sequence (copyable)", value=seq, height=80, key=f"dec_text_dtmf_{hashlib.sha256(request_id.encode()).hexdigest()}")
        for w in dtmf_result.warnings:
            st.warning(w)

        if dtmf_result.events:
            rows = [
                {
                    "Symbol": e.symbol,
                    "Start (s)": round(e.start_s, 4),
                    "End (s)": round(e.end_s, 4),
                    "Duration (s)": round(e.end_s - e.start_s, 4),
                    "Low (Hz)": e.low_hz,
                    "High (Hz)": e.high_hz,
                    "Confidence": round(e.confidence, 3),
                }
                for e in dtmf_result.events
            ]
            st.dataframe(rows, use_container_width=True)

            try:
                samples, sr, _ = _resolve_decode_source(audio, source_label)
                wave = select_channel(samples, channel, copy=True)
                st.plotly_chart(_build_dtmf_timeline(dtmf_result, wave, sr), use_container_width=True)
                # Spectrum for selected event
                idx = st.number_input(
                    "Spectrum event index",
                    min_value=0,
                    max_value=len(dtmf_result.events) - 1,
                    value=0,
                    key="dec_dtmf_ev",
                )
                st.plotly_chart(
                    _build_dtmf_segment_spectrum(wave, sr, dtmf_result.events[int(idx)]),
                    use_container_width=True,
                )
            except Exception as exc:  # noqa: BLE001
                st.info(f"Visualization unavailable: {exc}")

        export_body = "Decoder: DTMF\nSequence: " + seq + "\n\n"
        for e in dtmf_result.events:
            export_body += (
                f"{e.symbol}: {e.start_s:.4f}-{e.end_s:.4f}s "
                f"low={e.low_hz} high={e.high_hz} conf={e.confidence:.3f}\n"
            )
        st.download_button(
            "Download Decoded Result (TXT)",
            data=export_body.encode("utf-8"),
            file_name="dtmf_decoded.txt",
            mime="text/plain",
            key="dec_dl_dtmf",
        )


def main() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="◈",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _inject_styles()

    st.markdown(f'<div class="hero-title">{APP_TITLE}</div>', unsafe_allow_html=True)
    st.markdown(f'<p class="hero-sub">{APP_DESCRIPTION}</p>', unsafe_allow_html=True)

    st.markdown('<div class="section-label">Audio File Upload</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Upload a WAV audio file for local forensic analysis",
        type=["wav"],
        accept_multiple_files=False,
        help="Audio is processed in memory by the Streamlit server. Remote hosting sends uploads to that host. Optional model downloads and fonts use the network.",
    )

    if uploaded is None:
        st.info(
            "Upload a `.wav` file to inspect metadata, waveform, FFT, spectrogram, "
            "apply DSP recovery operations, and decode Morse/DTMF messages."
        )
        return

    try:
        raw = uploaded.getvalue()
        file_id = _file_fingerprint(raw, uploaded.name)
        _init_processing_state(file_id)
        audio = st.session_state.get("loaded_audio")
        if audio is None or st.session_state.get("loaded_audio_id") != file_id:
            audio = load_audio_from_bytes(raw, file_name=uploaded.name)
            st.session_state.loaded_audio = audio
            st.session_state.loaded_audio_id = file_id
    except AudioLoadError as exc:
        st.error(f"Invalid audio file: {exc}")
        return
    except Exception as exc:  # noqa: BLE001
        st.error(
            "Unexpected error while reading the audio file. "
            f"Details: {exc}"
        )
        return

    file_id = _file_fingerprint(raw, audio.file_name)
    _init_processing_state(file_id)
    try:
        workspace = _ensure_workspace(audio)
        # Share the immutable evidence buffer rather than retain a second decoded copy.
        audio = replace(audio, samples=workspace.pipeline.original.samples)
        st.session_state.loaded_audio = audio
    except (ProcessingError, MemoryError) as exc:
        st.error(f"Unable to initialize processing workspace: {exc}")
        return

    st.success(
        f"Loaded `{audio.file_name}` successfully "
        f"({audio.channels_label}, {audio.sample_rate} Hz)."
    )

    tab_overview, tab_wave, tab_fft, tab_spec, tab_proc, tab_stereo, tab_speech, tab_dec = st.tabs(
        [
            "Overview",
            "Waveform",
            "FFT Analysis",
            "Spectrogram",
            "Audio Processing",
            "Stereo Forensics",
            "Speech-to-Text",
            "Message Decoder",
        ]
    )

    with tab_overview:
        _render_overview(audio, raw)
    with tab_wave:
        _render_waveform_tab(audio)
    with tab_fft:
        _render_fft_tab(audio)
    with tab_spec:
        _render_spectrogram_tab(audio)
    with tab_proc:
        _render_processing_tab(audio, raw)
    with tab_stereo:
        _render_stereo_tab(audio)
    with tab_speech:
        _render_speech_tab(audio)
    with tab_dec:
        _render_decoder_tab(audio)


if __name__ == "__main__":
    main()
