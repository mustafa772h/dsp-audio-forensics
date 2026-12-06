"""Core DSP audio analysis modules."""

from .audio_loader import (
    AudioData,
    AudioLoadError,
    compute_signal_statistics,
    downsample_for_display,
    load_audio_from_bytes,
    load_audio_from_path,
)
from .audio_processing import (
    ProcessedAudio,
    ProcessingError,
    ProcessingOperation,
    apply_bandpass,
    apply_gain,
    apply_highpass,
    apply_lowpass,
    apply_notch,
    change_playback_speed,
    export_wav_bytes,
    process_audio,
    reverse_audio,
)
from .dtmf_decoder import DTMFDecodeError, DTMFDecodeResult, decode_dtmf
from .frequency_analysis import (
    ChannelMode,
    FFTResult,
    FrequencyAnalysisError,
    SpectrogramResult,
    available_channel_modes,
    compute_fft_spectrum,
    compute_spectrogram,
    select_channel,
)
from .morse_decoder import MorseDecodeError, MorseDecodeResult, decode_morse
from .stereo_analysis import (
    StereoAnalysisError,
    StereoComponent,
    StereoSeparation,
    separate_stereo,
)

from .processing_pipeline import (
    AudioSnapshot,
    PipelineError,
    PipelineResult,
    ProcessingPipeline,
    ProcessingStep,
    ResourceLimits,
    SignalMetadata,
    StepExecution,
)

from .noise_analysis import (
    BandAttenuation, NoiseDiagnostics, TonalCandidate, analyze_noise, measure_band_attenuation,
)
from .noise_reduction import spectral_noise_reduce

__all__ = [
    "BandAttenuation",
    "NoiseDiagnostics",
    "TonalCandidate",
    "analyze_noise",
    "measure_band_attenuation",
    "spectral_noise_reduce",
    "AudioSnapshot",
    "PipelineError",
    "PipelineResult",
    "ProcessingPipeline",
    "ProcessingStep",
    "ResourceLimits",
    "SignalMetadata",
    "StepExecution",
    "AudioData",
    "AudioLoadError",
    "ChannelMode",
    "DTMFDecodeError",
    "DTMFDecodeResult",
    "FFTResult",
    "FrequencyAnalysisError",
    "MorseDecodeError",
    "MorseDecodeResult",
    "ProcessedAudio",
    "ProcessingError",
    "ProcessingOperation",
    "SpectrogramResult",
    "StereoAnalysisError",
    "StereoComponent",
    "StereoSeparation",
    "apply_bandpass",
    "apply_gain",
    "apply_highpass",
    "apply_lowpass",
    "apply_notch",
    "available_channel_modes",
    "change_playback_speed",
    "compute_fft_spectrum",
    "compute_signal_statistics",
    "compute_spectrogram",
    "decode_dtmf",
    "decode_morse",
    "downsample_for_display",
    "export_wav_bytes",
    "load_audio_from_bytes",
    "load_audio_from_path",
    "process_audio",
    "reverse_audio",
    "select_channel",
    "separate_stereo",
]
