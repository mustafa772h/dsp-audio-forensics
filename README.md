<p align="center"><img src="docs/images/cover.png" alt="DSP Audio Forensics cover artwork" width="100%"></p>

# DSP Audio Forensics System

**A Python-based audio forensics toolkit for signal analysis, digital filtering, noise reduction, and hidden message recovery.**

Created by **Mustafa Hazim**. Copyright © 2026 Mustafa Hazim.

Inspect WAV recordings, compare original and processed signals, build reversible processing recipes, and investigate acoustic encodings in an interactive Streamlit workspace.

An independent Python open-source project. Proposed software license: **GPL-3.0-only**; contributor rights remain subject to owner confirmation. See [NOTICE](NOTICE.md), [LICENSE](LICENSE).

## Features

| Tool | Actual capability |
| --- | --- |
| Overview | WAV validation; format, duration, channels, sample rate, RMS and peak |
| Waveform | Interactive time-domain inspection and channel selection |
| FFT | Hann-window spectrum, time segments, frequency ranges and peak estimation |
| Spectrogram | STFT visualization with adjustable window and overlap |
| Processing pipeline | Reverse, low/high/band-pass, notch, gain and pitch-changing varispeed; sequential steps, edit/remove, Undo/Redo and WAV export |
| Noise | Welch-style PSD, candidate tonal interference and stationary-profile spectral attenuation |
| Stereo | Left/Right, Mid/Side, correlation and reconstruction checks |
| Morse | Tone-envelope and timing-based decoding |
| DTMF | Goertzel-based keypad sequence detection |
| Speech | Optional local multilingual Tiny/Base Faster-Whisper, Arabic/English transcription, English translation and NATO-word interpretation |

## Screenshots and artwork

The banner is decorative ChatGPT-generated cover artwork, not an application screenshot. A feature gallery is optional and is not included. Artwork provenance and separate licensing status are documented in [asset provenance](docs/ASSET_PROVENANCE.md).

## Requirements

Verified environment: **Windows x64, CPython 3.12.10**. Linux, macOS, other Python versions and independent clean installation remain unverified. MATLAB is not required.

Runtime packages are in [requirements.txt](requirements.txt); tests use [requirements-dev.txt](requirements-dev.txt). The [constraints snapshot](constraints-windows-py312.txt) records installed runtime/test dependency versions from the verified environment; it is not a portable lockfile or a successful fresh-install result.

Speech uses CPU INT8 and does not require CUDA in the implemented path. Optional model downloads require network access and additional storage. The excluded local Tiny artifacts occupied about 78 MB; model loading also consumes RAM. No model weights are distributed here.

## Installation and startup — Windows PowerShell

After downloading and extracting the repository into `dsp-audio-forensics`, open PowerShell in that directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -c constraints-windows-py312.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`. Using the environment interpreter directly avoids requiring virtual-environment activation.

For development and tests:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt -c constraints-windows-py312.txt
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
```

These are the intended installation commands. A fresh installation was not performed; package-index availability and compatibility of all minimum versions are not established. The constrained versions describe the environment used for verification.

## Example workflows

1. **Frequency inspection:** upload `samples/demo_tone_440hz.wav`. Select FFT Analysis; expect a peak near 440 Hz. Open Spectrogram to inspect a horizontal tone trace. FFT/STFT dB values use different conventions described below.
2. **Filtering:** with that tone, append a low-pass step with cutoff 200 Hz and order 4. Compare the original and final signal, then Undo. This suppresses the wanted tone; attenuation alone does not establish better audio.
3. **Morse:** upload `samples/morse_sos.wav`, open Message Decoder, select Morse Code and original audio, keep automatic carrier/timing enabled, and run the decoder. Expected synthetic message: `SOS`.
4. **DTMF:** upload `samples/dtmf_4826.wav`, select DTMF in Message Decoder and run. Expected sequence: `4826`. `dtmf_noisy.wav` is a seeded synthetic variant used by the noise regression tests.
5. **Speech:** upload an authorized speech recording, choose a source, language and Tiny/Base model in Speech-to-Text. Use the explicit download button if the selected model is absent. Transcribe or request English translation; verify every result against the recording.

Processing keeps the original signal separate. Download the committed final WAV and retain your original recording independently. Over-range downloads use float WAV unless explicit normalization is selected; listening previews may be normalized separately. Ordinary in-range PCM-16 export introduces quantization and is not a bit-identical archival copy.

Recreate the four synthetic fixtures with:

```powershell
.\.venv\Scripts\python.exe scripts/generate_samples.py
```

This intentionally overwrites only those four files in `samples/`. Parameters and media terms are in [asset provenance](docs/ASSET_PROVENANCE.md).

## Architecture

| Path | Responsibility |
| --- | --- |
| `app.py` | Streamlit controls, plots and session state |
| `core/audio_loader.py` | WAV decoding, metadata and statistics |
| `core/frequency_analysis.py` | FFT/STFT and channel selection |
| `core/audio_processing.py` | Individual DSP operations and export |
| `core/processing_pipeline.py` | Immutable revisions, recipe replay and resource estimates |
| `core/processing_workspace.py` | Undo/Redo and current export |
| `core/noise_analysis.py`, `core/noise_reduction.py` | Candidate tones, PSD and profile-based attenuation |
| `core/stereo_analysis.py` | Mid/Side separation and reconstruction |
| `core/morse_decoder.py`, `core/dtmf_decoder.py` | Acoustic encoding decoders and synthesizers |
| `core/speech_recognition.py`, `core/phonetic_decoder.py` | Local inference integration and explicit-word interpretation |
| `tests/` | Deterministic DSP, state, export and validation regressions |
| `scripts/generate_samples.py` | Reproducible synthetic media |

## Test verification

On December 5, 2026, the unchanged original passed **284 tests** in 12.46 seconds. The prepared candidate passed **285 tests** in 12.08 seconds: the original 284 plus one filename HTML-escaping regression. These are recorded local results, not CI or accuracy guarantees. Final revalidation on December 6 passed **284 original tests in 26.88 seconds** and **285 candidate tests in 26.98 seconds**, with no failures or skips. The two final runs ran concurrently. See [VERIFICATION.md](docs/VERIFICATION.md).

Tests use the existing Windows environment, synthetic inputs and mocked speech inference. They do not require model downloads. Real speech accuracy, independent clean installation and cross-platform behavior are unverified.

## Known limitations

- Full WAV decoding and some transforms allocate large arrays before pipeline checks. Use short recordings; there is no streaming engine or hard RAM cap. Display decimation occurs after transform allocation and can hide brief events.
- The dominant-frequency estimator excludes DC from peak selection. A constant/DC-dominated signal can therefore produce a misleading low-frequency peak (a constant 8,000-frame signal at 8 kHz reported 0.5 Hz).
- FFT uses coherent-gain-corrected one-sided peak amplitude; STFT displays the undoubled complex-coefficient magnitude. A bin-centered unit sine measures about 0 dB in FFT and −6.02 dB in STFT. Do not directly compare those levels or interpret them as calibrated sound-pressure levels.
- STFT can omit incomplete trailing frames. Window length trades time resolution for frequency resolution; interpolated peaks do not improve physical resolving power.
- Forward/backward filtering squares the single-pass response and can produce edge artifacts. Varispeed changes pitch as well as duration. Gain is not denoising.
- Spectral reduction assumes a user-designated stationary-noise interval and may remove useful speech or message tones. Candidate interference is not proof of unwanted noise; lower level is not proof of improved intelligibility.
- Morse/DTMF confidence values are heuristic, not calibrated probabilities. False positives and missed messages are possible. These are not certified communications decoders.
- Local speech transcription/translation can hallucinate, mishear or mistranslate. Tiny/Base performance is not quantified here; NATO interpretation inherits transcription errors.
- Loader containers and some direct helper APIs have weaker immutability/parameter guarantees than committed pipeline snapshots. Model-file existence checks do not guarantee a valid loadable model.

## Privacy and deployment

Locally launched Streamlit processes uploads on your computer. A remotely hosted deployment receives uploads on its hosting server. The application does not send audio to a cloud transcription API in the implemented path.

Explicit speech-model downloads contact their upstream provider. The interface also requests Google Fonts; a local launch is not a guarantee of zero network requests. Transcripts and source labels can contain private information. Review all exports, screenshots and issue attachments before sharing them. This release is not a hardened public upload service.

## Disclaimer

This is an experimental signal-analysis tool, not a certified forensic platform. It does not establish authenticity, chain of custody or admissibility, decrypt arbitrary encrypted audio, or guarantee recovery. Filtering can destroy useful information. See [DISCLAIMER.md](DISCLAIMER.md); the standard [GPL text](LICENSE) contains its warranty and liability provisions. The disclaimer adds no license restrictions.

## Author and licensing

**Created by Mustafa Hazim**  
**Copyright © 2026 Mustafa Hazim**

The proposed license for original source and first-party generated fixtures is **GPL-3.0-only**, subject to final ownership/contributor verification. No “or later” grant or custom noncommercial restriction is added. The complete supplied GPL v3 text is preserved in [LICENSE](LICENSE).

Dependencies and optional downloaded models retain their upstream terms. The user-supplied ChatGPT-generated cover is separate from the software license; applicable artwork terms remain to be confirmed by the owner. See [NOTICE.md](NOTICE.md) and [asset provenance](docs/ASSET_PROVENANCE.md).
