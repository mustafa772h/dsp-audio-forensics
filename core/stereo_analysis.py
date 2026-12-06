"""Stereo Mid/Side separation for forensic channel unmixing.

Operations (sample-aligned, no normalization):
    Left  = L
    Right = R
    Mid   = (L + R) / 2
    Side  = (L - R) / 2

Reconstruction identity:
    L = Mid + Side
    R = Mid - Side
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from .audio_processing import export_wav_bytes


class StereoAnalysisError(ValueError):
    """Invalid stereo input or parameters."""


class StereoComponent(str, Enum):
    LEFT = "left"
    RIGHT = "right"
    MID = "mid"
    SIDE = "side"


SILENCE_STD = 1e-12


@dataclass(frozen=True)
class StereoSeparation:
    """Derived stereo components. Source samples are never stored mutated."""

    sample_rate: int
    left: np.ndarray
    right: np.ndarray
    mid: np.ndarray
    side: np.ndarray
    left_rms: float
    right_rms: float
    mid_rms: float
    side_rms: float
    correlation: float | None

    @property
    def duration_seconds(self) -> float:
        n = int(self.left.shape[0])
        return float(n) / float(self.sample_rate) if self.sample_rate > 0 else 0.0

    @property
    def total_samples(self) -> int:
        return int(self.left.shape[0])

    def component(self, name: StereoComponent | str) -> np.ndarray:
        key = StereoComponent(name)
        if key == StereoComponent.LEFT:
            return self.left
        if key == StereoComponent.RIGHT:
            return self.right
        if key == StereoComponent.MID:
            return self.mid
        return self.side


def _channel_rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def left_right_correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    """Pearson correlation of L and R. None if a channel is silent/constant."""
    l = np.asarray(left, dtype=np.float64).reshape(-1)
    r = np.asarray(right, dtype=np.float64).reshape(-1)
    if l.size != r.size or l.size < 2:
        return None
    sl = float(np.std(l))
    sr = float(np.std(r))
    if sl < SILENCE_STD or sr < SILENCE_STD:
        return None
    corr = float(np.corrcoef(l, r)[0, 1])
    if not np.isfinite(corr):
        return None
    return corr


def separate_stereo(samples: np.ndarray, sample_rate: int) -> StereoSeparation:
    """Extract Left, Right, Mid, Side from a two-channel buffer."""
    sr = int(sample_rate)
    if sr <= 0:
        raise StereoAnalysisError("sample_rate must be positive.")

    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise StereoAnalysisError(
            "Stereo separation requires exactly two-channel (stereo) input."
        )
    if arr.shape[0] == 0:
        raise StereoAnalysisError("Cannot separate an empty stereo buffer.")
    if not np.all(np.isfinite(arr)):
        raise StereoAnalysisError("Input samples contain NaN or Inf values.")

    left = arr[:, 0].copy()
    right = arr[:, 1].copy()
    mid = (left + right) / 2.0
    side = (left - right) / 2.0

    return StereoSeparation(
        sample_rate=sr,
        left=left,
        right=right,
        mid=mid,
        side=side,
        left_rms=_channel_rms(left),
        right_rms=_channel_rms(right),
        mid_rms=_channel_rms(mid),
        side_rms=_channel_rms(side),
        correlation=left_right_correlation(left, right),
    )


def reconstruct_from_mid_side(
    mid: np.ndarray,
    side: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Recover L = Mid + Side, R = Mid - Side."""
    m = np.asarray(mid, dtype=np.float64).reshape(-1)
    s = np.asarray(side, dtype=np.float64).reshape(-1)
    if m.shape != s.shape:
        raise StereoAnalysisError("Mid and Side arrays must have the same shape.")
    left = m + s
    right = m - s
    return left, right


def export_component_wav(
    separation: StereoSeparation,
    component: StereoComponent | str,
    *,
    subtype: str | None = None,
) -> bytes:
    """Export one derived mono signal without implicit clipping.

    PCM_16 is used when the signal fits normalized full scale. Signals with a
    peak above 1.0 are automatically stored as 32-bit float WAV unless the
    caller explicitly requests another subtype.
    """
    samples = separation.component(component)
    return export_wav_bytes(
        samples,
        separation.sample_rate,
        subtype=subtype,
        clip_pcm=False,
    )
