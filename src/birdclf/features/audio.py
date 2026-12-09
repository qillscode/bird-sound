"""Audio -> mel -> windows.

Used by BOTH preprocessing and inference, so the dashboard computes features
exactly like the training data (no train/serve skew).
"""
from pathlib import Path

import librosa
import numpy as np

N_FFT = 2048
HOP_LENGTH = 512          # 16 ms at 32 kHz -> 313 frames per 5 s window
FEATURES = ("logmel", "pcen")


def load_audio(path: str | Path, sr: int, mono: bool = True) -> np.ndarray:
    y, _ = librosa.load(str(path), sr=sr, mono=mono)
    return y.astype(np.float32)


def mel_magnitude(y: np.ndarray, a: dict) -> np.ndarray:
    """Mel spectrogram (magnitude, power=1) of a whole recording: (n_mels, frames)."""
    return librosa.feature.melspectrogram(
        y=y, sr=a["sample_rate"], n_fft=N_FFT, hop_length=HOP_LENGTH,
        n_mels=a["n_mels"], fmin=a["fmin"], fmax=a["fmax"], power=1.0,
    )


def to_feature(M: np.ndarray, kind: str, sr: int) -> np.ndarray:
    """Whole-recording feature. Computed before windowing so PCEN's
    temporal smoothing sees real context, not a cut edge."""
    if kind == "logmel":
        # ref = recording max: loudness of the recorder doesn't matter, relative level does
        return librosa.amplitude_to_db(M, ref=np.max, top_db=80.0)
    if kind == "pcen":
        # librosa expects int-scaled magnitude for PCEN (see librosa.pcen docs)
        return librosa.pcen(M * (2**31), sr=sr, hop_length=HOP_LENGTH)
    raise ValueError(f"unknown feature {kind}")


def window_frames(a: dict) -> tuple[int, int]:
    """(frames per window, hop in frames)."""
    n = 1 + int(a["window_sec"] * a["sample_rate"] // HOP_LENGTH)
    hop = int(round(a["hop_sec"] * a["sample_rate"] / HOP_LENGTH))
    return n, hop


def window_starts(n_total: int, n_win: int, hop: int) -> np.ndarray:
    if n_total <= n_win:
        return np.array([0])
    return np.arange(0, n_total - n_win + 1, hop)


def activity_scores(M: np.ndarray, starts: np.ndarray, n_win: int) -> np.ndarray:
    """How much each window rises above the recording's own background.

    Per mel band, subtract the median dB over the recording: stationary sound
    (insect drone, hum) has a high median and cancels out; a bird call does not.
    """
    D = librosa.amplitude_to_db(M, ref=np.max, top_db=80.0)
    resid = np.clip(D - np.median(D, axis=1, keepdims=True), 0, None)
    per_frame = resid.mean(axis=0)
    return np.array([per_frame[s:s + n_win].mean() for s in starts])


def _slice(F: np.ndarray, s: int, n_win: int) -> np.ndarray:
    w = F[:, s:s + n_win]
    if w.shape[1] < n_win:                       # short recording: repeat, not zero-pad
        w = np.pad(w, ((0, 0), (0, n_win - w.shape[1])), mode="wrap")
    return w


def extract_windows(y: np.ndarray, a: dict, kinds=FEATURES, max_windows: int | None = None):
    """Audio -> {kind: (n, n_mels, n_frames) float16}, start times (s), activity scores.

    max_windows: keep the most active windows (training). None = all (eval / inference).
    """
    M = mel_magnitude(y, a)
    n_win, hop = window_frames(a)
    starts = window_starts(M.shape[1], n_win, hop)
    scores = activity_scores(M, starts, n_win)

    if max_windows is not None and len(starts) > max_windows:
        keep = np.sort(np.argsort(scores)[::-1][:max_windows])
        starts, scores = starts[keep], scores[keep]

    out = {}
    for k in kinds:
        F = to_feature(M, k, a["sample_rate"])
        out[k] = np.stack([_slice(F, s, n_win) for s in starts]).astype(np.float16)
    start_sec = starts * HOP_LENGTH / a["sample_rate"]
    return out, start_sec.astype(np.float32), scores.astype(np.float32)
