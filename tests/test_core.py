"""Tests for the parts that run without TensorFlow (features, split, metrics)."""
import numpy as np

from birdclf.evaluation.metrics import aggregate_by_recording, evaluate
from birdclf.features.audio import activity_scores, extract_windows, mel_magnitude, window_frames, window_starts

A = {"sample_rate": 32000, "n_mels": 128, "fmin": 150, "fmax": 14000, "window_sec": 5.0, "hop_sec": 2.5}


def test_window_frames():
    n, hop = window_frames(A)
    assert n == 313 and hop == 156


def test_short_recording_gives_one_padded_window():
    y = np.random.default_rng(0).normal(0, 0.01, 3 * 32000).astype(np.float32)
    w, starts, _ = extract_windows(y, A)
    assert w["logmel"].shape == (1, 128, 313) and starts.tolist() == [0.0]


def test_window_count():
    assert len(window_starts(1000, 313, 156)) == 1 + (1000 - 313) // 156


def test_activity_prefers_call_over_stationary_noise():
    sr, rng = 32000, np.random.default_rng(0)
    t = np.arange(20 * sr) / sr
    y = 0.05 * np.sin(2 * np.pi * 6000 * t)                        # constant "insect" tone
    y += rng.normal(0, 0.005, len(t))
    call = (t > 12) & (t < 13)
    y[call] += 0.3 * np.sin(2 * np.pi * 2500 * t[call])            # one bird call at 12 s
    M = mel_magnitude(y.astype(np.float32), A)
    n, hop = window_frames(A)
    starts = window_starts(M.shape[1], n, hop)
    best = starts[np.argmax(activity_scores(M, starts, n))] * 512 / sr
    assert 7 < best <= 12                                         # the window containing the call


def test_max_windows_keeps_most_active_in_time_order():
    y = np.random.default_rng(1).normal(0, 0.01, 60 * 32000).astype(np.float32)
    w, starts, _ = extract_windows(y, A, kinds=("logmel",), max_windows=5)
    assert len(starts) == 5 and np.all(np.diff(starts) > 0)


def test_aggregate_by_recording():
    probs = np.array([[0.9, 0.1], [0.6, 0.4], [0.2, 0.8]])
    recs, y_rec, p = aggregate_by_recording(probs, np.array([7, 7, 3]), np.array([0, 0, 1]))
    assert recs.tolist() == [3, 7] and y_rec.tolist() == [1, 0]
    assert np.allclose(p[1], [0.75, 0.25])


def test_evaluate_perfect():
    probs = np.eye(3)[[0, 1, 2, 2]]
    r = evaluate(probs, np.array([0, 1, 2, 2]), np.array([1, 2, 3, 4]), np.array(list("ABCA")), ["a", "b", "c"])
    assert r["rec_macro_f1"] == 1.0 and r["rec_macro_f1_ci95"][0] == 1.0
