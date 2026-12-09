"""Load processed windows and build tf.data pipelines."""
from pathlib import Path

import numpy as np
import tensorflow as tf


def load_split(proc_dir: Path, split: str, feature: str, exclude_quality=()) -> dict:
    d = np.load(Path(proc_dir) / f"{split}.npz")
    keep = ~np.isin(d["q"], list(exclude_quality)) if exclude_quality else np.ones(len(d["y"]), bool)
    return {
        "X": d[feature][keep],            # float16 (n, n_mels, frames)
        "y": d["y"][keep],
        "rec_id": d["rec_id"][keep],
        "q": d["q"][keep],
        "start_sec": d["start_sec"][keep],
        "labels": d["labels"].tolist(),
    }


def sample_weights(y: np.ndarray, q: np.ndarray, n_classes: int, quality_weight: dict) -> np.ndarray:
    """class weight (balanced over windows) x quality weight (C counts less: noisier label)."""
    counts = np.bincount(y, minlength=n_classes)
    class_w = len(y) / (n_classes * np.maximum(counts, 1))
    qw = np.array([quality_weight[x] for x in q])
    w = class_w[y] * qw
    return (w / w.mean()).astype(np.float32)


def _mixup(x, y, w, alpha):
    """Blend random pairs inside a batch. Labels become soft (e.g. 0.7 Tesia + 0.3 Koel):
    like two birds calling at once, and it discourages over-confident predictions."""
    b = tf.shape(x)[0]
    g1 = tf.random.gamma([b], alpha)
    g2 = tf.random.gamma([b], alpha)
    lam = g1 / (g1 + g2 + 1e-8)
    idx = tf.random.shuffle(tf.range(b))
    lx = tf.reshape(lam, [-1, 1, 1, 1])
    ly = tf.reshape(lam, [-1, 1])
    x = lx * x + (1 - lx) * tf.gather(x, idx)
    y = ly * y + (1 - ly) * tf.gather(y, idx)
    w = lam * w + (1 - lam) * tf.gather(w, idx)
    return x, y, w


def make_dataset(X, y, n_classes, weights=None, batch_size=32, shuffle=False,
                 mixup_alpha=0.0, seed=42) -> tf.data.Dataset:
    Y = np.eye(n_classes, dtype=np.float32)[y]               # one-hot (needed for mixup & F1Score)
    W = np.ones(len(y), np.float32) if weights is None else weights
    ds = tf.data.Dataset.from_tensor_slices((X, Y, W))
    if shuffle:
        ds = ds.shuffle(len(X), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    ds = ds.map(lambda x, y, w: (tf.cast(x, tf.float32)[..., None], y, w),
                num_parallel_calls=tf.data.AUTOTUNE)
    if mixup_alpha > 0:
        ds = ds.map(lambda x, y, w: _mixup(x, y, w, mixup_alpha), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)
