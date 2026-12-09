"""Load a trained model and classify an audio file.

Uses birdclf.features.audio -> identical preprocessing to training.
"""
import json
from pathlib import Path

import keras
import numpy as np

import birdclf.models.layers  # noqa: F401  (registers custom layers for load_model)
from birdclf.features.audio import extract_windows, load_audio, mel_magnitude, to_feature


def _softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


class BirdClassifier:
    def __init__(self, model_dir: str | Path):
        model_dir = Path(model_dir)
        self.meta = json.loads((model_dir / "meta.json").read_text())
        self.audio = self.meta["audio"]
        self.labels = self.meta["labels"]
        self.species = {f'{s["gen"]}_{s["sp"]}'.lower(): s for s in self.meta["species"]}
        self.model = keras.models.load_model(model_dir / "model.keras")
        self.explain = None
        names = {layer.name for layer in self.model.layers}
        if {"frame_logits", "att_logits"} <= names:          # attention model: expose per-frame outputs
            self.explain = keras.Model(self.model.inputs, [
                self.model.get_layer("frame_logits").output,
                self.model.get_layer("att_logits").output,
            ])

    def predict(self, path: str | Path, top_k: int = 5) -> dict:
        a = self.audio
        y = load_audio(path, a["sample_rate"], a.get("mono", True))
        w, starts, _ = extract_windows(y, a, kinds=(self.meta["feature"],))
        X = w[self.meta["feature"]].astype(np.float32)[..., None]

        win_probs = self.model.predict(X, batch_size=32, verbose=0)    # (n_windows, K)
        clip = win_probs.mean(0)                                        # recording-level answer
        top = np.argsort(clip)[::-1][:top_k]

        out = {
            "duration_sec": len(y) / a["sample_rate"],
            "top": [self._info(i, clip[i]) for i in top],
            "window_start_sec": starts,
            "window_probs": win_probs,
            "labels": self.labels,
        }
        if self.explain is not None:
            frame_logits, att_logits = self.explain.predict(X, batch_size=32, verbose=0)
            n_steps = frame_logits.shape[1]
            step = a["window_sec"] / n_steps
            out["frame_time_sec"] = (starts[:, None] + (np.arange(n_steps) + 0.5) * step).ravel()
            out["frame_probs"] = _softmax(frame_logits, -1).reshape(-1, len(self.labels))
            out["attention"] = _softmax(att_logits, 1).reshape(-1, len(self.labels))
        return out

    def spectrogram(self, path: str | Path, max_sec: float = 60.0) -> np.ndarray:
        """Log-mel of the first max_sec seconds, for display."""
        a = self.audio
        y = load_audio(path, a["sample_rate"], a.get("mono", True))[: int(max_sec * a["sample_rate"])]
        return to_feature(mel_magnitude(y, a), "logmel", a["sample_rate"])

    def _info(self, idx, prob):
        slug = self.labels[idx]
        s = self.species.get(slug, {})
        return {"slug": slug, "en": s.get("en", slug), "scientific": f'{s.get("gen", "")} {s.get("sp", "")}'.strip(),
                "region": s.get("region", ""), "prob": float(prob)}
