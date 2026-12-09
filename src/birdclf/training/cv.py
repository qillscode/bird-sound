"""Recordist-grouped k-fold cross-validation (notebook 03).

Why: the fixed test set has only 50 recordings from 7 recordists, and PCEN vs log-mel
went in opposite directions on val and test. In CV every recording is predicted exactly
once by a model that never saw its recordist (out-of-fold), so the comparison uses ~400
recordings instead of 50, and both models are compared on the SAME recordings (paired).

All recordings use the same window rule as training: the top-N most active windows.
"""
import gc
import json
from pathlib import Path

import numpy as np

from birdclf.evaluation.metrics import aggregate_by_recording, macro_f1

SPLITS = ("train", "val", "test")


def _top_per_rec(rec: np.ndarray, act: np.ndarray, cap: int) -> np.ndarray:
    """Mask keeping the `cap` most active windows of each recording."""
    order = np.lexsort((-act, rec))
    r = rec[order]
    first = np.r_[True, r[1:] != r[:-1]]
    start = np.maximum.accumulate(np.where(first, np.arange(len(r)), 0))
    keep = np.zeros(len(rec), bool)
    keep[order[(np.arange(len(r)) - start) < cap]] = True
    return keep


def load_pool(proc_dir: Path, feature: str, cap: int) -> dict:
    """All recordings from the three split files as one pool."""
    parts = {k: [] for k in ("X", "y", "rec_id", "q")}
    labels = None
    for s in SPLITS:
        d = np.load(Path(proc_dir) / f"{s}.npz")
        keep = _top_per_rec(d["rec_id"], d["activity"], cap)
        parts["X"].append(d[feature][keep])
        for k in ("y", "rec_id", "q"):
            parts[k].append(d[k][keep])
        labels = d["labels"].tolist()
    pool = {k: np.concatenate(v) for k, v in parts.items()}
    pool["labels"] = labels
    return pool


def _subset(pool: dict, mask: np.ndarray) -> dict:
    return {**{k: pool[k][mask] for k in ("X", "y", "rec_id", "q")}, "labels": pool["labels"]}


def run_cv(name: str, exp: dict, cfg: dict, pool: dict, fold_of: dict, out_dir: Path) -> None:
    """Train k models for one experiment. Resumable: finished folds are skipped.

    fold_of: {recording id: fold}. Saves out_dir/name/fold{f}.npz with recording-level
    out-of-fold probabilities (models themselves are not kept: they would be ~100 MB each).
    """
    import keras  # heavy import only when training

    from birdclf.training.train import fit_model, predict_windows

    k = cfg["cv"]["n_folds"]
    out = Path(out_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    win_fold = np.array([fold_of[str(r)] for r in pool["rec_id"]])
    excl = np.isin(pool["q"], list(exp.get("exclude_quality", ())))

    for f in range(k):
        path = out / f"fold{f}.npz"
        if path.exists():
            print(f"{name} fold {f}: sudah ada, lewati")
            continue
        val_f = (f + 1) % k
        tr = _subset(pool, (win_fold != f) & (win_fold != val_f) & ~excl)
        va = _subset(pool, win_fold == val_f)
        te = _subset(pool, win_fold == f)

        model, history, minutes = fit_model(exp, cfg, tr, va)
        recs, y_rec, p_rec = aggregate_by_recording(predict_windows(model, te), te["rec_id"], te["y"])
        q_of = dict(zip(te["rec_id"].tolist(), te["q"].tolist()))
        np.savez(path, rec_id=recs, y=y_rec, probs=p_rec, q=np.array([q_of[r] for r in recs]),
                 fold=f, minutes=minutes, epochs=len(history.get("loss", [])))
        print(f"{name} fold {f}: rec-F1 {macro_f1(y_rec, p_rec.argmax(1)):.3f} | "
              f"{len(recs)} rekaman | {minutes:.1f} min")

        del model
        keras.backend.clear_session()
        gc.collect()


def load_cv(out_dir: Path, name: str) -> dict:
    """Concatenate the out-of-fold predictions of one experiment (sorted by recording id)."""
    files = sorted((Path(out_dir) / name).glob("fold*.npz"))
    if not files:
        raise FileNotFoundError(f"no folds for {name}")
    ds = [np.load(p) for p in files]
    out = {k: np.concatenate([d[k] for d in ds]) for k in ("rec_id", "y", "probs", "q")}
    out["fold"] = np.concatenate([np.full(len(d["y"]), int(d["fold"])) for d in ds])
    order = np.argsort(out["rec_id"])
    out = {k: v[order] for k, v in out.items()}
    out["pred"] = out["probs"].argmax(1)
    out["fold_f1"] = {int(d["fold"]): float(macro_f1(d["y"], d["probs"].argmax(1))) for d in ds}
    out["minutes"] = float(sum(float(d["minutes"]) for d in ds))
    return out


def paired_bootstrap(y, pred_a, pred_b, n_boot: int = 2000, seed: int = 42) -> dict:
    """Macro-F1 difference b - a on the same recordings, resampled together.

    Resampling the SAME recordings for both models removes the 'which recordings are
    in the test set' noise that made the single test split unreliable.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        diffs.append(macro_f1(y[i], pred_b[i]) - macro_f1(y[i], pred_a[i]))
    diffs = np.array(diffs)
    return {"diff": float(macro_f1(y, pred_b) - macro_f1(y, pred_a)),
            "ci95": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))],
            "p_b_better": float((diffs > 0).mean())}


def save_summary(path: Path, summary: dict) -> None:
    Path(path).write_text(json.dumps(summary, indent=2))
