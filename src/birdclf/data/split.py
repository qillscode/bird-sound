"""Recordist-grouped, species-stratified train/val/test split.

A recordist appears in exactly one split, so the model can't score well by
recognising a person's microphone or site instead of the bird.
"""
import csv
from collections import Counter
from pathlib import Path

import numpy as np


def filter_recordings(rows: list[dict], min_sr: int) -> list[dict]:
    """Drop recordings whose source sample rate is below min_sr (empty upper band)."""
    return [r for r in rows if int(r["smp"]) >= min_sr]


def split_once(rows: list[dict], test_frac: float, val_frac: float, seed: int) -> np.ndarray:
    """One candidate: assign each recordist at random to train/val/test.

    (sklearn's StratifiedGroupKFold was tried first, but its greedy fold
    assignment barely changes with the seed, so searching over seeds found
    no split with every species in val and test.)
    """
    rng = np.random.default_rng(seed)
    recordists = sorted({r["rec"] for r in rows})
    choice = rng.choice(["train", "val", "test"], size=len(recordists),
                        p=[1 - test_frac - val_frac, val_frac, test_frac])
    assign = dict(zip(recordists, choice))
    return np.array([assign[r["rec"]] for r in rows], dtype=object)


def score_split(rows: list[dict], labels: np.ndarray, test_frac: float, val_frac: float,
                min_per_split: int) -> float:
    """Sum of |actual - target| fraction per species and split. inf if a species is too thin."""
    total = Counter(r["species"] for r in rows)
    err = 0.0
    for split, target in [("test", test_frac), ("val", val_frac)]:
        counts = Counter(r["species"] for r, l in zip(rows, labels) if l == split)
        for sp, n in total.items():
            if counts[sp] < min_per_split:
                return float("inf")
            err += abs(counts[sp] / n - target)
    return err


def best_split(rows: list[dict], test_frac: float = 0.15, val_frac: float = 0.15,
               n_seeds: int = 5000, min_per_split: int = 3, base_seed: int = 42):
    """Random search: try n_seeds candidates, return (labels, seed, score) with the lowest score."""
    best = (None, None, float("inf"))
    for s in range(base_seed, base_seed + n_seeds):
        labels = split_once(rows, test_frac, val_frac, s)
        sc = score_split(rows, labels, test_frac, val_frac, min_per_split)
        if sc < best[2]:
            best = (labels, s, sc)
    if best[0] is None:
        raise RuntimeError("No valid split found; lower min_per_split or the fractions")
    return best


def save_splits(rows: list[dict], labels, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "species", "rec", "split"])
        for r, l in zip(rows, labels):
            w.writerow([r["id"], r["species"], r["rec"], l])


def kfold_assign(rows: list[dict], k: int = 5, n_seeds: int = 5000, min_per_fold: int = 2,
                 base_seed: int = 42) -> tuple[dict, int]:
    """Recordist-grouped k folds for cross-validation, same random search as best_split.

    Returns ({recording id: fold}, seed). Every species gets ~1/k of its recordings
    per fold and at least min_per_fold, so each fold can score every species.
    """
    total = Counter(r["species"] for r in rows)
    recordists = sorted({r["rec"] for r in rows})
    best = (None, None, float("inf"))
    for s in range(base_seed, base_seed + n_seeds):
        assign = dict(zip(recordists, np.random.default_rng(s).integers(0, k, len(recordists))))
        folds = np.array([assign[r["rec"]] for r in rows])
        err = 0.0
        for f in range(k):
            counts = Counter(r["species"] for r, x in zip(rows, folds) if x == f)
            if any(counts[sp] < min_per_fold for sp in total):
                err = float("inf")
                break
            err += sum(abs(counts[sp] / n - 1 / k) for sp, n in total.items())
        if err < best[2]:
            best = (folds, s, err)
    if best[0] is None:
        raise RuntimeError("No valid fold assignment; lower k or min_per_fold")
    return {r["id"]: int(f) for r, f in zip(rows, best[0])}, best[1]
