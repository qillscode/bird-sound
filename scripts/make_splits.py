"""Create data/metadata/splits.csv (recordist-grouped, species-stratified).

Usage: python scripts/make_splits.py
Deterministic: same metadata + config -> same split.
"""
from collections import Counter

from birdclf.config import load_config
from birdclf.data.download import load_metadata
from birdclf.data.split import best_split, filter_recordings, save_splits


def main():
    cfg = load_config()
    s = cfg["split"]
    rows = load_metadata(cfg["paths"]["metadata"] / "recordings.csv")
    kept = filter_recordings(rows, cfg["audio"]["min_source_sr"])
    print(f"{len(rows)} recordings, {len(rows) - len(kept)} dropped (sr < {cfg['audio']['min_source_sr']})")

    labels, seed, score = best_split(kept, s["test_frac"], s["val_frac"], s["n_seeds"],
                                     s["min_per_split"], cfg["seed"])
    out = cfg["paths"]["metadata"] / "splits.csv"
    save_splits(kept, labels, out)

    print(f"best seed={seed} score={score:.3f} -> {out}")
    print({k: v for k, v in sorted(Counter(labels).items())})


if __name__ == "__main__":
    main()
