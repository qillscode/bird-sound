"""Build window-level features for every split -> data/processed/{split}.npz

Train: top-N most active windows per recording (max_windows_per_rec).
Val/test: ALL windows, so recording-level evaluation matches real inference.

Usage: python scripts/build_features.py [--limit N]   (--limit: quick test)
"""
import argparse
import csv

import numpy as np
from tqdm import tqdm

from birdclf.config import load_config
from birdclf.data.download import load_metadata
from birdclf.features.audio import FEATURES, extract_windows, load_audio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="recordings per split (testing)")
    args = ap.parse_args()

    cfg = load_config()
    a, P = cfg["audio"], cfg["paths"]
    labels = [f'{s["gen"]}_{s["sp"]}'.lower() for s in cfg["species"]]
    label_idx = {s: i for i, s in enumerate(labels)}

    meta = {r["id"]: r for r in load_metadata(P["metadata"] / "recordings.csv")}
    with open(P["metadata"] / "splits.csv", encoding="utf-8") as f:
        splits = list(csv.DictReader(f))

    P["processed"].mkdir(parents=True, exist_ok=True)
    for split in ["train", "val", "test"]:
        rows = [meta[s["id"]] for s in splits if s["split"] == split][: args.limit]
        cap = a["max_windows_per_rec"] if split == "train" else None
        feats = {k: [] for k in FEATURES}
        y, rec, q, start, score = [], [], [], [], []

        for r in tqdm(rows, desc=split):
            audio = load_audio(P["raw"] / r["file_path"], a["sample_rate"], a["mono"])
            w, st, sc = extract_windows(audio, a, FEATURES, cap)
            for k in FEATURES:
                feats[k].append(w[k])
            n = len(st)
            y += [label_idx[r["species"]]] * n
            rec += [int(r["id"])] * n
            q += [r["q"]] * n
            start.append(st)
            score.append(sc)

        out = P["processed"] / f"{split}.npz"
        np.savez(out, **{k: np.concatenate(v) for k, v in feats.items()},
                 y=np.array(y, np.int32), rec_id=np.array(rec, np.int64),
                 q=np.array(q), start_sec=np.concatenate(start),
                 activity=np.concatenate(score), labels=np.array(labels))
        print(f"{split}: {len(y)} windows from {len(rows)} recordings -> {out}")


if __name__ == "__main__":
    main()
