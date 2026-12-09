"""Copy the best experiment (highest VAL recording macro-F1) to models/best/.

Chosen on val, never on test: test is only for the final, honest number.
Usage: python scripts/export_model.py [--name e4_...]
"""
import argparse
import json
import shutil

from birdclf.config import PROJECT_ROOT, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", help="experiment to export (default: best on val)")
    ap.add_argument("--to-repo", action="store_true", help="also copy into the repo's models/best (for deployment)")
    args = ap.parse_args()

    runs = load_config()["paths"]["models"] / "experiments"
    metas = {p.parent.name: json.loads(p.read_text()) for p in runs.glob("*/meta.json")}
    if not metas:
        raise SystemExit(f"no experiments in {runs}")
    name = args.name or max(metas, key=lambda n: metas[n]["val_rec_macro_f1"])
    print(f"exporting {name} (val rec-F1 {metas[name]['val_rec_macro_f1']:.3f})")

    targets = [runs.parent / "best"]
    if args.to_repo:
        targets.append(PROJECT_ROOT / "models" / "best")
    for dst in targets:
        dst.mkdir(parents=True, exist_ok=True)
        for f in ["model.keras", "meta.json"]:
            shutil.copy2(runs / name / f, dst / f)
        print("->", dst)


if __name__ == "__main__":
    main()
