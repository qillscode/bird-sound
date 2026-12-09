"""Count A/B-quality Indonesian recordings per candidate species.

Usage:
  python scripts/survey_species.py                      # all candidates, A/B
  python scripts/survey_species.py --selected --quality '">D"'   # chosen species, A-C
Output: data/metadata/species_survey[_<tag>].csv
"""
import argparse
import csv
import statistics
import time

import yaml

from birdclf.config import PROJECT_ROOT, load_config
from birdclf.data.xenocanto import build_query, get_api_key, length_to_sec, search


def summarize(c: dict, recs: list[dict]) -> dict:
    lens = [length_to_sec(r["length"]) for r in recs]
    types = " ".join(r["type"].lower() for r in recs)
    return {
        "en": c["en"],
        "species": f'{c["gen"]} {c["sp"]}',
        "n_rec": len(recs),
        "n_recordists": len({r["rec"] for r in recs}),
        "n_quality_A": sum(r["q"] == "A" for r in recs),
        "n_quality_B": sum(r["q"] == "B" for r in recs),
        "n_quality_C": sum(r["q"] == "C" for r in recs),
        "total_min": round(sum(lens) / 60, 1),
        "median_sec": int(statistics.median(lens)) if lens else 0,
        "n_with_bg_species": sum(bool(r["also"] and r["also"] != [""]) for r in recs),
        "n_song": types.count("song"),
        "n_call": types.count("call"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selected", action="store_true", help="survey only species in config.yaml")
    ap.add_argument("--quality", default='">C"', help='XC quality filter, e.g. \'">D"\' for A-C')
    args = ap.parse_args()

    cfg = load_config()
    if args.selected:
        candidates = cfg["species"]
    else:
        with open(PROJECT_ROOT / "configs" / "candidates.yaml", encoding="utf-8") as f:
            candidates = yaml.safe_load(f)["candidates"]

    key = get_api_key()
    rows = []
    for c in candidates:
        recs = search(build_query(c["gen"], c["sp"], quality=args.quality), key)
        rows.append(summarize(c, recs))
        print(f'{c["en"]:<32} {len(recs):>4}')
        time.sleep(1.0)

    rows.sort(key=lambda r: r["n_rec"], reverse=True)
    name = "species_survey_selected.csv" if args.selected else "species_survey.csv"
    out = cfg["paths"]["metadata"] / name
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
