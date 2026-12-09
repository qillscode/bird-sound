"""Download Xeno-canto metadata + audio for the species in config.yaml.

Usage:
  python scripts/download_data.py                  # metadata + audio
  python scripts/download_data.py --metadata-only  # only recordings.csv
Re-running is safe: existing audio files are skipped.
"""
import argparse

from birdclf.config import load_config
from birdclf.data.download import (download_all, fetch_metadata, load_metadata,
                                   save_metadata)
from birdclf.data.xenocanto import get_api_key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata-only", action="store_true")
    ap.add_argument("--refresh-metadata", action="store_true",
                    help="query the API again even if recordings.csv exists")
    args = ap.parse_args()

    cfg = load_config()
    meta_path = cfg["paths"]["metadata"] / "recordings.csv"

    if meta_path.exists() and not args.refresh_metadata:
        rows = load_metadata(meta_path)
        print(f"Loaded {len(rows)} rows from {meta_path}")
    else:
        d = cfg["download"]
        rows = fetch_metadata(cfg["species"], cfg["quality"], get_api_key(),
                              d["min_duration_sec"], d["max_duration_sec"])
        save_metadata(rows, meta_path)
        print(f"Saved {len(rows)} rows to {meta_path}")

    if args.metadata_only:
        return

    failed = download_all(rows, cfg["paths"]["raw"])
    print(f"Done. Failed: {len(failed)} {failed if failed else ''}")


if __name__ == "__main__":
    main()
