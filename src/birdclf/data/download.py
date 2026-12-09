"""Fetch recording metadata and download audio from Xeno-canto (resumable)."""
import csv
import time
from pathlib import Path

import requests
from tqdm import tqdm

from birdclf.data.xenocanto import build_query, length_to_sec, search

META_FIELDS = [
    "id", "species", "en", "gen", "sp", "q", "length_sec", "type", "rec", "lic",
    "cnt", "loc", "lat", "lon", "date", "smp", "also", "file_url", "page_url", "file_path",
]


def species_slug(gen: str, sp: str) -> str:
    return f"{gen}_{sp}".lower()


def fetch_metadata(species: list[dict], quality: str, key: str,
                   min_sec: int, max_sec: int) -> list[dict]:
    rows = []
    for s in species:
        recs = search(build_query(s["gen"], s["sp"], quality=quality), key)
        kept = 0
        for r in recs:
            length = length_to_sec(r["length"])
            if not (min_sec <= length <= max_sec) or not r["file"]:
                continue
            ext = Path(r["file-name"]).suffix.lower() or ".mp3"
            rows.append({
                "id": r["id"],
                "species": species_slug(s["gen"], s["sp"]),
                "en": s["en"], "gen": s["gen"], "sp": s["sp"],
                "q": r["q"], "length_sec": length, "type": r["type"],
                "rec": r["rec"], "lic": r["lic"],
                "cnt": r["cnt"], "loc": r["loc"], "lat": r["lat"], "lon": r["lon"],
                "date": r["date"], "smp": r["smp"],
                "also": ";".join(a for a in r["also"] if a),
                "file_url": r["file"], "page_url": r["url"],
                "file_path": f'{species_slug(s["gen"], s["sp"])}/XC{r["id"]}{ext}',
            })
            kept += 1
        print(f'{s["en"]:<28} {len(recs):>4} found, {kept:>4} kept')
        time.sleep(1.0)
    return rows


def save_metadata(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=META_FIELDS)
        w.writeheader()
        w.writerows(rows)


def load_metadata(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def download_one(url: str, dest: Path, retries: int = 3) -> bool:
    """Download to a .part file, then rename: an interrupted run never leaves a half file."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 16):
                        f.write(chunk)
            tmp.replace(dest)
            return True
        except requests.RequestException:
            time.sleep(2 ** attempt)
    tmp.unlink(missing_ok=True)
    return False


def download_all(rows: list[dict], raw_dir: Path, pause: float = 0.5) -> list[str]:
    """Skip files that already exist; return ids that failed."""
    failed = []
    for r in tqdm(rows, desc="download"):
        dest = raw_dir / r["file_path"]
        if dest.exists() and dest.stat().st_size > 0:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not download_one(r["file_url"], dest):
            failed.append(r["id"])
        time.sleep(pause)
    return failed
