"""Minimal client for the Xeno-canto API v3."""
import os
import time

import requests

API_URL = "https://xeno-canto.org/api/3/recordings"


def get_api_key() -> str:
    """Env var -> .env (local) -> Colab Secrets."""
    key = os.environ.get("XC_API_KEY")
    if not key:
        from dotenv import load_dotenv
        load_dotenv()
        key = os.environ.get("XC_API_KEY")
    if not key:
        try:
            from google.colab import userdata
            key = userdata.get("XC_API_KEY")
        except Exception:
            # Not on Colab, or running in a subprocess (!python) with no kernel
            pass
    if not key:
        raise RuntimeError(
            "XC_API_KEY not set. Locally: put it in .env. On Colab: "
            "os.environ['XC_API_KEY'] = userdata.get('XC_API_KEY') in the notebook first."
        )
    return key


def build_query(gen: str, sp: str, country: str = "Indonesia", quality: str = '">C"') -> str:
    # q:">C" -> quality A or B
    return f'gen:{gen} sp:{sp} cnt:"{country}" q:{quality}'


def search(query: str, key: str, per_page: int = 500, pause: float = 1.0) -> list[dict]:
    """Return all recordings matching query (follows pagination)."""
    recordings, page = [], 1
    while True:
        r = requests.get(
            API_URL,
            params={"query": query, "key": key, "per_page": per_page, "page": page},
            timeout=30,
        )
        r.raise_for_status()
        data = r.json()
        recordings.extend(data.get("recordings", []))
        if page >= int(data.get("numPages", 1)):
            return recordings
        page += 1
        time.sleep(pause)


def length_to_sec(length: str) -> int:
    """'1:23' or '1:02:03' -> seconds."""
    sec = 0
    for part in length.split(":"):
        sec = sec * 60 + int(part)
    return sec
