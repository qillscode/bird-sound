"""Load project config and resolve data paths (local or Colab/Drive)."""
import os
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    root = Path(os.environ.get("BIRDCLF_DATA_ROOT", cfg["data_root"]))
    if not root.is_absolute():
        root = PROJECT_ROOT / root

    cfg["paths"] = {k: root / v for k, v in cfg["paths"].items()}
    cfg["data_root"] = root
    return cfg
