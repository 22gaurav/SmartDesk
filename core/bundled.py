"""Models shipped inside the app, so it works right after unzipping.

The release build puts them in a `models/` folder next to the code: inside the
PyInstaller bundle (sys._MEIPASS) when frozen, or in the repository when run from
source after `python tools/fetch_models.py`.
"""
from __future__ import annotations

import sys
from pathlib import Path

MINILM_DIR = "all-MiniLM-L6-v2"


def bundled_models_dir() -> Path:
    base = getattr(sys, "_MEIPASS", None)
    root = Path(base) if base else Path(__file__).resolve().parent.parent
    return root / "models"


def bundled_minilm() -> Path | None:
    d = bundled_models_dir() / MINILM_DIR
    return d if (d / "config.json").exists() else None


def bundled_gguf(filename: str) -> Path | None:
    p = bundled_models_dir() / filename
    return p if p.is_file() and p.stat().st_size > 50 * 2**20 else None
