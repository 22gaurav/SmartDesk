"""Download the models the release build ships inside the app (run before PyInstaller).

    python tools/fetch_models.py            # MiniLM + Qwen2.5 1.5B
    python tools/fetch_models.py --no-minilm  # Intel Macs (no PyTorch)
"""
from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.bundled import MINILM_DIR, bundled_models_dir  # noqa: E402
from integrations.local_llm import DEFAULT_MODEL, MODELS  # noqa: E402


def fetch_gguf(key: str, dest_dir: Path) -> Path:
    spec = MODELS[key]
    dest = dest_dir / spec.filename
    if dest.exists() and dest.stat().st_size > spec.size_mb * 0.8 * 2**20:
        print(f"have {dest}")
        return dest
    part = dest.with_suffix(".part")
    print(f"downloading {spec.url}")
    with urllib.request.urlopen(spec.url, timeout=60) as resp, open(part, "wb") as fh:
        shutil.copyfileobj(resp, fh, 1 << 20)
    with open(part, "rb") as fh:
        if fh.read(4) != b"GGUF":
            raise SystemExit(f"{spec.filename} is not a GGUF file")
    part.replace(dest)
    print(f"saved {dest} ({dest.stat().st_size / 2**20:.0f} MB)")
    return dest


def fetch_minilm(dest_dir: Path) -> Path:
    from sentence_transformers import SentenceTransformer

    from core.embedder import MODEL_NAME

    dest = dest_dir / MINILM_DIR
    if (dest / "config.json").exists():
        print(f"have {dest}")
        return dest
    SentenceTransformer(MODEL_NAME, device="cpu").save(str(dest))
    print(f"saved {dest}")
    return dest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-minilm", action="store_true")
    ap.add_argument("--llm", default=DEFAULT_MODEL, choices=sorted(MODELS) + ["none"])
    args = ap.parse_args()
    out = bundled_models_dir()
    out.mkdir(parents=True, exist_ok=True)
    if not args.no_minilm:
        fetch_minilm(out)
    if args.llm != "none":
        fetch_gguf(args.llm, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
