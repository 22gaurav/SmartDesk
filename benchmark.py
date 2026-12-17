"""Measure analysis performance on generated files (never touches real folders).

    python benchmark.py                 # 50, 200 and 1000 files, Smart Scan
    python benchmark.py --sizes 200 --quick

Reports scanning, extraction, model cold start, embedding, clustering and
naming separately. Run twice to see warm (cached) numbers.
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

TOPICS = {
    "resume": "resume cover letter job application interview experience hiring",
    "invoice": "invoice receipt payment tax bank statement amount due",
    "ml": "transformer attention neural network training pytorch model dataset",
    "travel": "flight hotel booking itinerary passport trip reservation",
    "paper": "research paper abstract literature review conference citation",
    "recipe": "recipe ingredients cooking dinner oven bake vegetables",
}
EXTS = [".txt", ".md", ".py", ".csv"]


def generate(root: Path, n: int) -> None:
    rnd = random.Random(n)
    for i in range(n):
        topic = rnd.choice(list(TOPICS))
        words = TOPICS[topic].split()
        name = f"{topic}_{rnd.choice(words)}_{i}{rnd.choice(EXTS)}"
        body = " ".join(rnd.choice(words) for _ in range(120))
        (root / name).write_text(body)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[50, 200, 1000])
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    os.environ.setdefault("SMARTDESK_DATA_DIR", tempfile.mkdtemp(prefix="smartdesk-bench-"))
    from core.analyzer import Analyzer
    from core.settings import Settings
    from storage.database import Database

    db = Database()
    for n in args.sizes:
        with tempfile.TemporaryDirectory() as tmp:
            generate(Path(tmp), n)
            for run in ("cold", "warm"):
                r = Analyzer(db, Settings()).analyze(Path(tmp), smart=not args.quick)
                t = r.timings
                print(f"{n:>5} files {run:>4} [{r.embedder}, {r.backend}] "
                      + " ".join(f"{k}={t[k]:.2f}s" for k in
                                 ("scan", "extraction", "model_load", "embedding",
                                  "clustering", "naming", "total") if k in t)
                      + f"  groups={len(r.groups)} ungrouped={len(r.ungrouped)}")


if __name__ == "__main__":
    main()
