"""Benchmark speed, peak memory and grouping quality on generated folders.

Never touches real folders. Each folder size runs in its own process so the peak
RAM figure belongs to that run alone.

    python benchmark.py                      # 50, 500 and 2000 files, Smart Scan
    python benchmark.py --sizes 200 5000     # pick sizes
    python benchmark.py --quick              # Quick Scan (filenames + metadata only)
    python benchmark.py --low-memory         # low-memory mode settings
    python benchmark.py --json out.json      # also write the numbers as JSON

Quality: the generated files come from topics with deliberately varied file names
(synonyms, no topic word in many names) plus unrelated "noise" files that should
stay where they are. Reported metrics:

* pairwise precision / recall / F1: do files that belong together end up together?
* ARI: adjusted Rand index against the true topics (noise counted as singletons)
* noise kept: share of unrelated files that were (correctly) left ungrouped
* rules: precision/recall of the instruction "one folder for receipts, another for
  document images, another for the applications I made" on the demo desktop
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

TOPICS = {
    "job": (["resume", "cv", "cover_letter", "job_offer", "interview_notes", "application"],
            "resume curriculum vitae cover letter job application interview experience hiring "
            "recruiter position candidate skills employment offer salary"),
    "finance": (["invoice", "electricity_bill", "bank_statement", "receipt", "tax_return",
                 "payment_confirmation"],
                "invoice receipt payment tax bank statement amount due billing account "
                "transaction balance total paid refund"),
    "ml": (["transformer", "attention_layer", "train", "dataset_loader", "model_eval",
            "neural_net"],
           "transformer attention neural network training pytorch model dataset gradient "
           "optimizer loss epoch embedding layer"),
    "travel": (["flight_ticket", "hotel_booking", "itinerary", "boarding_pass", "visa_form",
                "trip_plan"],
               "flight hotel booking itinerary passport trip reservation airline check-in "
               "travel destination luggage"),
    "research": (["paper", "literature_review", "survey", "abstract", "thesis_draft",
                  "related_work"],
                 "research paper abstract literature review conference citation journal "
                 "experiment results methodology references"),
    "recipes": (["recipe", "dinner_ideas", "baking", "meal_plan", "grocery", "soup"],
                "recipe ingredients cooking dinner oven bake vegetables flour sugar boil "
                "simmer kitchen"),
}
EXTS = [".txt", ".md", ".csv"]
# Unrelated one-off files: each is the only file about its subject.
SINGLETONS = [
    "guitar chords capo strumming song lyrics", "car insurance renewal premium vehicle policy",
    "garden plan tomatoes compost soil seeds", "wedding invitation guest list venue rsvp",
    "dog vaccination vet appointment puppy", "apartment lease landlord deposit rent",
    "marathon training plan running pace km", "knitting pattern yarn needles stitch",
    "chess opening sicilian defence gambit", "astronomy telescope moon saturn rings",
    "piano practice scales sonata metronome", "bicycle repair chain gears brakes",
    "aquarium fish tank filter water ph", "birthday party cake balloons games",
    "camping gear tent sleeping bag stove", "home renovation kitchen tiles plumber",
    "tax deadline form filing extension irs", "volunteering food bank shift schedule",
    "photography lens aperture shutter iso", "coffee brewing grinder espresso beans",
    "board game rules dice tokens players", "language learning spanish verbs vocabulary",
    "yoga poses breathing stretch mat", "wine tasting notes vineyard red grape",
    "car maintenance oil change tyres service", "baby names list favourites meaning",
    "podcast episode outline guest intro", "electric scooter charging battery range",
    "pottery class clay wheel glaze kiln", "fantasy football draft players league",
]
NOISE_WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima "
               "mike november oscar papa quebec romeo sierra tango uniform victor whiskey "
               "xray yankee zulu").split()


def generate(root: Path, n: int, noise_share: float = 0.15) -> dict[str, str | None]:
    """Write ``n`` files; return {filename: topic or None for noise}."""
    rnd = random.Random(n)
    labels: dict[str, str | None] = {}
    singles = list(SINGLETONS)
    rnd.shuffle(singles)
    for i in range(n):
        if singles and rnd.random() < noise_share:
            words = singles.pop().split()
            name = f"{words[0]}_{words[1]}_{i}.txt"
            body = " ".join(rnd.choice(words) for _ in range(60))
            labels[name] = None
        else:
            topic = rnd.choice(list(TOPICS))
            stems, vocab = TOPICS[topic]
            words = vocab.split()
            name = f"{rnd.choice(stems)}_{rnd.randint(1, 99)}_{i}{rnd.choice(EXTS)}"
            body = " ".join(rnd.choice(words) for _ in range(120))
            labels[name] = topic
        (root / name).write_text(body)
    return labels


def quality(groups: list[set[str]], labels: dict[str, str | None]) -> dict:
    from sklearn.metrics import adjusted_rand_score

    assigned = {}
    for gi, g in enumerate(groups):
        for name in g:
            assigned[name] = gi
    names = list(labels)
    tp = fp = fn = 0
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            same_true = labels[a] is not None and labels[a] == labels[b]
            same_pred = a in assigned and assigned.get(a) == assigned.get(b)
            tp += same_true and same_pred
            fp += same_pred and not same_true
            fn += same_true and not same_pred
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    true = [labels[n] or f"noise-{n}" for n in names]
    pred = [assigned.get(n, f"single-{n}") for n in names]
    noise = [n for n in names if labels[n] is None]
    kept = sum(1 for n in noise if n not in assigned) / len(noise) if noise else 1.0
    return {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3),
            "ari": round(adjusted_rand_score(true, pred), 3), "noise_kept": round(kept, 3)}


def rules_quality(db_dir: Path) -> dict:
    """Instruction accuracy on the demo desktop (known ground truth)."""
    from core.analyzer import Analyzer
    from core.demo import create_demo_desktop
    from core.instructions import parse_instruction
    from core.settings import Settings
    from storage.database import Database

    root = create_demo_desktop(db_dir / "demo" / "Desktop")
    s = Settings()
    s.llm_backend = os.environ.get("SMARTDESK_BENCH_LLM", "Off")
    an = Analyzer(Database(db_dir / "rules.sqlite3"), s)
    res = an.analyze(root, smart=True)
    t = time.perf_counter()
    ops = parse_instruction("create one folder containing all the applications I made, "
                            "another for all my receipts, and another for all document "
                            "images").operations
    an.replan(res, ops)
    replan_s = time.perf_counter() - t
    truth = {"Applications": {"weather_app", "expense_tracker", "WeatherApp-Setup-1.2.exe",
                              "Calculator.app", "Visual Studio Code.app"},
             "Receipts": {"invoice_march.pdf", "electricity_bill_april.pdf",
                          "receipt_cafe_2024-03-02.jpg"},
             "Document Images": {"scan_passport_page.png", "receipt_cafe_2024-03-02.jpg"}}
    got = {g.name: {p.name for p in g.files} for g in res.groups}
    tp = fp = fn = 0
    for name, want in truth.items():
        have = got.get(name, set())
        tp += len(have & want)
        fp += len(have - want)
        fn += len(want - have - set().union(*(got.get(o, set()) for o in truth if o != name)))
    return {"precision": round(tp / (tp + fp), 3) if tp + fp else 0.0,
            "recall": round(tp / (tp + fn), 3) if tp + fn else 0.0,
            "replan_ms": round(replan_s * 1000, 1)}


def one(n: int, quick: bool, low_memory: bool) -> dict:
    from core.analyzer import Analyzer
    from core.resources import peak_rss_mb
    from core.settings import Settings
    from storage.database import Database

    out: dict = {"files": n, "mode": "quick" if quick else "smart", "low_memory": low_memory}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "folder"
        root.mkdir()
        labels = generate(root, n)
        db = Database(Path(tmp) / "bench.sqlite3")
        s = Settings()
        s.llm_backend = "Off"
        s.low_memory_mode = low_memory
        for run in ("cold", "warm"):
            t = time.perf_counter()
            r = Analyzer(db, s).analyze(root, smart=not quick)
            wall = time.perf_counter() - t
            out[run] = {k: round(v, 3) for k, v in r.timings.items()}
            out[run]["wall"] = round(wall, 3)
        out["embedder"], out["backend"] = r.embedder, r.backend
        out["groups"], out["ungrouped"] = len(r.groups), len(r.ungrouped)
        out["quality"] = quality([{p.name for p in g.files} for g in r.groups], labels)
        # Editing the plan in words reuses everything in memory.
        from core.instructions import parse_instruction

        t = time.perf_counter()
        Analyzer(db, s).replan(r, parse_instruction(
            "put recipes in Cooking and keep csv files outside").operations)
        out["replan_ms"] = round((time.perf_counter() - t) * 1000, 1)
        if n == min(ARGS.sizes):
            out["rules"] = rules_quality(Path(tmp))
    out["peak_rss_mb"] = round(peak_rss_mb(), 1)
    return out


def main() -> None:
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[50, 500, 2000])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--low-memory", action="store_true")
    ap.add_argument("--json", metavar="PATH")
    ap.add_argument("--one", type=int, help=argparse.SUPPRESS)
    ARGS = ap.parse_args()
    os.environ.setdefault("SMARTDESK_DATA_DIR", tempfile.mkdtemp(prefix="smartdesk-bench-"))
    if ARGS.one:
        print(json.dumps(one(ARGS.one, ARGS.quick, ARGS.low_memory)))
        return
    results = []
    for n in ARGS.sizes:
        cmd = [sys.executable, __file__, "--one", str(n), "--sizes", *map(str, ARGS.sizes)]
        cmd += ["--quick"] if ARGS.quick else []
        cmd += ["--low-memory"] if ARGS.low_memory else []
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(proc.stderr[-2000:])
            raise SystemExit(proc.returncode)
        r = json.loads(proc.stdout.strip().splitlines()[-1])
        results.append(r)
        c, w, q = r["cold"], r["warm"], r["quality"]
        print(f"{n:>6} files [{r['embedder']}, {r['backend']}] "
              f"cold {c['wall']:.2f}s (scan {c['scan']:.2f}, extract {c['extraction']:.2f}, "
              f"model {c.get('model_load', 0):.2f}, embed {c['embedding']:.2f}, "
              f"cluster {c['clustering']:.2f}, name {c['naming']:.2f}) · warm {w['wall']:.2f}s · "
              f"replan {r['replan_ms']:.0f} ms · peak RAM {r['peak_rss_mb']:.0f} MB")
        print(f"{'':>6}       groups {r['groups']}, ungrouped {r['ungrouped']} · pairwise "
              f"P {q['precision']:.2f} R {q['recall']:.2f} F1 {q['f1']:.2f} · ARI {q['ari']:.2f}"
              f" · noise kept {q['noise_kept']:.0%}")
        if "rules" in r:
            ru = r["rules"]
            print(f"{'':>6}       instruction rules on demo desktop: precision "
                  f"{ru['precision']:.2f}, recall {ru['recall']:.2f}, replan {ru['replan_ms']:.0f} ms")
    if ARGS.json:
        Path(ARGS.json).write_text(json.dumps(results, indent=2))


ARGS = None

if __name__ == "__main__":
    main()
