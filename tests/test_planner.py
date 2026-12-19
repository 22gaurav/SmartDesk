"""Hybrid planner: user rules first, embedding clusters for the rest, plan edits last."""
from pathlib import Path

import numpy as np
import pytest

from core.analyzer import Analyzer
from core.instructions import parse_instruction
from core.organizer import build_plan, execute_plan
from core.settings import Settings


def make_rich(root: Path):
    from core.demo import create_demo_desktop

    return create_demo_desktop(root / "demo" / "Desktop")


def run(an, res, *texts):
    ops = []
    for t in texts:
        ops += parse_instruction(t, len(ops)).operations
    an.replan(res, ops)
    return {g.name: {p.name for p in g.files} for g in res.groups}


@pytest.fixture
def analyzed(tmp_path, db):
    root = make_rich(tmp_path)
    s = Settings()
    s.llm_backend = "Off"
    an = Analyzer(db, s)
    return root, an, an.analyze(root, smart=True)


def test_user_groups_come_first_then_auto_clusters(analyzed):
    root, an, res = analyzed
    groups = run(an, res, "create one folder containing all the applications I made, another "
                          "for all my receipts, and another for all document images")
    assert {"weather_app", "expense_tracker", "WeatherApp-Setup-1.2.exe"} <= groups["Applications"]
    assert {"invoice_march.pdf", "electricity_bill_april.pdf",
            "receipt_cafe_2024-03-02.jpg"} <= groups["Receipts"]
    assert groups["Document Images"] == {"scan_passport_page.png"}
    # Rule groups are listed before automatic ones, and auto groups never hold folders.
    origins = [g.origin for g in res.groups]
    assert origins == sorted(origins, key=lambda o: o != "rule")
    for g in res.groups:
        if g.origin == "auto":
            assert all(p.is_file() for p in g.files)
    # Unrelated files are not swept into requested folders.
    assert "grocery_list.txt" not in groups["Receipts"]
    assert "Projects" not in groups["Applications"]           # ordinary folder, not a project


def test_latest_instruction_wins(analyzed):
    _, an, res = analyzed
    groups = run(an, res, "put python files in Scripts", "do not move python files")
    assert "Scripts" not in groups
    groups = run(an, res, "do not move python files", "put python files in Scripts")
    assert groups["Scripts"] == {"attention.py", "train_model.py", "transformer.py"}


def test_plan_edits(analyzed):
    _, an, res = analyzed
    groups = run(an, res, "group my receipts together", "Organize receipts by year",
                 "keep screenshots outside all folders")
    years = {n for n in groups if n.startswith("Receipts/")}
    assert years and "Receipts" not in groups
    assert "receipt_cafe_2024-03-02.jpg" in groups["Receipts/2024"]   # year from the name
    assert not any(n.startswith("Screenshot") for f in groups.values() for n in f)
    excluded = [k for k, v in res.excluded.items() if "Screenshot" in k]
    assert len(excluded) == 3
    auto = [g.name for g in res.groups if g.origin == "auto"]
    first = auto[0]
    groups = run(an, res, f"Rename {first} to Renamed Stuff")
    assert "Renamed Stuff" in groups and first not in groups
    a, b = auto[0], auto[1]
    groups = run(an, res, f"Merge {a} and {b} into Merged")
    assert "Merged" in groups and a not in groups and b not in groups


def test_personal_vs_office_split(analyzed):
    _, an, res = analyzed
    groups = run(an, res, "Separate personal and office documents")
    assert "meeting_minutes_q3_review.docx" in groups.get("Office Documents", set())
    assert "hotel_booking_goa.pdf" in groups.get("Personal Documents", set())


def test_nested_plan_executes_and_undoes(analyzed, undo):
    root, an, res = analyzed
    run(an, res, "create one folder for the applications I made, another for receipts",
        "organize receipts by year")
    before = sorted(p.name for p in root.iterdir())
    plan = build_plan(root, res.groups, res.fingerprints)
    assert not plan.problems, plan.problems
    assert any(d.parent.name == "Receipts" for d in plan.new_dirs)
    out = execute_plan(plan, undo)
    assert not out.failed and out.moved == plan.file_count
    assert (root / "Applications" / "weather_app" / "package.json").exists()
    rep = undo.undo(out.manifest_id)
    assert not rep["skipped"] and sorted(p.name for p in root.iterdir()) == before


def test_rule_folder_reuses_existing_folder(tmp_path, db):
    for n in ["invoice_jan.pdf", "invoice_feb.pdf", "notes.txt"]:
        (tmp_path / n).write_text("invoice amount due" if "invoice" in n else "x")
    (tmp_path / "Bills").mkdir()
    (tmp_path / "Bills" / "old.pdf").write_text("x")
    s = Settings()
    s.llm_backend = "Off"
    an = Analyzer(db, s)
    res = an.analyze(tmp_path, smart=True,
                     operations=parse_instruction("put invoices in Bills").operations)
    g = [g for g in res.groups if g.name == "Bills"][0]
    assert g.use_existing and g.existing_match == tmp_path / "Bills"
    plan = build_plan(tmp_path, res.groups, res.fingerprints)
    assert not plan.new_dirs and {m.dst.parent for m in plan.moves} == {tmp_path / "Bills"}


def test_ambiguous_files_go_to_the_llm_once(analyzed):
    from core.planner import Planner

    _, an, res = analyzed
    calls = []

    def decider(question, items, options):
        calls.append((question, [i["name"] for i in items], options))
        return {i["id"]: "Document Images" for i in items}

    ops = parse_instruction("one folder for receipts, another for document images").operations
    out = Planner(res.corpus, res.params, decider=decider).plan(ops)
    assert len(calls) == 1                         # one batched question
    assert "receipt_cafe_2024-03-02.jpg" in calls[0][1]
    groups = {g.name: {p.name for p in g.files} for g in out.groups}
    assert "receipt_cafe_2024-03-02.jpg" in groups["Document Images"]
    assert out.llm_decisions >= 1


def test_near_duplicate_images_grouped(tmp_path, db):
    from PIL import Image

    rng = np.random.default_rng(1)
    base = (rng.random((120, 160, 3)) * 255).astype(np.uint8)
    Image.fromarray(base).save(tmp_path / "a.png")
    Image.fromarray(base).resize((80, 60)).save(tmp_path / "zz_copy.png")
    Image.fromarray(255 - base[::-1]).save(tmp_path / "different.png")
    s = Settings()
    s.llm_backend = "Off"
    res = Analyzer(db, s).analyze(tmp_path, smart=True)
    groups = [{p.name for p in g.files} for g in res.groups]
    assert any({"a.png", "zz_copy.png"} <= g for g in groups)


def test_incremental_cache_only_embeds_changed_files(tmp_path, db, topic_embedder):
    for i in range(6):
        (tmp_path / f"invoice_{i}.txt").write_text("invoice")
    an = Analyzer(db, Settings(), embedder_factory=lambda m: topic_embedder)
    r1 = an.analyze(tmp_path, smart=True)
    assert r1.timings["embedded_new"] == 6
    (tmp_path / "resume_new.txt").write_text("resume")
    r2 = an.analyze(tmp_path, smart=True)
    assert r2.timings["embedded_new"] == 1


def test_keep_in_place_wins_within_one_instruction(analyzed):
    _, an, res = analyzed
    groups = run(an, res, "put python files in Scripts and don't move python files")
    assert "Scripts" not in groups
    assert all(not k.endswith(".py") or k in res.excluded for k in res.excluded)
    assert sum(1 for k in res.excluded if k.endswith(".py")) == 3


def test_list_of_one_folder_each_sentence(analyzed):
    """A real user's phrasing: items 'in one folder', '… in another folder'."""
    _, an, res = analyzed
    groups = run(an, res, "I want all the coding things in this directory to be in 1 folder, my "
                          "images in one folder, document images in another folder, and my job "
                          "things in another folder")
    assert {"Code", "Images", "Document Images"} <= set(groups)
    assert {"receipt_cafe_2024-03-02.jpg", "scan_passport_page.png"} <= groups["Document Images"]
    assert not groups["Images"] & groups["Document Images"]
    assert any(n.endswith(".py") for n in groups["Code"])
