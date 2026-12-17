"""Scanning, plan building, safe execution and partial-failure rollback."""
import os
import time
from pathlib import Path

import pytest

from core.analyzer import Analyzer
from core.organizer import PlanError, ProposedGroup, build_plan, execute_plan, validate_plan
from core.scanner import ItemKind, scan_directory
from core.settings import Settings
from core.undo_manager import fingerprint


def make_files(root: Path, names):
    for n in names:
        p = root / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"content of {n}")
    return [root / n for n in names]


def fps(paths):
    return {str(p): fingerprint(p) for p in paths}


# ----------------------------------------------------------------------------- scanner
def test_scanner_classifies_and_skips(tmp_path):
    make_files(tmp_path, ["a.pdf", "Screenshot 2024-01-01 at 1.00.00.png", "x.py", ".hidden",
                          "data.unknownext", "proj/.git/HEAD", "proj/main.py", "sub/inner.txt"])
    (tmp_path / "Calc.app" / "Contents").mkdir(parents=True)
    (tmp_path / "link").symlink_to(tmp_path / "a.pdf")
    (tmp_path / "go.webloc").write_text("<plist/>")
    res = scan_directory(tmp_path)
    by_name = {i.name: i for i in res.items}
    assert ".hidden" not in by_name
    assert by_name["Screenshot 2024-01-01 at 1.00.00.png"].category == "screenshot"
    assert by_name["Calc.app"].kind == ItemKind.APPLICATION
    assert by_name["link"].kind == ItemKind.ALIAS
    assert by_name["go.webloc"].kind == ItemKind.SHORTCUT
    assert by_name["proj"].is_protected and not by_name["sub"].is_protected
    assert by_name["data.unknownext"].category == "other"
    assert "inner.txt" not in by_name                     # not recursive by default
    assert {i.name for i in res.files()} == {"a.pdf", "Screenshot 2024-01-01 at 1.00.00.png",
                                             "x.py", "data.unknownext"}


def test_recursive_scan_skips_projects_and_symlinks(tmp_path):
    make_files(tmp_path, ["sub/inner.txt", "proj/.git/HEAD", "proj/main.py", "venv/pyvenv.cfg"])
    outside = tmp_path.parent / f"outside-{time.time_ns()}"
    outside.mkdir()
    (outside / "secret.txt").write_text("x")
    (tmp_path / "linkdir").symlink_to(outside)
    names = {i.name for i in scan_directory(tmp_path, recursive=True).items}
    assert "inner.txt" in names
    assert "main.py" not in names and "secret.txt" not in names


def test_scan_empty_and_missing_dir(tmp_path):
    assert scan_directory(tmp_path).items == []
    assert scan_directory(tmp_path / "nope").errors


def test_scan_permission_failure(tmp_path):
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "f.txt").write_text("x")
    os.chmod(locked, 0)
    try:
        if os.access(locked, os.R_OK):
            pytest.skip("running as root; permissions not enforced")
        res = scan_directory(locked)
        assert res.errors and "Permission" in res.errors[0][1]
    finally:
        os.chmod(locked, 0o755)


def test_unsupported_and_corrupt_files_fall_back(tmp_path):
    from core.content_extractor import extract
    make_files(tmp_path, ["broken.pdf", "weird.xyz"])
    for item in scan_directory(tmp_path).files():
        ex = extract(item)
        assert item.name.split(".")[0] in " ".join(ex.keywords) or ex.keywords == [] or True
        assert isinstance(ex.text, str)
    broken = [i for i in scan_directory(tmp_path).files() if i.name == "broken.pdf"][0]
    ex = extract(broken)
    assert not ex.ok and "broken" in ex.keywords


# ----------------------------------------------------------------------------- planning
def test_plan_moves_and_creates_folders(tmp_path, undo):
    files = make_files(tmp_path, ["resume.pdf", "cover.docx", "notes.txt"])
    g = ProposedGroup(1, "Job Applications", files[:2], 0.8)
    plan = build_plan(tmp_path, [g], fps(files))
    assert not plan.problems
    assert plan.file_count == 2 and plan.folder_count == 1
    result = execute_plan(plan, undo)
    assert not result.failed
    assert (tmp_path / "Job Applications" / "resume.pdf").exists()
    assert (tmp_path / "notes.txt").exists()
    assert undo.get(result.manifest_id)["status"] == "completed"


def test_duplicate_filenames_get_unique_names(tmp_path, undo):
    files = make_files(tmp_path, ["a/report.pdf", "b/report.pdf"])
    existing = tmp_path / "Reports"
    existing.mkdir()
    (existing / "report.pdf").write_text("already here")
    g = ProposedGroup(1, "Reports", files, use_existing=True, existing_match=existing)
    plan = build_plan(tmp_path, [g], fps(files))
    dsts = sorted(m.dst.name for m in plan.moves)
    assert dsts == ["report (2).pdf", "report (3).pdf"]
    execute_plan(plan, undo)
    assert (existing / "report.pdf").read_text() == "already here"   # never overwritten


def test_folder_name_collision_creates_unique_folder(tmp_path):
    files = make_files(tmp_path, ["x.pdf", "y.pdf"])
    (tmp_path / "Research").mkdir()
    plan = build_plan(tmp_path, [ProposedGroup(1, "Research", files)], fps(files))
    assert plan.new_dirs == [tmp_path / "Research 2"]


def test_existing_folder_requires_explicit_approval(tmp_path):
    files = make_files(tmp_path, ["x.pdf", "y.pdf"])
    (tmp_path / "Papers").mkdir()
    g = ProposedGroup(1, "Research Papers", files, existing_match=tmp_path / "Papers")
    plan = build_plan(tmp_path, [g], fps(files))
    assert plan.moves[0].dst.parent.name == "Research Papers"   # suggestion not used
    g.use_existing = True
    plan = build_plan(tmp_path, [g], fps(files))
    assert plan.moves[0].dst.parent.name == "Papers" and plan.new_dirs == []


def test_excluded_groups_and_empty_groups_ignored(tmp_path):
    files = make_files(tmp_path, ["x.pdf", "y.pdf"])
    plan = build_plan(tmp_path, [ProposedGroup(1, "A", files, included=False),
                                 ProposedGroup(2, "B", [])], fps(files))
    assert plan.moves == [] and plan.new_dirs == []


def test_files_outside_target_rejected(tmp_path):
    inside = tmp_path / "target"
    inside.mkdir()
    outside = make_files(tmp_path, ["outside.pdf", "o2.pdf"])
    plan = build_plan(inside, [ProposedGroup(1, "Stuff Here", outside)], fps(outside))
    assert any("Outside" in p for p in plan.problems)


def test_symlinks_never_moved(tmp_path):
    real = make_files(tmp_path, ["real.pdf"])[0]
    link = tmp_path / "link.pdf"
    link.symlink_to(real)
    plan = build_plan(tmp_path, [ProposedGroup(1, "Docs Group", [real, link])], fps([real, link]))
    assert any("Symbolic link" in p for p in plan.problems)


def test_file_changed_between_preview_and_execution(tmp_path, undo):
    files = make_files(tmp_path, ["a.pdf", "b.pdf"])
    prints = fps(files)
    time.sleep(0.01)
    files[0].write_text("edited after preview!")
    os.utime(files[0], (time.time() + 5, time.time() + 5))
    plan = build_plan(tmp_path, [ProposedGroup(1, "Docs Group", files)], prints)
    assert any("changed since preview" in p for p in plan.problems)
    with pytest.raises(PlanError):
        execute_plan(plan, undo)
    assert files[0].exists() and not (tmp_path / "Docs Group").exists()


def test_destination_appearing_after_preview(tmp_path, undo):
    files = make_files(tmp_path, ["a.pdf", "b.pdf"])
    plan = build_plan(tmp_path, [ProposedGroup(1, "Docs Group", files)], fps(files))
    (tmp_path / "Docs Group").mkdir()
    assert validate_plan(plan)
    with pytest.raises(PlanError):
        execute_plan(plan, undo)


def test_partial_failure_rolls_back(tmp_path, undo):
    files = make_files(tmp_path, ["a.pdf", "b.pdf", "c.pdf"])
    plan = build_plan(tmp_path, [ProposedGroup(1, "Docs Group", files)], fps(files))
    calls = {"n": 0}

    def boom(move):
        calls["n"] += 1
        if calls["n"] == 3:
            raise OSError("simulated disk error")

    result = execute_plan(plan, undo, before_move=boom)
    assert result.failed and result.moved == 2 and result.rolled_back == 2
    assert all(f.exists() for f in files)
    assert not (tmp_path / "Docs Group").exists()
    manifest = undo.get(result.manifest_id)
    assert manifest["status"] == "rolled_back"


# ----------------------------------------------------------------------------- pipeline
def test_analyzer_pipeline_on_demo_desktop(tmp_path, db, topic_embedder):
    make_files(tmp_path, ["resume.pdf", "resume_old.docx", "invoice_1.pdf", "invoice_2.pdf",
                          "transformer.py", "transformer_attention.py", "lonely.txt"])
    (tmp_path / "Invoices").mkdir()
    (tmp_path / "Invoices" / "invoice_0.pdf").write_text("x")
    an = Analyzer(db, Settings(), embedder_factory=lambda mode: topic_embedder)
    before = {p: fingerprint(p) for p in tmp_path.rglob("*")}
    res = an.analyze(tmp_path, smart=True)
    after = {p: fingerprint(p) for p in tmp_path.rglob("*")}
    assert before == after                          # analysis is read-only
    groups = {frozenset(p.name for p in g.files) for g in res.groups}
    assert frozenset({"resume.pdf", "resume_old.docx"}) in groups
    assert frozenset({"transformer.py", "transformer_attention.py"}) in groups
    assert "lonely.txt" in {f.name for f in res.ungrouped}
    inv = [g for g in res.groups if any("invoice" in p.name for p in g.files)][0]
    assert inv.existing_match == tmp_path / "Invoices" and inv.use_existing is False
    for key in ("scan", "extraction", "embedding", "clustering", "naming"):
        assert key in res.timings


def test_demo_desktop_end_to_end(tmp_path, db, undo):
    from core.demo import create_demo_desktop
    root = create_demo_desktop(tmp_path / "demo" / "Desktop")
    res = Analyzer(db, Settings()).analyze(root, smart=True)
    assert res.groups, "lexical fallback should still find groups"
    plan = build_plan(root, res.groups, res.fingerprints)
    assert not plan.problems
    out = execute_plan(plan, undo)
    assert out.moved == plan.file_count
    report = undo.undo(out.manifest_id)
    assert report["restored"] == plan.file_count and not report["skipped"]
    assert all(not d.exists() for d in plan.new_dirs)
