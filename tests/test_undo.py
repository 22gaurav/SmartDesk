"""Undo safety: never overwrite, only remove empty folders we created."""
from pathlib import Path

from core.organizer import ProposedGroup, build_plan, execute_plan
from core.undo_manager import fingerprint, safe_rename


def setup_and_run(tmp_path, undo, names=("a.pdf", "b.pdf")):
    files = []
    for n in names:
        p = tmp_path / n
        p.write_text(n)
        files.append(p)
    plan = build_plan(tmp_path, [ProposedGroup(1, "Group Folder", files)],
                      {str(p): fingerprint(p) for p in files})
    result = execute_plan(plan, undo)
    assert not result.failed
    return files, result


def test_undo_restores_files_and_removes_folder(tmp_path, undo):
    files, result = setup_and_run(tmp_path, undo)
    report = undo.undo(result.manifest_id)
    assert report["restored"] == 2 and report["dirs_removed"] == 1
    assert all(f.exists() for f in files)
    assert not (tmp_path / "Group Folder").exists()
    assert undo.get(result.manifest_id)["status"] == "undone"


def test_undo_never_overwrites_new_file_at_original_path(tmp_path, undo):
    files, result = setup_and_run(tmp_path, undo)
    files[0].write_text("a brand new file the user created")
    report = undo.undo(result.manifest_id)
    assert files[0].read_text() == "a brand new file the user created"
    assert (tmp_path / "Group Folder" / "a.pdf").exists()
    assert report["restored"] == 1 and len(report["skipped"]) == 1
    assert (tmp_path / "Group Folder").exists()        # not empty -> kept
    assert undo.get(result.manifest_id)["status"] == "partially_undone"


def test_undo_skips_files_modified_after_move(tmp_path, undo):
    files, result = setup_and_run(tmp_path, undo)
    moved = tmp_path / "Group Folder" / "b.pdf"
    moved.write_text("edited later, much longer content than before")
    report = undo.undo(result.manifest_id)
    assert moved.exists() and not files[1].exists()
    assert any("changed" in r for _, r in report["skipped"])


def test_undo_keeps_folder_with_user_files(tmp_path, undo):
    files, result = setup_and_run(tmp_path, undo)
    (tmp_path / "Group Folder" / "user_added.txt").write_text("mine")
    undo.undo(result.manifest_id)
    assert (tmp_path / "Group Folder" / "user_added.txt").exists()


def test_history_and_manifest_files(tmp_path, undo):
    _, result = setup_and_run(tmp_path, undo)
    hist = undo.history()
    assert hist[0]["id"] == result.manifest_id
    assert (undo.manifest_dir / f"{result.manifest_id}.json").exists()
    m = hist[0]
    for key in ("id", "created", "moves", "created_dirs", "icons", "finder_settings_changed", "status"):
        assert key in m
    assert all(mv["status"] == "done" for mv in m["moves"])
    assert undo.last_undoable()["id"] == result.manifest_id


def test_safe_rename_refuses_overwrite(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_text("a")
    b.write_text("b")
    try:
        safe_rename(a, b)
        assert False, "should refuse"
    except OSError:
        pass
    assert b.read_text() == "b" and a.exists()


def test_layout_undo_restores_icon_positions(tmp_path, undo):
    from core.layout_engine import apply_layout
    from integrations.macos_finder import MockFinder

    for n in ("one.txt", "two.txt"):
        (tmp_path / n).write_text(n)
    finder = MockFinder(tmp_path)
    original = finder.read_positions()
    rep = apply_layout(finder, {"one.txt": (100, 100), "two.txt": (300, 100)}, undo)
    assert finder.read_positions()["one.txt"] == (100, 100)
    undo.undo(rep["manifest_id"], restore_icons=lambda pos: finder.set_positions(
        {k: tuple(v) for k, v in pos.items()}))
    assert finder.read_positions() == original
