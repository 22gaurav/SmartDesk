"""Headless GUI smoke test on the demo desktop (offscreen Qt, mocked Finder).

Drives: analyze -> edit proposal -> layout preview -> apply -> undo.
"""
import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def wait_worker(app, view, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if view.worker is None or (view.worker.isFinished() and not view.worker.isRunning()):
            app.processEvents()
            return
        time.sleep(0.02)
    raise TimeoutError("worker did not finish")


def test_full_flow(app, data_dir, monkeypatch, tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QMessageBox

    from ui.context import AppContext
    from ui.main_window import MainWindow

    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    ctx = AppContext.create(demo=True)
    win = MainWindow(ctx)
    win.show()
    view = win.desktop_view
    win.navigate(1)
    before = sorted(p.name for p in ctx.desktop.iterdir())
    view.analyze()
    wait_worker(app, view)
    assert view.result is not None and view.result.groups
    assert view.tree.group_items()
    # Rename the first group, exclude one file, then preview the layout.
    first = view.tree.group_items()[0]
    first.setText(0, "Renamed Group")
    first.child(0).setCheckState(0, Qt.Unchecked)
    assert sorted(p.name for p in ctx.desktop.iterdir()) == before   # still read-only
    assert view.plan.file_count > 0
    assert view.layout_result is not None and view.layout_result.positions
    if os.environ.get("SMARTDESK_SCREENSHOTS"):
        view.tabs.setCurrentIndex(0)
        app.processEvents()
        win.grab().save(os.path.join(os.environ["SMARTDESK_SCREENSHOTS"], "organize_files.png"))
        view.tabs.setCurrentIndex(1)
        app.processEvents()
        win.grab().save(os.path.join(os.environ["SMARTDESK_SCREENSHOTS"], "organize_layout.png"))
    monkeypatch.setattr(view, "_confirm", lambda *a: True)
    moved_names = {m.src.name for m in view.plan.moves}
    view.apply()
    wait_worker(app, view)
    after = {p.name for p in ctx.desktop.iterdir()}
    assert "Renamed Group" in after
    assert not (moved_names & after)
    hist = ctx.undo.history()
    assert hist and hist[0]["status"] == "completed"
    assert hist[0]["icons"].get("status") in ("applied", "partial")
    win.navigate(4)
    if os.environ.get("SMARTDESK_SCREENSHOTS"):
        app.processEvents()
        win.grab().save(os.path.join(os.environ["SMARTDESK_SCREENSHOTS"], "history.png"))
    win.history.undo_last()
    assert sorted(p.name for p in ctx.desktop.iterdir()) == before
    win.close()


def test_rearrange_only_mode_moves_no_files(app, data_dir, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from ui.context import AppContext
    from ui.main_window import MainWindow

    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: QMessageBox.Ok)
    ctx = AppContext.create(demo=True)
    win = MainWindow(ctx)
    view = win.rearrange_view
    before = sorted(p.name for p in ctx.desktop.iterdir())
    view.analyze()
    wait_worker(app, view)
    view.style_box.setCurrentText("Category")
    assert view.layout_result.regions
    if os.environ.get("SMARTDESK_SCREENSHOTS"):
        win.navigate(3)
        app.processEvents()
        win.grab().save(os.path.join(os.environ["SMARTDESK_SCREENSHOTS"], "rearrange.png"))
    monkeypatch.setattr(view, "_confirm", lambda *a: True)
    view.apply()
    wait_worker(app, view)
    assert sorted(p.name for p in ctx.desktop.iterdir()) == before
    m = ctx.undo.history()[0]
    assert m["kind"] == "layout" and m["status"] == "completed"
    win.close()


def test_instruction_flow_apply_and_undo(app, data_dir, monkeypatch):
    """Type instructions, check the preview follows them, apply, then undo everything."""
    from PySide6.QtWidgets import QMessageBox

    from ui.context import AppContext
    from ui.main_window import MainWindow

    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    ctx = AppContext.create(demo=True)
    ctx.settings.llm_backend = "Off"            # the built-in parser handles these phrasings
    win = MainWindow(ctx)
    win.show()
    view = win.desktop_view
    win.navigate(1)
    before = sorted(p.name for p in ctx.desktop.iterdir())
    view.analyze()
    wait_worker(app, view)
    for text in ["Create one folder containing all the applications I made, another for all "
                 "my receipts, and another for all document images",
                 "Keep screenshots outside all folders", "Organize receipts by year",
                 "Do not move Python files", "Rename Applications to My Apps"]:
        view.instruction.setText(text)
        view.apply_instruction()
        wait_worker(app, view)
    assert view.rules_list.count() >= 6
    groups = {g.name: {p.name for p in g.files} for g in view.result.groups}
    assert "weather_app" in groups["My Apps"] and "expense_tracker" in groups["My Apps"]
    assert "WeatherApp-Setup-1.2.exe" in groups["My Apps"]
    receipts = {n for name, files in groups.items() if name.startswith("Receipts/") for n in files}
    assert {"invoice_march.pdf", "receipt_cafe_2024-03-02.jpg"} <= receipts
    assert "scan_passport_page.png" in groups["Document Images"]
    placed = {n for files in groups.values() for n in files}
    assert not any(n.startswith("Screenshot") or n.endswith(".py") for n in placed)
    assert sorted(p.name for p in ctx.desktop.iterdir()) == before      # preview only
    monkeypatch.setattr(view, "_confirm", lambda *a: True)
    view.apply()
    wait_worker(app, view)
    root = ctx.desktop
    assert (root / "My Apps" / "weather_app" / "package.json").exists()   # folder moved intact
    assert any((root / "Receipts").glob("*/invoice_march.pdf"))
    assert (root / "attention.py").exists()
    op = ctx.undo.last_undoable()
    report = ctx.undo.undo(op["id"])
    assert not report["skipped"]
    assert sorted(p.name for p in root.iterdir()) == before
