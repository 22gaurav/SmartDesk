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
