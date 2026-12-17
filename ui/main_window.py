"""Main window: sidebar navigation, Home dashboard and History."""
from __future__ import annotations

import datetime as dt
import os
import subprocess
import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QPalette, QColor, QGuiApplication
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QFrame, QGridLayout,
                               QHBoxLayout, QHeaderView, QLabel, QListWidget, QListWidgetItem,
                               QMainWindow, QMessageBox, QPushButton, QStackedWidget,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from core.scanner import ItemKind, scan_directory
from integrations.desktop import shell_name
from ui.organization_view import OrganizationView
from ui.settings_view import SettingsView
from ui.workers import Worker

STYLE = """
QWidget#Sidebar { background: palette(alternate-base); border-right: 1px solid palette(mid); }
QListWidget#Nav { background: transparent; border: none; font-size: 13px; outline: 0; }
QListWidget#Nav::item { padding: 8px 12px; margin: 2px 8px; border-radius: 7px; }
QListWidget#Nav::item:selected { background: palette(highlight); color: palette(highlighted-text); }
QLabel#AppName { font-size: 15px; font-weight: 600; padding: 18px 18px 10px 18px; }
QLabel#PageTitle { font-size: 22px; font-weight: 600; }
QLabel#Subtitle { color: palette(placeholder-text); }
QLabel#PathLabel { font-family: Menlo, monospace; color: palette(placeholder-text); }
QFrame#Card { background: palette(base); border: 1px solid palette(mid); border-radius: 12px; }
QLabel#CardValue { font-size: 28px; font-weight: 600; }
QLabel#CardLabel { color: palette(placeholder-text); }
QPushButton#Primary { background: palette(highlight); color: palette(highlighted-text);
                      border: none; border-radius: 6px; padding: 6px 14px; font-weight: 600; }
QPushButton#Primary:disabled { background: palette(mid); }
QLabel#Banner { background: rgba(255, 214, 10, 0.18); border: 1px solid rgba(255, 214, 10, 0.6); border-radius: 8px; padding: 8px; }
QProgressBar { border: none; background: palette(mid); border-radius: 3px; }
QProgressBar::chunk { background: palette(highlight); border-radius: 3px; }
"""


def apply_theme(app: QApplication, theme: str) -> None:
    """Follow the system appearance or force light/dark (Qt 6.8+ colour schemes)."""
    hints = QGuiApplication.styleHints()
    scheme = {"Light": Qt.ColorScheme.Light, "Dark": Qt.ColorScheme.Dark}.get(
        theme, Qt.ColorScheme.Unknown)
    if hasattr(hints, "setColorScheme"):
        hints.setColorScheme(scheme)
    elif theme == "Dark":
        pal = QPalette()
        pal.setColor(QPalette.Window, QColor(30, 30, 32))
        pal.setColor(QPalette.WindowText, Qt.white)
        pal.setColor(QPalette.Base, QColor(40, 40, 43))
        pal.setColor(QPalette.Text, Qt.white)
        pal.setColor(QPalette.Button, QColor(50, 50, 54))
        pal.setColor(QPalette.ButtonText, Qt.white)
        app.setPalette(pal)
    app.setStyleSheet(STYLE)


class Card(QFrame):
    def __init__(self, label: str) -> None:
        super().__init__()
        self.setObjectName("Card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        self.value = QLabel("–")
        self.value.setObjectName("CardValue")
        lbl = QLabel(label)
        lbl.setObjectName("CardLabel")
        lay.addWidget(self.value)
        lay.addWidget(lbl)


class HomeView(QWidget):
    def __init__(self, ctx, navigate) -> None:
        super().__init__()
        self.ctx = ctx
        self.navigate = navigate
        self.worker: Worker | None = None
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 16)
        title = QLabel("Home")
        title.setObjectName("PageTitle")
        root.addWidget(title)
        self.banner = QLabel()
        self.banner.setObjectName("Banner")
        self.banner.setWordWrap(True)
        root.addWidget(self.banner)
        grid = QGridLayout()
        grid.setSpacing(12)
        self.cards = {k: Card(label) for k, label in [
            ("items", "Desktop items"), ("files", "Loose files"), ("folders", "Folders"),
            ("apps", "Apps & shortcuts"), ("last", "Last organization")]}
        for i, card in enumerate(self.cards.values()):
            grid.addWidget(card, 0, i)
        root.addLayout(grid)
        self.scan_note = QLabel()
        self.scan_note.setObjectName("Subtitle")
        root.addWidget(self.scan_note)
        actions = QHBoxLayout()
        for label, page in [("Organize Desktop", 1), ("Organize a Folder…", 2),
                            ("Rearrange Desktop Icons", 3), ("History", 4)]:
            b = QPushButton(label)
            if page == 1:
                b.setObjectName("Primary")
            b.clicked.connect(lambda _=False, p=page: self.navigate(p))
            actions.addWidget(b)
        self.refresh_btn = QPushButton("Refresh Desktop Summary")
        self.refresh_btn.clicked.connect(lambda: self.refresh(scan=True))
        actions.addWidget(self.refresh_btn)
        self.reset_demo = QPushButton("Reset Demo Desktop")
        self.reset_demo.clicked.connect(self._reset_demo)
        actions.addWidget(self.reset_demo)
        actions.addStretch(1)
        root.addLayout(actions)
        tips = QLabel(
            "How it works: SmartDesk AI scans names and a little content, groups related files "
            "with local embeddings, and shows you a preview. Nothing changes until you approve, "
            "and every change can be undone from History.")
        tips.setWordWrap(True)
        tips.setObjectName("Subtitle")
        root.addWidget(tips)
        root.addStretch(1)

    def refresh(self, scan: bool | None = None) -> None:
        self.reset_demo.setVisible(self.ctx.demo)
        if self.ctx.demo:
            self.banner.setText(f"Demo mode: working on a generated sample desktop at "
                                f"{self.ctx.desktop}. Your real Desktop is not touched.")
            self.banner.show()
        else:
            self.banner.hide()
        last = self.ctx.undo.last_undoable("organize")
        self.cards["last"].value.setText(
            dt.datetime.fromtimestamp(last["created"]).strftime("%d %b %H:%M") if last else "Never")
        granted = self.ctx.demo or self.ctx.db.get_setting("desktop_scanned", False)
        if scan is None:
            scan = granted
        if not scan:
            self.scan_note.setText("Press “Refresh Desktop Summary” to count your desktop items"
                                   + (" (macOS will ask for Desktop access the first time)."
                                      if sys.platform == "darwin" else "."))
            return
        desktop = self.ctx.desktop

        def job(progress, cancelled):
            return scan_directory(desktop, sample_folders=False)

        def done(res):
            items = res.items
            self.cards["items"].value.setText(str(len(items)))
            self.cards["files"].value.setText(str(len(res.files())))
            self.cards["folders"].value.setText(str(len(res.folders())))
            self.cards["apps"].value.setText(str(len(res.by_kind(
                ItemKind.APPLICATION, ItemKind.ALIAS, ItemKind.SHORTCUT))))
            if res.errors:
                self.scan_note.setText(
                    "Could not read the Desktop. Allow access in System Settings → Privacy & "
                    "Security → Files and Folders." if sys.platform == "darwin" else
                    "Could not read the Desktop. Check Windows Security → Ransomware protection "
                    "→ Controlled folder access.")
            else:
                self.scan_note.setText(f"Desktop: {desktop}")
                self.ctx.db.set_setting("desktop_scanned", True)

        self.worker = Worker(job, self)
        self.worker.succeeded.connect(done)
        self.worker.start()

    def _reset_demo(self) -> None:
        self.ctx.set_demo(True, reset=True)
        self.refresh(scan=True)


class HistoryView(QWidget):
    def __init__(self, ctx, on_changed) -> None:
        super().__init__()
        self.ctx = ctx
        self.on_changed = on_changed
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 16)
        title = QLabel("History")
        title.setObjectName("PageTitle")
        root.addWidget(title)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["When", "Type", "Location", "Summary", "Status"])
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().hide()
        root.addWidget(self.table, 1)
        row = QHBoxLayout()
        for label, fn in [("Undo Last Organization", self.undo_last),
                          ("Restore Previous Desktop Layout", self.restore_layout),
                          ("Undo Selected", self.undo_selected),
                          ("Show Manifest Files", self.open_manifests),
                          ("Refresh", self.refresh)]:
            b = QPushButton(label)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch(1)
        root.addLayout(row)
        self.ops: list[dict] = []

    def refresh(self) -> None:
        self.ops = self.ctx.undo.history()
        self.table.setRowCount(len(self.ops))
        for r, m in enumerate(self.ops):
            moved = sum(1 for x in m["moves"] if x["status"] == "done")
            summary = m.get("summary") or ""
            if m["kind"] == "organize":
                summary = f"{moved} of {len(m['moves'])} files in new location · {summary}"
            if m.get("finder_settings_changed"):
                summary += f" · {shell_name()} setting changed: " + ", ".join(
                    f"{c['setting']} {c['old']} → {c['new']}" for c in m["finder_settings_changed"])
            values = [dt.datetime.fromtimestamp(m["created"]).strftime("%Y-%m-%d %H:%M"),
                      "Organize" if m["kind"] == "organize" else "Layout",
                      m["target"], summary, m["status"].replace("_", " ")]
            for c, v in enumerate(values):
                self.table.setItem(r, c, QTableWidgetItem(v))
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)

    def _restore_icons(self, positions: dict) -> dict:
        return self.ctx.finder.set_positions({k: tuple(v) for k, v in positions.items()})

    def _undo(self, manifest: dict | None) -> None:
        if manifest is None:
            QMessageBox.information(self, "Undo", "Nothing to undo.")
            return
        if manifest["status"] in ("undone", "rolled_back"):
            QMessageBox.information(self, "Undo", "This operation was already reversed.")
            return
        moves = sum(1 for x in manifest["moves"] if x["status"] == "done")
        icons = len((manifest.get("icons") or {}).get("original") or {})
        text = f"Move {moves} file(s) back"
        if icons:
            text += f" and restore {icons} icon position(s)"
        if QMessageBox.question(self, "Undo?", text + "?\n\nFiles that changed or were "
                                "replaced since then are left untouched.") != QMessageBox.Yes:
            return
        try:
            report = self.ctx.undo.undo(manifest["id"], restore_icons=self._restore_icons)
        except Exception as exc:
            QMessageBox.critical(self, "Undo failed", str(exc))
            return
        msg = f"Restored {report['restored']} file(s); removed {report['dirs_removed']} empty folder(s)."
        if report["skipped"]:
            msg += "\n\nLeft untouched:\n" + "\n".join(f"• {p}: {why}" for p, why in report["skipped"][:10])
        if isinstance(report.get("icons"), dict) and report["icons"].get("error"):
            msg += f"\n\nIcon positions could not be restored: {report['icons']['error']}"
        QMessageBox.information(self, "Undo", msg)
        self.on_changed()

    def undo_last(self) -> None:
        self._undo(self.ctx.undo.last_undoable("organize"))

    def restore_layout(self) -> None:
        for m in self.ops or self.ctx.undo.history():
            icons = m.get("icons") or {}
            if icons.get("status") in ("applied", "partial") and m["status"] not in ("undone",):
                if m["kind"] == "organize":
                    QMessageBox.information(self, "Restore layout",
                                            "The latest layout change was part of an organization. "
                                            "Use Undo Last Organization to reverse both.")
                    return
                self._undo(m)
                return
        QMessageBox.information(self, "Restore layout", "No desktop layout to restore.")

    def undo_selected(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if rows:
            self._undo(self.ops[rows[0].row()])

    def open_manifests(self) -> None:
        path = str(self.ctx.undo.manifest_dir)
        if sys.platform == "darwin":
            subprocess.run(["open", path])
        elif sys.platform == "win32":
            os.startfile(path)  # noqa: S606 - opens our own folder in Explorer
        else:
            QMessageBox.information(self, "Manifests", path)


class MainWindow(QMainWindow):
    PAGES = ["Home", "Organize Desktop", "Organize Folder", "Rearrange Desktop", "History", "Settings"]

    def __init__(self, ctx) -> None:
        super().__init__()
        self.ctx = ctx
        self.setWindowTitle("SmartDesk AI")
        self.resize(1180, 760)
        self.setMinimumSize(980, 620)
        central = QWidget()
        lay = QHBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        side = QWidget()
        side.setObjectName("Sidebar")
        side.setFixedWidth(210)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 0, 12)
        name = QLabel("SmartDesk AI")
        name.setObjectName("AppName")
        sl.addWidget(name)
        self.nav = QListWidget()
        self.nav.setObjectName("Nav")
        for p in self.PAGES:
            self.nav.addItem(QListWidgetItem(p))
        sl.addWidget(self.nav, 1)
        self.mode_label = QLabel()
        self.mode_label.setObjectName("Subtitle")
        self.mode_label.setContentsMargins(18, 0, 12, 0)
        sl.addWidget(self.mode_label)
        lay.addWidget(side)
        self.stack = QStackedWidget()
        lay.addWidget(self.stack, 1)
        self.setCentralWidget(central)

        self.home = HomeView(ctx, self.navigate)
        self.desktop_view = OrganizationView(ctx, "desktop", self.history_changed)
        self.folder_view = OrganizationView(ctx, "folder", self.history_changed)
        self.rearrange_view = OrganizationView(ctx, "rearrange", self.history_changed)
        self.history = HistoryView(ctx, self.history_changed)
        self.settings = SettingsView(ctx, on_theme=self.set_theme, on_demo=self.set_demo)
        for w in (self.home, self.desktop_view, self.folder_view, self.rearrange_view,
                  self.history, self.settings):
            self.stack.addWidget(w)
        self.nav.currentRowChanged.connect(self._page_changed)
        self.nav.setCurrentRow(0)
        self._update_mode_label()

    def navigate(self, index: int) -> None:
        self.nav.setCurrentRow(index)

    def _page_changed(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        widget = self.stack.widget(index)
        if widget is self.home:
            self.home.refresh()
        elif widget is self.history:
            self.history.refresh()
        elif isinstance(widget, OrganizationView):
            widget.refresh_target()

    def history_changed(self) -> None:
        self.history.refresh()
        self.home.refresh()

    def set_theme(self, theme: str) -> None:
        apply_theme(QApplication.instance(), theme)

    def set_demo(self, demo: bool) -> None:
        self.ctx.set_demo(demo)
        for v in (self.desktop_view, self.rearrange_view):
            v._reset()
        self._update_mode_label()
        self.home.refresh()

    def _update_mode_label(self) -> None:
        self.mode_label.setText("Demo mode" if self.ctx.demo else "")

    def closeEvent(self, event) -> None:
        for v in (self.desktop_view, self.folder_view, self.rearrange_view):
            if v.worker and v.worker.isRunning():
                v.worker.cancel()
                v.worker.wait(3000)
        self.ctx.settings.save(self.ctx.db)
        super().closeEvent(event)
