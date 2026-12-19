"""Analysis, interactive preview and approval for all three modes.

mode = "desktop"   – Mode A: organize the desktop (files + icon layout)
mode = "folder"    – Mode B: organize a user-selected folder (files only)
mode = "rearrange" – Mode C: rearrange desktop icons only (no file changes)

Nothing on disk or on the desktop changes until the user presses
"Apply Changes…" and confirms the final dialog.
"""
from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QFileInfo, Qt
from PySide6.QtGui import QColor, QBrush
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFileDialog,
                               QFileIconProvider, QHBoxLayout, QHeaderView, QInputDialog,
                               QLabel, QLineEdit, QListWidget, QListWidgetItem, QMenu,
                               QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
                               QSplitter, QTabWidget, QTreeWidget, QTreeWidgetItem, QVBoxLayout,
                               QWidget, QDialog, QDialogButtonBox)

import dataclasses

from core.analyzer import AnalysisResult, layout_group_for
from core.folder_namer import validate_name
from core.instructions import Operation, parse_instruction
from core.layout_engine import (LayoutItem, LayoutResult, ScreenInfo, apply_layout,
                                compute_layout, desktop_extras, finder_blockers)
from core.organizer import Plan, PlanError, ProposedGroup, build_plan, execute_plan
from core.scanner import ItemKind, is_protected_dir
from core.settings import AGGRESSIVENESS, LAYOUT_STYLES
from integrations.macos_finder import FinderPermissionError
from ui.desktop_preview import DesktopPreview
from ui.workers import Worker

log = logging.getLogger(__name__)

KIND, DATA = Qt.UserRole, Qt.UserRole + 1
FORBIDDEN_ROOTS = [Path("/"), Path("/Applications"), Path("/System"), Path("/Library"),
                   Path("/usr"), Path("/bin"), Path("/private")]
ICONS = QFileIconProvider


def confidence_text(value: float) -> str:
    bars = max(1, min(5, round(value * 5)))
    return f"{'▮' * bars}{'▯' * (5 - bars)}  {value:.2f}"


# ============================================================================= tree
class ProposalTree(QTreeWidget):
    """Editable proposed groups. Files can be dragged between groups."""

    def __init__(self, on_change, parent=None) -> None:
        super().__init__(parent)
        self.on_change = on_change
        self.setColumnCount(3)
        self.setHeaderLabels(["Proposed folders", "Similarity", "Destination"])
        self.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self.header().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.header().setSectionResizeMode(2, QHeaderView.Interactive)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setDragDropMode(QAbstractItemView.InternalMove)
        self.setDefaultDropAction(Qt.MoveAction)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._context_menu)
        self.itemChanged.connect(self._item_changed)
        self.meta: dict[int, ProposedGroup] = {}
        self.ungrouped_item: QTreeWidgetItem | None = None
        self._next_gid = 1000
        self._icons = QFileIconProvider()

    # ------------------------------------------------------------------ load
    def load(self, result: AnalysisResult) -> None:
        self.blockSignals(True)
        self.clear()
        self.meta = {}
        self.ungrouped_item = None              # cleared above; groups go before it
        for g in result.groups:
            self._add_group(g)
        self.ungrouped_item = QTreeWidgetItem(["Ungrouped (stay where they are)", "", ""])
        self.ungrouped_item.setData(0, KIND, "ungrouped")
        self.ungrouped_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsDropEnabled)
        self.ungrouped_item.setForeground(0, QBrush(QColor("#8E8E93")))
        self.addTopLevelItem(self.ungrouped_item)
        for f in result.ungrouped:
            child = self._add_file(self.ungrouped_item, f.path)
            why = result.excluded.get(str(f.path))
            if why:
                child.setToolTip(0, why[:1].upper() + why[1:])
                child.setForeground(0, QBrush(QColor("#8E8E93")))
        for g_item in self.group_items():
            for i in range(g_item.childCount()):
                c = g_item.child(i)
                why = result.reasons.get(c.data(0, DATA))
                if why:
                    c.setToolTip(0, why)
        self.expandAll()
        self.blockSignals(False)

    def _add_group(self, g: ProposedGroup) -> QTreeWidgetItem:
        self.meta[g.gid] = g
        label = ("your rule" if g.origin == "rule" else
                 confidence_text(g.confidence) if g.confidence else "manual")
        item = QTreeWidgetItem([g.name, label, ""])
        item.setData(0, KIND, "group")
        item.setData(0, DATA, g.gid)
        item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsEditable |
                      Qt.ItemIsUserCheckable | Qt.ItemIsDropEnabled)
        item.setCheckState(0, Qt.Checked if g.included else Qt.Unchecked)
        item.setIcon(0, self._icons.icon(QFileIconProvider.Folder))
        tip = f"Keywords: {', '.join(g.keywords)}" if g.keywords else ""
        if g.note:
            tip = f"From your instruction: “{g.note}”" + (f"\n{tip}" if tip else "")
        if g.existing_match:
            tip += f"\nSimilar existing folder: {Path(g.existing_match).name} (right-click to use it)"
        item.setToolTip(0, tip)
        item.setToolTip(1, "Average cosine similarity inside the group. "
                           "A relative indicator, not a probability.")
        self.insertTopLevelItem(max(0, self.topLevelItemCount() - (1 if self.ungrouped_item else 0)), item)
        for f in g.files:
            self._add_file(item, f)
        item.setExpanded(True)
        return item

    def _add_file(self, parent: QTreeWidgetItem, path: Path) -> QTreeWidgetItem:
        child = QTreeWidgetItem([Path(path).name, "", ""])
        child.setData(0, KIND, "file")
        child.setData(0, DATA, str(path))
        flags = Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsDragEnabled
        if parent is not self.ungrouped_item:
            flags |= Qt.ItemIsUserCheckable
        child.setFlags(flags)
        if parent is not self.ungrouped_item:
            child.setCheckState(0, Qt.Checked)
        child.setIcon(0, self._icons.icon(QFileInfo(str(path))))
        parent.addChild(child)
        return child

    # ------------------------------------------------------------------ state
    def group_items(self) -> list[QTreeWidgetItem]:
        return [self.topLevelItem(i) for i in range(self.topLevelItemCount())
                if self.topLevelItem(i).data(0, KIND) == "group"]

    def groups(self) -> list[ProposedGroup]:
        out = []
        for item in self.group_items():
            g = self.meta[item.data(0, DATA)]
            files = [Path(item.child(i).data(0, DATA)) for i in range(item.childCount())
                     if item.child(i).checkState(0) == Qt.Checked]
            out.append(dataclasses.replace(g, name=item.text(0), files=files,
                                           included=item.checkState(0) == Qt.Checked))
        return out

    def set_destinations(self, plan: Plan | None) -> None:
        self.blockSignals(True)
        dst = {str(m.src): m.dst for m in plan.moves} if plan else {}
        for item in self.group_items():
            g = self.meta[item.data(0, DATA)]
            if g.use_existing and g.existing_match:
                item.setText(2, f"Existing folder: {Path(g.existing_match).name}")
            elif item.checkState(0) == Qt.Checked:
                first = next((m.dst.parent for m in (plan.moves if plan else [])
                              if m.group == item.text(0)), None)
                if first is None:
                    item.setText(2, f"New folder: {item.text(0)}")
                else:
                    rel = first.relative_to(plan.target).as_posix()
                    new = first in plan.new_dirs
                    item.setText(2, f"{'New folder' if new else 'Existing folder'}: {rel}")
            else:
                item.setText(2, "Excluded")
            for i in range(item.childCount()):
                c = item.child(i)
                d = dst.get(c.data(0, DATA))
                c.setText(2, d.relative_to(plan.target).as_posix() if d else "stays")
        if self.ungrouped_item:
            for i in range(self.ungrouped_item.childCount()):
                c = self.ungrouped_item.child(i)
                c.setText(2, "stays (your rule)" if c.toolTip(0) else "stays")
        self.blockSignals(False)

    # ------------------------------------------------------------------ editing
    def _item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        if item.data(0, KIND) == "group" and column == 0:
            clean = validate_name(item.text(0))
            if clean is None:
                self.blockSignals(True)
                item.setText(0, self.meta[item.data(0, DATA)].name)
                self.blockSignals(False)
                QMessageBox.warning(self, "Invalid name",
                                    "Folder names cannot be empty, generic or contain / or :.")
            elif clean != item.text(0):
                self.blockSignals(True)
                item.setText(0, clean)
                self.blockSignals(False)
            self.meta[item.data(0, DATA)].name = item.text(0)
        self.on_change()

    def dropEvent(self, event) -> None:
        target = self.itemAt(event.position().toPoint())
        if target is None:
            event.ignore()
            return
        if target.data(0, KIND) == "file":
            target = target.parent()
        files = [i for i in self.selectedItems() if i.data(0, KIND) == "file"]
        self.move_files(files, target)
        event.setDropAction(Qt.IgnoreAction)
        event.accept()

    def move_files(self, files: list[QTreeWidgetItem], target: QTreeWidgetItem) -> None:
        self.blockSignals(True)
        for f in files:
            if f.parent() is target:
                continue
            path = Path(f.data(0, DATA))
            f.parent().removeChild(f)
            self._add_file(target, path)
        self.blockSignals(False)
        self.on_change()

    def new_group(self, name: str | None = None, files: list[QTreeWidgetItem] | None = None):
        self._next_gid += 1
        existing = {i.text(0).lower() for i in self.group_items()}
        base = name or "New Group"
        n, i = base, 2
        while n.lower() in existing:
            n, i = f"{base} {i}", i + 1
        self.blockSignals(True)
        item = self._add_group(ProposedGroup(self._next_gid, n, []))
        self.blockSignals(False)
        if files:
            self.move_files(files, item)
        else:
            self.on_change()
        return item

    def merge_selected(self) -> None:
        groups = [i for i in self.selectedItems() if i.data(0, KIND) == "group"]
        if len(groups) < 2:
            QMessageBox.information(self, "Merge groups", "Select two or more groups to merge.")
            return
        keep = groups[0]
        for g in groups[1:]:
            self.move_files([g.child(i) for i in range(g.childCount())], keep)
            self.takeTopLevelItem(self.indexOfTopLevelItem(g))
        self.on_change()

    def split_selected(self) -> None:
        files = [i for i in self.selectedItems() if i.data(0, KIND) == "file"]
        if not files:
            QMessageBox.information(self, "Split group", "Select the files to move into a new group.")
            return
        parent_name = files[0].parent().text(0) if files[0].parent() is not self.ungrouped_item else "New Group"
        self.new_group(f"{parent_name} (part 2)" if parent_name != "New Group" else None, files)

    def ungroup_selected(self) -> None:
        files = [i for i in self.selectedItems() if i.data(0, KIND) == "file"]
        groups = [i for i in self.selectedItems() if i.data(0, KIND) == "group"]
        for g in groups:
            files += [g.child(i) for i in range(g.childCount())]
        self.move_files(files, self.ungrouped_item)
        for g in groups:
            self.takeTopLevelItem(self.indexOfTopLevelItem(g))
        self.on_change()

    def toggle_existing(self, item: QTreeWidgetItem) -> None:
        g = self.meta[item.data(0, DATA)]
        if not g.existing_match:
            return
        if not g.use_existing:
            answer = QMessageBox.question(
                self, "Use existing folder?",
                f"Move the files of “{item.text(0)}” into your existing folder "
                f"“{Path(g.existing_match).name}” instead of creating a new folder?\n\n"
                "Existing files in that folder are never touched or overwritten.")
            if answer != QMessageBox.Yes:
                return
        g.use_existing = not g.use_existing
        self.on_change()

    def _context_menu(self, pos) -> None:
        item = self.itemAt(pos)
        menu = QMenu(self)
        if item is not None and item.data(0, KIND) == "group":
            g = self.meta[item.data(0, DATA)]
            menu.addAction("Rename…", lambda: self.editItem(item, 0))
            if g.existing_match:
                label = ("Create a new folder instead" if g.use_existing
                         else f"Use existing folder “{Path(g.existing_match).name}”")
                menu.addAction(label, lambda: self.toggle_existing(item))
            menu.addAction("Ungroup (keep files in place)", self.ungroup_selected)
            menu.addAction("Merge selected groups", self.merge_selected)
        elif item is not None and item.data(0, KIND) == "file":
            move_menu = menu.addMenu("Move to group")
            sel = [i for i in self.selectedItems() if i.data(0, KIND) == "file"] or [item]
            for g in self.group_items():
                move_menu.addAction(g.text(0), lambda g=g: self.move_files(sel, g))
            menu.addAction("New group from selection", self.split_selected)
            menu.addAction("Leave in place (ungroup)", self.ungroup_selected)
        menu.addAction("New empty group", self.new_group)
        menu.exec(self.viewport().mapToGlobal(pos))


# ============================================================================= view
class OrganizationView(QWidget):
    TITLES = {
        "desktop": ("Organize Desktop", "Group related loose files into folders and tidy your icons."),
        "folder": ("Organize Folder", "Group related files inside a folder you choose."),
        "rearrange": ("Rearrange Desktop", "Move desktop icons into a clean layout. No files are moved."),
    }

    def __init__(self, ctx, mode: str, on_history_changed=None, parent=None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.mode = mode
        self.on_history_changed = on_history_changed or (lambda: None)
        self.target: Path | None = None
        self.result: AnalysisResult | None = None
        self.plan: Plan | None = None
        self.positions: dict[str, tuple[float, float]] = {}
        self.positions_error = ""
        self.screen = ScreenInfo()
        self.layout_result: LayoutResult | None = None
        self.edited_positions: dict[str, tuple[float, float]] | None = None
        self.worker: Worker | None = None
        self.operations: list[Operation] = []       # natural-language rules, oldest first
        self.extra_icons: list[dict] = []           # Public Desktop / system icons (Windows)
        self._build()
        self._reset()

    # ------------------------------------------------------------------ UI
    def _build(self) -> None:
        title, subtitle = self.TITLES[self.mode]
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 16)
        root.setSpacing(10)
        h = QLabel(title)
        h.setObjectName("PageTitle")
        root.addWidget(h)
        sub = QLabel(subtitle)
        sub.setObjectName("Subtitle")
        root.addWidget(sub)

        bar = QHBoxLayout()
        self.target_label = QLabel()
        self.target_label.setObjectName("PathLabel")
        bar.addWidget(self.target_label, 1)
        if self.mode == "folder":
            choose = QPushButton("Choose Folder…")
            choose.clicked.connect(self.choose_folder)
            bar.addWidget(choose)
            self.recursive = QCheckBox("Include subfolders")
            self.recursive.setToolTip("Off by default. Projects, Git repositories, virtual "
                                      "environments and app bundles are never entered.")
            self.recursive.setChecked(self.ctx.settings.recursive)
            bar.addWidget(self.recursive)
        self.scan_mode = QComboBox()
        self.scan_mode.addItems(["Smart Scan", "Quick Scan"])
        self.scan_mode.setCurrentIndex(0 if self.ctx.settings.scan_mode == "Smart" else 1)
        self.scan_mode.setToolTip("Smart: reads a little content and uses semantic embeddings.\n"
                                  "Quick: filenames and metadata only (uses cached embeddings).")
        self.aggr = QComboBox()
        self.aggr.addItems(list(AGGRESSIVENESS))
        self.aggr.setCurrentText(self.ctx.settings.aggressiveness)
        bar.addWidget(self.scan_mode)
        bar.addWidget(self.aggr)
        self.analyze_btn = QPushButton("Analyze")
        self.analyze_btn.setObjectName("Primary")
        self.analyze_btn.clicked.connect(self.analyze)
        bar.addWidget(self.analyze_btn)
        self.cancel_btn = QPushButton("Stop")
        self.cancel_btn.clicked.connect(self.cancel_worker)
        bar.addWidget(self.cancel_btn)
        root.addLayout(bar)

        prog = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        self.status = QLabel("")
        self.status.setObjectName("Subtitle")
        prog.addWidget(self.progress, 1)
        prog.addWidget(self.status)
        root.addLayout(prog)

        if self.mode != "rearrange":
            root.addWidget(self._build_instructions())

        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)

        # Files tab
        files_tab = self._files_tab = QWidget()
        fl = QVBoxLayout(files_tab)
        fl.setContentsMargins(0, 8, 0, 0)
        split = QSplitter(Qt.Horizontal)
        self.current_tree = QTreeWidget()
        self.current_tree.setHeaderLabels(["Current items", "Kind"])
        self.current_tree.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self.current_tree.header().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        split.addWidget(self.current_tree)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        self.tree = ProposalTree(self._proposal_changed)
        rl.addWidget(self.tree, 1)
        actions = QHBoxLayout()
        for label, fn in [("New Group", lambda: self.tree.new_group()),
                          ("Merge", self.tree.merge_selected),
                          ("Split", self.tree.split_selected),
                          ("Leave in Place", self.tree.ungroup_selected),
                          ("Rename", self._rename_selected)]:
            b = QPushButton(label)
            b.clicked.connect(fn)
            actions.addWidget(b)
        actions.addStretch(1)
        hint = QLabel("Drag files between groups · uncheck to exclude")
        hint.setObjectName("Subtitle")
        actions.addWidget(hint)
        rl.addLayout(actions)
        split.addWidget(right)
        split.setSizes([380, 620])
        fl.addWidget(split)
        if self.mode != "rearrange":
            self.tabs.addTab(files_tab, "Files")

        # Layout tab
        layout_tab = self._layout_tab = QWidget()   # keep a reference even if not shown
        ll = QVBoxLayout(layout_tab)
        ll.setContentsMargins(0, 8, 0, 0)
        lbar = QHBoxLayout()
        self.style_box = QComboBox()
        self.style_box.addItems(LAYOUT_STYLES)
        self.style_box.setCurrentText(self.ctx.settings.layout_style)
        self.style_box.currentTextChanged.connect(lambda _: self.recompute_layout(reset_edits=True))
        lbar.addWidget(QLabel("Layout:"))
        lbar.addWidget(self.style_box)
        self.view_current = QPushButton("Current")
        self.view_proposed = QPushButton("Proposed")
        for b in (self.view_current, self.view_proposed):
            b.setCheckable(True)
        self.view_proposed.setChecked(True)
        self.view_current.clicked.connect(lambda: self._set_preview_mode("current"))
        self.view_proposed.clicked.connect(lambda: self._set_preview_mode("proposed"))
        lbar.addWidget(self.view_current)
        lbar.addWidget(self.view_proposed)
        self.include_layout = QCheckBox("Rearrange desktop icons")
        self.include_layout.setChecked(True)
        if self.mode == "desktop":
            lbar.addWidget(self.include_layout)
        lbar.addStretch(1)
        self.layout_note = QLabel("Drag icons to adjust · right-click to pin")
        self.layout_note.setObjectName("Subtitle")
        lbar.addWidget(self.layout_note)
        ll.addLayout(lbar)
        self.preview = DesktopPreview()
        self.preview.positionsEdited.connect(self._positions_edited)
        self.preview.pinToggled.connect(self._toggle_pin)
        ll.addWidget(self.preview, 1)
        self.legend = QLabel("■ Apps & shortcuts   ■ Folders   ■ New folders   ■ Files")
        self.legend.setObjectName("Subtitle")
        self.legend.setTextFormat(Qt.RichText)
        self.legend.setText('<span style="color:#5E81F4">■</span> Apps &amp; shortcuts &nbsp; '
                            '<span style="color:#4FA3E0">■</span> Folders &nbsp; '
                            '<span style="color:#34C759">■</span> New folders &nbsp; '
                            '<span style="color:#A0A4AE">■</span> Files')
        ll.addWidget(self.legend)
        if self.mode in ("desktop", "rearrange"):
            self.tabs.addTab(layout_tab, "Desktop Layout")

        # Details tab
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.tabs.addTab(self.details, "Details")

        footer = QHBoxLayout()
        self.summary = QLabel("")
        footer.addWidget(self.summary, 1)
        self.discard_btn = QPushButton("Cancel Operation")
        self.discard_btn.clicked.connect(self._reset)
        footer.addWidget(self.discard_btn)
        self.apply_btn = QPushButton("Apply Changes…")
        self.apply_btn.setObjectName("Primary")
        self.apply_btn.clicked.connect(self.apply)
        footer.addWidget(self.apply_btn)
        root.addLayout(footer)

    def _build_instructions(self) -> QWidget:
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        row = QHBoxLayout()
        self.instruction = QLineEdit()
        self.instruction.setPlaceholderText(
            "Tell SmartDesk how to organize, e.g. “one folder for apps I made, another for "
            "receipts” · “keep screenshots outside” · “organize receipts by year”")
        self.instruction.returnPressed.connect(self.apply_instruction)
        row.addWidget(self.instruction, 1)
        self.instruct_btn = QPushButton("Apply Instruction")
        self.instruct_btn.clicked.connect(self.apply_instruction)
        row.addWidget(self.instruct_btn)
        lay.addLayout(row)
        self.rules_box = QWidget()
        rules_row = QHBoxLayout(self.rules_box)
        rules_row.setContentsMargins(0, 0, 0, 0)
        self.rules_list = QListWidget()
        self.rules_list.setMaximumHeight(78)
        self.rules_list.setToolTip("Your instructions, oldest first. Later ones win.")
        rules_row.addWidget(self.rules_list, 1)
        btns = QVBoxLayout()
        remove = QPushButton("Remove")
        remove.clicked.connect(self.remove_rule)
        clear = QPushButton("Clear All")
        clear.clicked.connect(self.clear_rules)
        for b in (remove, clear):
            b.setFixedWidth(110)
            btns.addWidget(b)
        btns.addStretch(1)
        rules_row.addLayout(btns)
        lay.addWidget(self.rules_box)
        self.rule_status = QLabel("")
        self.rule_status.setObjectName("Subtitle")
        self.rule_status.setWordWrap(True)
        lay.addWidget(self.rule_status)
        self._refresh_rules()
        return box

    def _refresh_rules(self) -> None:
        if not hasattr(self, "rules_list"):
            return
        self.rules_list.clear()
        for o in self.operations:
            it = QListWidgetItem(o.describe())
            it.setToolTip(f"From: “{o.source}”" if o.source else "")
            it.setData(Qt.UserRole, o.seq)
            self.rules_list.addItem(it)
        self.rules_box.setVisible(bool(self.operations))

    def remove_rule(self) -> None:
        seqs = {i.data(Qt.UserRole) for i in self.rules_list.selectedItems()}
        if not seqs:
            return
        self.operations = [o for o in self.operations if o.seq not in seqs]
        self._rules_changed()

    def clear_rules(self) -> None:
        self.operations = []
        self._rules_changed()

    def _rules_changed(self) -> None:
        self._refresh_rules()
        if self.result is None:
            self.rule_status.setText("Rules will be used when you press Analyze.")
            return
        analyzer, result, ops = self.ctx.analyzer(), self.result, list(self.operations)

        def job(progress, cancelled):
            progress("Updating the plan", 0.5)
            return analyzer.replan(result, ops)

        self._start_worker(job, self._replanned)

    def apply_instruction(self) -> None:
        text = self.instruction.text().strip()
        if not text or (self.worker and self.worker.isRunning()):
            return
        seq = max((o.seq for o in self.operations), default=-1) + 1
        parsed = parse_instruction(text, seq)
        analyzer = self.ctx.analyzer()
        llm = analyzer._llm() if parsed.unparsed else None
        if parsed.unparsed and llm is None:
            if not parsed.operations:
                self.rule_status.setText(
                    "I couldn't understand: " + "; ".join(f"“{u}”" for u in parsed.unparsed[:3]) +
                    ". Try phrasings like “receipts in one folder, screenshots in another "
                    "folder” or “don't move PDFs”. For free-form sentences, download the local "
                    "AI model in Settings → Local AI model, or start Ollama.")
                return
            self.rule_status.setText("Partly understood. Not understood: " +
                                     "; ".join(f"“{u}”" for u in parsed.unparsed) +
                                     ". The local AI model (Settings) can handle these.")
        result = self.result
        group_names = [g.name for g in result.groups] if result else []
        existing = list(self.operations)
        self.instruction.clear()

        def job(progress, cancelled):
            ops, problems, used_llm = list(parsed.operations), [], False
            if parsed.unparsed and llm is not None:
                progress(f"Asking the local AI model ({llm.name})", 0.3)
                extra, problems = llm.parse_instruction(
                    text if not parsed.operations else "; ".join(parsed.unparsed),
                    group_names, seq + len(ops))
                if not parsed.operations:
                    ops = extra
                else:
                    ops += extra
                used_llm = True
            for i, o in enumerate(ops):          # one instruction = one priority batch
                o.seq, o.batch = seq + i, seq
                o.source = o.source or text
            if result is not None and ops:
                progress("Updating the plan", 0.7)
                analyzer.replan(result, existing + ops)
            return ops, problems, used_llm

        def done(payload):
            ops, problems, used_llm = payload
            if not ops:
                self.rule_status.setText("No usable rule found in that instruction" +
                                         (f" ({problems[0]})" if problems else "") + ".")
                return
            self.operations = existing + ops
            self._refresh_rules()
            how = "local AI model" if used_llm else "built-in parser"
            msg = f"Understood {len(ops)} rule(s) with the {how}."
            if problems:
                msg += " Ignored: " + "; ".join(problems[:2])
            if result is None:
                msg += " They will be used when you press Analyze."
            self.rule_status.setText(msg)
            if result is not None:
                self._replanned(result)

        self._start_worker(job, done)

    def _replanned(self, result) -> None:
        self.result = result
        self.edited_positions = None
        self.tree.load(result)
        self._fill_details(result)
        self._proposal_changed()
        self.status.setText(f"Plan updated · {len(result.groups)} folders")

    def _set_preview_mode(self, mode: str) -> None:
        self.view_current.setChecked(mode == "current")
        self.view_proposed.setChecked(mode == "proposed")
        self.preview.set_mode(mode)

    def _rename_selected(self) -> None:
        sel = [i for i in self.tree.selectedItems() if i.data(0, KIND) == "group"]
        if sel:
            self.tree.editItem(sel[0], 0)

    # ------------------------------------------------------------------ state
    def refresh_target(self) -> None:
        if self.mode in ("desktop", "rearrange"):
            self.target = self.ctx.desktop
        label = str(self.target) if self.target else "No folder selected"
        if self.ctx.demo and self.mode != "folder":
            label += "   (demo desktop)"
        self.target_label.setText(label)

    def _reset(self) -> None:
        self.result = None
        self.plan = None
        self.layout_result = None
        self.edited_positions = None
        self.tree.clear()
        self.current_tree.clear()
        self.details.clear()
        self.preview.set_data(self.screen, [], {}, {})
        self.preview.show_message("Press Analyze to preview a layout")
        self.summary.setText("Nothing will change until you press Apply Changes and confirm.")
        self.progress.setValue(0)
        self.status.setText("")
        self.apply_btn.setEnabled(False)
        self.cancel_btn.setEnabled(False)
        self.discard_btn.setEnabled(False)
        self.refresh_target()

    def choose_folder(self) -> None:
        start = str(self.target or Path.home())
        path = QFileDialog.getExistingDirectory(self, "Choose a folder to organize", start)
        if not path:
            return
        p = Path(path)
        resolved = p.resolve()
        if any(resolved == r for r in FORBIDDEN_ROOTS) or str(resolved).startswith(
                ("/System", "/usr", "/bin", "/private", "/Applications")):
            QMessageBox.warning(self, "Folder not allowed",
                                "System and Applications folders cannot be organized.")
            return
        if is_protected_dir(p):
            QMessageBox.warning(self, "Project folder",
                                "This folder looks like a project, repository, virtual "
                                "environment or bundle. Its structure must not be changed, "
                                "so SmartDesk AI will not organize it.")
            return
        self.target = p
        self._reset()
        self.target_label.setText(str(p))

    # ------------------------------------------------------------------ analysis
    def analyze(self) -> None:
        if self.worker and self.worker.isRunning():
            return
        self.refresh_target()
        if self.target is None:
            self.choose_folder()
            if self.target is None:
                return
        if self.mode != "folder":
            msg = self.ctx.finder.check_desktop_access()
            if msg:
                QMessageBox.warning(self, "Desktop access needed", msg)
                return
        s = self.ctx.settings
        s.aggressiveness = self.aggr.currentText()
        smart = self.scan_mode.currentIndex() == 0
        recursive = self.recursive.isChecked() if self.mode == "folder" else False
        target, finder, mode = self.target, self.ctx.finder, self.mode
        analyzer = self.ctx.analyzer()
        ops = list(self.operations)
        self.extra_icons = []

        def job(progress, cancelled):
            result = analyzer.analyze(target, smart=smart, recursive=recursive,
                                      progress=progress, cancel=cancelled, operations=ops)
            positions, err, screen = {}, "", ScreenInfo()
            if mode in ("desktop", "rearrange"):
                progress("Reading desktop icon positions", 0.95)
                try:
                    screen = finder.screen_info()
                    positions = finder.read_positions()
                    if hasattr(finder, "list_icons"):
                        # Public Desktop shortcuts and system icons (Windows).
                        self.extra_icons = finder.list_icons()
                except FinderPermissionError as exc:
                    err = str(exc)
                except Exception as exc:
                    err = f"{finder.shell_name} icon positions are unavailable: {exc}"
            return result, positions, err, screen

        self._start_worker(job, self._analysis_done)

    def _start_worker(self, job, done) -> None:
        self.worker = Worker(job, self)
        self.worker.progress.connect(self._on_progress)
        self.worker.succeeded.connect(done)
        self.worker.failed.connect(self._worker_failed)
        self.worker.finished.connect(lambda: self._busy(False))
        self._busy(True)
        self.worker.start()

    def _busy(self, busy: bool) -> None:
        self.analyze_btn.setEnabled(not busy)
        self.cancel_btn.setEnabled(busy)
        self.apply_btn.setEnabled(not busy and self.result is not None)
        self.discard_btn.setEnabled(not busy and self.result is not None)
        self.progress.setRange(0, 100)

    def cancel_worker(self) -> None:
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self.status.setText("Stopping…")

    def _on_progress(self, stage: str, fraction: float) -> None:
        self.status.setText(stage)
        self.progress.setValue(int(fraction * 100))

    def _worker_failed(self, message: str, exc) -> None:
        from core.analyzer import Cancelled
        from core.scanner import ScanCancelled

        if isinstance(exc, (Cancelled, ScanCancelled)):
            self.status.setText("Analysis cancelled")
            self.progress.setValue(0)
            return
        self.status.setText("Failed")
        QMessageBox.critical(self, "Something went wrong", message)

    def _analysis_done(self, payload) -> None:
        result, positions, err, screen = payload
        self.status.setText(f"Analysis complete · {len(result.files)} files · "
                            f"{result.timings.get('total', 0):.1f}s")
        self.progress.setValue(100)
        self.result, self.positions, self.positions_error, self.screen = result, positions, err, screen
        self.edited_positions = None
        self.tree.load(result)
        self._fill_current(result)
        self._fill_details(result)
        self._maybe_cloud_naming()
        self._proposal_changed()
        self.discard_btn.setEnabled(True)
        if self.mode == "rearrange":
            self.tabs.setCurrentIndex(0)

    def _fill_current(self, result: AnalysisResult) -> None:
        icons = QFileIconProvider()
        self.current_tree.clear()
        top = [i for i in result.scan.items if "/" not in i.relative]
        order = {ItemKind.FOLDER: 0, ItemKind.APPLICATION: 1, ItemKind.ALIAS: 2,
                 ItemKind.SHORTCUT: 2, ItemKind.BUNDLE: 3, ItemKind.FILE: 4}
        for it in sorted(top, key=lambda i: (order.get(i.kind, 5), i.name.lower())):
            kind = it.type_label if it.kind == ItemKind.FILE else it.kind.value.capitalize()
            if it.is_protected and it.kind == ItemKind.FOLDER:
                kind += " (protected)"
            node = QTreeWidgetItem([it.name, kind])
            node.setIcon(0, icons.icon(QFileInfo(str(it.path))))
            for child in it.sample_children:
                c = QTreeWidgetItem([child, ""])
                c.setForeground(0, QBrush(QColor("#8E8E93")))
                node.addChild(c)
            self.current_tree.addTopLevelItem(node)

    def _fill_details(self, r: AnalysisResult) -> None:
        lines = [f"Target: {r.target}", f"Embedding model: {r.embedder}",
                 f"Similarity backend: {r.backend}", "", "Timings (seconds):"]
        labels = {"scan": "Scanning", "extraction": "Content extraction",
                  "model_load": "Model cold start (first load only)",
                  "embedding": "Embedding", "clustering": "Similarity + clustering",
                  "naming": "Folder naming", "total": "Total"}
        for k, label in labels.items():
            if k in r.timings:
                lines.append(f"  {label:<36} {r.timings[k]:.3f}")
        if "embedded_new" in r.timings:
            lines.append(f"  Files embedded this run (others from cache): {int(r.timings['embedded_new'])}")
        lines += ["", f"Files analysed: {len(r.files)}", f"Groups proposed: {len(r.groups)}",
                  f"Ungrouped files: {len(r.ungrouped)}"]
        if r.notes:
            lines += ["", "Your instructions:"] + [f"  • {n}" for n in r.notes]
        if r.warnings:
            lines += ["", "Warnings:"] + [f"  • {w}" for w in r.warnings]
        if r.scan.skipped:
            lines += ["", "Skipped:"] + [f"  • {Path(p).name}: {why}" for p, why in r.scan.skipped[:50]]
        if self.positions_error:
            lines += ["", "Desktop layout:", self.positions_error]
        self.details.setPlainText("\n".join(lines))

    def _maybe_cloud_naming(self) -> None:
        s = self.ctx.settings
        if not self.result or not self.result.summaries or not s.naming_provider.startswith("OpenAI"):
            return
        if not s.cloud_naming_enabled:
            self.status.setText("Cloud naming is off in Settings; used offline names")
            return
        from integrations.llm_client import LLMError, OpenAIClient, build_payload, load_api_key

        payload = build_payload([x.to_llm_dict() for x in self.result.summaries])
        dlg = QDialog(self)
        dlg.setWindowTitle("Send folder-naming request to OpenAI?")
        lay = QVBoxLayout(dlg)
        lay.addWidget(QLabel("Only the metadata below is sent (keywords, a few filenames, "
                             "counts). No file contents or images."))
        box = QPlainTextEdit(payload)
        box.setReadOnly(True)
        box.setMinimumSize(520, 300)
        lay.addWidget(box)
        btns = QDialogButtonBox()
        btns.addButton("Send to OpenAI", QDialogButtonBox.AcceptRole)
        btns.addButton("Use Offline Names", QDialogButtonBox.RejectRole)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        lay.addWidget(btns)
        if dlg.exec() != QDialog.Accepted:
            return
        key = load_api_key()
        if not key:
            QMessageBox.warning(self, "No API key", "Add your OpenAI API key in Settings.")
            return
        summaries = [x.to_llm_dict() for x in self.result.summaries]
        model = s.openai_model

        def job(progress, cancelled):
            progress("Asking OpenAI for folder names", 0.5)
            return OpenAIClient(key, model).name_clusters(summaries)

        def done(names):
            self.ctx.analyzer().rename_with_llm(self.result, names)
            self.tree.load(self.result)
            self._proposal_changed()
            self.status.setText("Folder names from OpenAI (validated)")

        self._start_worker(job, done)

    # ------------------------------------------------------------------ preview updates
    def _proposal_changed(self) -> None:
        if not self.result:
            return
        groups = self.tree.groups() if self.mode != "rearrange" else []
        self.plan = build_plan(self.result.target, groups, self.result.fingerprints)
        self.tree.set_destinations(self.plan)
        self.recompute_layout()
        self._update_summary()

    def _layout_items(self) -> tuple[list[LayoutItem], set[str]]:
        r = self.result
        # Mode C uses semantic groups only as spatial labels; nothing is moved.
        group_names = r.group_of() if self.mode == "rearrange" else {}
        moved = {m.src.name for m in self.plan.moves} if self.plan and self.mode == "desktop" else set()
        pinned = set(self.ctx.settings.pinned_icons or [])
        items = []
        for it in r.scan.items:
            if "/" in it.relative or it.name in moved:
                continue
            kind = it.kind.value if it.kind != ItemKind.BUNDLE else "file"
            items.append(LayoutItem(it.name, kind, layout_group_for(it, group_names),
                                    self.positions.get(it.name), it.name in pinned))
        scanned = {i.name for i in items} | moved
        items += desktop_extras(scanned, self.extra_icons)
        new_names = set()
        if self.mode == "desktop" and self.plan:
            for d in self.plan.new_dirs:
                if d.parent != self.plan.target:
                    continue                      # sub-folders are not desktop icons
                new_names.add(d.name)
                items.append(LayoutItem(d.name, "folder", "", None, False))
        return items, new_names

    def recompute_layout(self, reset_edits: bool = False) -> None:
        if self.mode == "folder" or not self.result:
            return
        if reset_edits:
            self.edited_positions = None
        if self.positions_error:
            self.preview.set_data(self.screen, [], {}, {})
            self.preview.show_message("Desktop layout unavailable – see Details")
            self.include_layout.setChecked(False)
            self.include_layout.setEnabled(False)
            self._update_summary()
            return
        items, new_names = self._layout_items()
        self.ctx.settings.layout_style = self.style_box.currentText()
        self.layout_result = compute_layout(items, self.screen, self.style_box.currentText())
        proposed = dict(self.layout_result.positions)
        if self.edited_positions:
            for name, pos in self.edited_positions.items():
                if name in proposed:
                    proposed[name] = pos
        self.layout_result.positions = proposed
        current = {i.name: i.position for i in items if i.position}
        self.preview.set_data(self.screen, items, current, proposed, self.layout_result.regions,
                              self.layout_result.grid, new_names)
        self.preview.set_mode("proposed" if self.view_proposed.isChecked() else "current")
        if self.layout_result.warnings:
            self.layout_note.setText(self.layout_result.warnings[0])
        else:
            self.layout_note.setText("Drag icons to adjust · right-click to pin")

    def _positions_edited(self, positions: dict) -> None:
        self.edited_positions = positions
        if self.layout_result:
            self.layout_result.positions = dict(positions)

    def _toggle_pin(self, name: str) -> None:
        pins = set(self.ctx.settings.pinned_icons or [])
        pins.symmetric_difference_update({name})
        self.ctx.settings.pinned_icons = sorted(pins)
        self.ctx.settings.save(self.ctx.db)
        self.recompute_layout()
        self._update_summary()

    def _icon_moves(self) -> dict[str, tuple[float, float]]:
        if not self.layout_result or self.positions_error:
            return {}
        if self.mode == "desktop" and not self.include_layout.isChecked():
            return {}
        pins = set(self.ctx.settings.pinned_icons or [])
        out = {}
        for name, pos in self.layout_result.positions.items():
            if name in pins or name in self.layout_result.overflow:
                continue
            cur = self.positions.get(name)
            if cur is None or abs(cur[0] - pos[0]) > 2 or abs(cur[1] - pos[1]) > 2:
                out[name] = pos
        return out

    def _update_summary(self) -> None:
        files = self.plan.file_count if self.plan and self.mode != "rearrange" else 0
        folders = self.plan.folder_count if self.plan and self.mode != "rearrange" else 0
        icons = len(self._icon_moves())
        parts = []
        if self.mode != "rearrange":
            parts.append(f"{files} files to move · {folders} new folders")
        if self.mode != "folder":
            parts.append(f"{icons} icons to rearrange")
        if self.plan and self.plan.problems:
            parts.append(f"⚠ {len(self.plan.problems)} issue(s): {self.plan.problems[0]}")
        self.summary.setText("   ·   ".join(parts))
        self.apply_btn.setEnabled(bool(files or icons) and not (self.plan and self.plan.problems))

    # ------------------------------------------------------------------ apply
    def _confirm(self, files: int, folders: int, icons: int) -> bool:
        lines = []
        if self.mode != "rearrange":
            lines.append(f"• Move {files} file(s)")
            lines.append(f"• Create {folders} new folder(s)")
        if self.mode != "folder":
            lines.append(f"• Rearrange {icons} desktop icon(s)")
        detail = "\n".join(f"{m.src.name}  →  {m.dst.parent.name}/{m.dst.name}"
                           for m in (self.plan.moves if self.plan and self.mode != "rearrange" else []))
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle("Apply changes?")
        box.setText("SmartDesk AI will:\n" + "\n".join(lines))
        box.setInformativeText("Files are only moved, never deleted or overwritten. "
                               "You can undo this from History.")
        if detail:
            box.setDetailedText(detail)
        box.setStandardButtons(QMessageBox.Cancel)
        apply = box.addButton("Apply", QMessageBox.AcceptRole)
        box.exec()
        return box.clickedButton() is apply

    def _prepare_finder(self) -> tuple[bool, list[dict]]:
        """Detect Finder settings that would override positions; ask before changing."""
        finder = self.ctx.finder
        changed: list[dict] = []
        issues = finder_blockers(finder)
        for issue in issues:
            if issue.startswith("error:"):
                QMessageBox.warning(self, f"{finder.shell_name} unavailable", finder.permission_help)
                return False, changed
        if "stacks" in issues:
            QMessageBox.information(
                self, "Desktop Stacks are on",
                "Desktop Stacks group icons automatically, so Finder ignores manual icon "
                "positions.\n\nTo use a layout, click the desktop, choose View → Use Stacks "
                "to turn Stacks off, then apply again. SmartDesk AI does not change this "
                "setting for you. File organization still works.")
            return False, changed
        arr = [i for i in issues if i.startswith("arrangement:")]
        if arr:
            current = arr[0].split(":", 1)[1]
            if finder.shell_name == "File Explorer":
                title = "Windows arranges your desktop automatically"
                text = ("“Auto arrange icons” is on for your desktop, which makes Windows "
                        "override any icon positions.\n\nTurn off Auto arrange icons so the "
                        "layout can be applied? This is recorded in History.")
            else:
                title = "Finder sorts your desktop automatically"
                text = (f"Your desktop is set to “{current}”, which makes Finder override any "
                        "icon positions.\n\nChange the desktop’s Sort By setting to None so "
                        "the layout can be applied? This is recorded in History.")
            answer = QMessageBox.question(self, title, text)
            if answer != QMessageBox.Yes:
                return False, changed
            finder.set_arrangement("not arranged")
            changed.append({"setting": "Desktop arrangement", "old": current, "new": "not arranged"})
        return True, changed

    def apply(self) -> None:
        if not self.result:
            return
        groups = self.tree.groups() if self.mode != "rearrange" else []
        self.plan = build_plan(self.result.target, groups, self.result.fingerprints)
        if self.plan.problems:
            QMessageBox.warning(self, "Preview is out of date",
                                "Some files changed since the preview was generated. "
                                "Please analyze again.\n\n" + "\n".join(self.plan.problems[:8]))
            self._update_summary()
            return
        icons = self._icon_moves()
        files = self.plan.file_count if self.mode != "rearrange" else 0
        folders = self.plan.folder_count if self.mode != "rearrange" else 0
        if not files and not icons:
            return
        if not self._confirm(files, folders, icons):
            return
        changed_settings: list[dict] = []
        if icons:
            ok, changed_settings = self._prepare_finder()
            if not ok:
                icons = {}
                if not files:
                    return
        plan, undo, finder, mode = self.plan, self.ctx.undo, self.ctx.finder, self.mode
        icon_meta = {"original": {k: list(v) for k, v in self.positions.items()},
                     "proposed": {k: list(v) for k, v in icons.items()},
                     "status": "pending"} if icons else None

        def job(progress, cancelled):
            out = {"files": None, "layout": None, "layout_error": ""}
            manifest_id = None
            if mode != "rearrange" and plan.moves:
                progress("Moving files", 0.3)
                res = execute_plan(plan, undo, icons=icon_meta,
                                   summary=f"{len(plan.moves)} files into {len(plan.new_dirs)} folders")
                out["files"] = res
                manifest_id = res.manifest_id
                if res.failed:
                    return out
            if icons:
                progress("Arranging desktop icons", 0.7)
                try:
                    out["layout"] = apply_layout(finder, icons, undo, manifest_id,
                                                 wait_for_new=4 if manifest_id else 0)
                    manifest_id = out["layout"]["manifest_id"]
                except Exception as exc:
                    out["layout_error"] = str(exc)
            if changed_settings and manifest_id:
                m = undo.get(manifest_id)
                m["finder_settings_changed"] = changed_settings
                undo.save(m)
            return out

        self._start_worker(job, self._apply_done)

    def _access_hint(self, error) -> str:
        hint = getattr(self.ctx.finder, "write_access_help", "")
        text = str(error or "").lower()
        if hint and ("denied" in text or "permission" in text or "errno 13" in text):
            return "\n\n" + hint
        return ""

    def _apply_done(self, out: dict) -> None:
        msgs = []
        res = out.get("files")
        if res is not None:
            if res.failed:
                QMessageBox.critical(self, "Stopped safely",
                                     f"An error stopped the operation:\n{res.error}\n\n"
                                     f"{res.rolled_back} completed move(s) were rolled back."
                                     + self._access_hint(res.error))
            else:
                msgs.append(f"Moved {res.moved} files into {res.created_dirs} new folders.")
        lay = out.get("layout")
        if lay:
            msgs.append(f"Placed {lay['applied']} icons.")
            if lay["mismatched"]:
                shell = self.ctx.finder.shell_name
                msgs.append(f"{shell} did not keep {len(lay['mismatched'])} icon position(s) "
                            f"(for example “{lay['mismatched'][0]}”). {shell} may be snapping "
                            "to its grid or sorting automatically.")
            if lay["errors"]:
                msgs.append(f"{len(lay['errors'])} icon(s) could not be moved.")
        if out.get("layout_error"):
            msgs.append("Icon layout failed: " + out["layout_error"])
        if msgs:
            QMessageBox.information(self, "Done", "\n\n".join(msgs) +
                                    "\n\nUse History to undo or restore the previous layout.")
        self.on_history_changed()
        self._reset()
