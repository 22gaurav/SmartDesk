"""Turn approved groups into a move plan, validate it, and execute it safely.

Safety rules enforced here:
* Files are only *moved* (atomic no-replace rename) – never copied over,
  deleted or overwritten.
* Every source and destination must stay inside the approved target folder.
* Symlinks, hidden files and protected items are never moved.
* The plan is re-validated against the preview fingerprints before execution.
* The manifest is written before the first change and after every step.
* On failure, execution stops and completed moves are rolled back.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from core.folder_namer import make_unique, validate_name
from core.undo_manager import UndoManager, fingerprint, safe_rename, same_fingerprint


@dataclass
class ProposedGroup:
    gid: int
    name: str
    files: list[Path]
    confidence: float = 0.0
    keywords: list[str] = field(default_factory=list)
    existing_match: Path | None = None   # suggested existing folder
    use_existing: bool = False           # only True after explicit user approval
    included: bool = True
    origin: str = "auto"                 # "auto" (embedding clusters) or "rule" (user instruction)
    note: str = ""                       # e.g. the instruction that created the group


@dataclass
class Move:
    src: Path
    dst: Path
    group: str
    fingerprint: dict | None


@dataclass
class Plan:
    target: Path
    moves: list[Move]
    new_dirs: list[Path]
    problems: list[str] = field(default_factory=list)

    @property
    def file_count(self) -> int:
        return len(self.moves)

    @property
    def folder_count(self) -> int:
        return len(self.new_dirs)


class PlanError(Exception):
    pass


def is_within(path: Path, root: Path) -> bool:
    try:
        Path(os.path.abspath(path)).relative_to(os.path.abspath(root))
        return True
    except ValueError:
        return False


def unique_destination(folder: Path, name: str, taken: set[str]) -> Path:
    """'report.pdf' -> 'report (2).pdf' if the name exists on disk or in the plan."""
    stem, suffix = Path(name).stem, Path(name).suffix
    candidate, i = name, 2
    while candidate.lower() in taken or os.path.lexists(folder / candidate):
        candidate = f"{stem} ({i}){suffix}"
        i += 1
    taken.add(candidate.lower())
    return folder / candidate


def build_plan(target: Path, groups: list[ProposedGroup],
               fingerprints: dict[str, dict]) -> Plan:
    """Compute exact destinations. ``fingerprints`` come from the analysis scan.

    A group name may hold one sub-level ("Receipts/2024"). For groups created by a
    user instruction, a folder of that name that already exists is used as the
    destination (the preview says so); automatic groups always get new folders.
    """
    target = Path(target)
    existing_names = {n for n in os.listdir(target)} if target.is_dir() else set()
    existing_lower = {n.lower(): n for n in existing_names}
    used_folder_names: set[str] = set(existing_names)
    moves: list[Move] = []
    new_dirs: list[Path] = []
    problems: list[str] = []
    taken_per_folder: dict[str, set[str]] = {}
    top_for: dict[str, Path] = {}             # requested top-level name -> folder
    moving = {str(Path(f)) for g in groups if g.included for f in g.files}

    def top_folder(name: str, reuse_existing: bool) -> Path | None:
        clean = validate_name(name)
        if clean is None:
            problems.append(f"Invalid folder name: {name!r}")
            return None
        key = clean.lower()
        if key in top_for:
            return top_for[key]
        if reuse_existing and key in existing_lower:
            folder = target / existing_lower[key]
            if str(folder) in moving or not folder.is_dir() or folder.is_symlink():
                reuse_existing = False
            else:
                top_for[key] = folder
                return folder
        clean = make_unique(clean, used_folder_names)
        used_folder_names.add(clean)
        folder = target / clean
        new_dirs.append(folder)
        top_for[key] = folder
        return folder

    for g in groups:
        files = [f for f in g.files]
        if not g.included or not files:
            continue
        if g.use_existing and g.existing_match is not None:
            folder = Path(g.existing_match)
            if not folder.is_dir() or folder.is_symlink() or not is_within(folder, target):
                problems.append(f"Existing folder unavailable: {folder}")
                continue
        else:
            parts = g.name.split("/", 1)
            folder = top_folder(parts[0], reuse_existing=g.origin == "rule")
            if folder is None:
                continue
            if len(parts) == 2:
                sub = validate_name(parts[1])
                if sub is None:
                    problems.append(f"Invalid folder name: {g.name!r}")
                    continue
                child = folder / sub
                if folder in new_dirs or not os.path.lexists(child):
                    if child not in new_dirs:
                        new_dirs.append(child)
                elif not child.is_dir() or child.is_symlink():
                    problems.append(f"Not a folder: {child}")
                    continue
                folder = child
        taken = taken_per_folder.setdefault(str(folder).lower(), set())
        for src in files:
            src = Path(src)
            if src == folder or is_within(folder, src):
                problems.append(f"Cannot move a folder into itself: {src.name}")
                continue
            dst = unique_destination(folder, src.name, taken)
            moves.append(Move(src, dst, g.name, fingerprints.get(str(src))))
    plan = Plan(target, moves, new_dirs, problems)
    plan.problems.extend(validate_plan(plan))
    return plan


def validate_plan(plan: Plan) -> list[str]:
    """Check that nothing changed since the preview and every rule holds."""
    problems: list[str] = []
    seen_dst: set[str] = set()
    for d in plan.new_dirs:
        if os.path.lexists(d):
            problems.append(f"Folder now exists: {d.name}")
        if not is_within(d, plan.target):
            problems.append(f"Folder outside target: {d}")
    for m in plan.moves:
        if not is_within(m.src, plan.target) or not is_within(m.dst, plan.target):
            problems.append(f"Outside approved folder: {m.src}")
            continue
        if m.src.name.startswith("."):
            problems.append(f"Hidden file not allowed: {m.src.name}")
        if os.path.islink(m.src):
            problems.append(f"Symbolic link not moved: {m.src.name}")
            continue
        current = fingerprint(m.src)
        if current is None:
            problems.append(f"File missing: {m.src.name}")
        elif not (m.src.is_file() or (m.src.is_dir() and m.fingerprint
                                       and m.fingerprint.get("dir"))):
            problems.append(f"Not a regular file: {m.src.name}")
        elif m.fingerprint is None or not same_fingerprint(current, m.fingerprint):
            problems.append(f"File changed since preview: {m.src.name}")
        if os.path.lexists(m.dst):
            problems.append(f"Destination exists: {m.dst}")
        key = str(m.dst).lower()
        if key in seen_dst:
            problems.append(f"Duplicate destination: {m.dst}")
        seen_dst.add(key)
        parent = m.dst.parent
        if parent not in plan.new_dirs and not parent.is_dir():
            problems.append(f"Destination folder missing: {parent}")
    return problems


@dataclass
class ExecutionResult:
    manifest_id: str
    moved: int
    created_dirs: int
    failed: bool
    error: str = ""
    rolled_back: int = 0


def execute_plan(plan: Plan, undo: UndoManager, icons: dict | None = None,
                 summary: str = "",
                 before_move: Callable[[Move], None] | None = None) -> ExecutionResult:
    """Apply an approved plan. ``before_move`` is a test hook for fault injection."""
    problems = validate_plan(plan)
    if problems:
        raise PlanError("Plan is out of date; review it again:\n" + "\n".join(problems[:10]))
    manifest = undo.new_manifest(
        "organize", str(plan.target),
        moves=[{"src": str(m.src), "dst": str(m.dst), "group": m.group,
                "fingerprint": m.fingerprint} for m in plan.moves],
        new_dirs=[str(d) for d in plan.new_dirs], icons=icons, summary=summary)
    manifest["status"] = "running"
    undo.save(manifest)
    moved = created = 0
    try:
        for entry, d in zip(manifest["created_dirs"], plan.new_dirs):
            os.mkdir(d)                     # fails if it appeared meanwhile
            entry["status"] = "created"
            created += 1
            undo.save(manifest)
        for entry, m in zip(manifest["moves"], plan.moves):
            if before_move:
                before_move(m)
            if not same_fingerprint(fingerprint(m.src), m.fingerprint):
                raise PlanError(f"File changed during execution: {m.src.name}")
            safe_rename(m.src, m.dst)
            entry["status"] = "done"
            moved += 1
            undo.save(manifest)
    except Exception as exc:
        manifest["status"] = "failed"
        undo.log(manifest, f"Stopped after error: {exc}")
        report = undo.undo(manifest["id"])
        manifest = undo.get(manifest["id"]) or manifest
        manifest["status"] = "rolled_back" if not report["skipped"] else "failed"
        undo.save(manifest)
        return ExecutionResult(manifest["id"], moved, created, True, str(exc),
                               report["restored"])
    manifest["status"] = "completed"
    undo.log(manifest, f"Moved {moved} files into {created} new folders")
    return ExecutionResult(manifest["id"], moved, created, False)
