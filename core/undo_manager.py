"""Operation manifests, history and undo.

A manifest is written *before* any change and updated after every step, both
to SQLite and to a JSON file in Application Support, so an interrupted run can
always be inspected and undone.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import errno
import json
import os
import stat
import sys
import time
import uuid
from pathlib import Path
from typing import Callable

from storage.database import Database, app_support_dir

# ----------------------------------------------------------------------------- safe rename
_libc = None
try:
    if sys.platform != "win32":
        _libc = ctypes.CDLL(ctypes.util.find_library("c") or None, use_errno=True)
except (OSError, TypeError):
    _libc = None


def safe_rename(src: Path, dst: Path) -> None:
    """Rename ``src`` to ``dst`` atomically, failing if ``dst`` exists.

    Uses ``renamex_np(RENAME_EXCL)`` on macOS, ``renameat2(RENAME_NOREPLACE)``
    on Linux and ``MoveFileExW`` without ``MOVEFILE_REPLACE_EXISTING`` on Windows
    (no copy fallback, so it stays a same-volume rename), so a file that appears
    at the destination is never overwritten.
    """
    if sys.platform == "win32":
        _win_rename_noreplace(str(src), str(dst))
        return
    s, d = os.fsencode(str(src)), os.fsencode(str(dst))
    if _libc is not None and sys.platform == "darwin" and hasattr(_libc, "renamex_np"):
        if _libc.renamex_np(s, d, ctypes.c_uint(0x00000004)) != 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err), str(dst))
        return
    if _libc is not None and sys.platform.startswith("linux") and hasattr(_libc, "renameat2"):
        rc = _libc.renameat2(ctypes.c_int(-100), s, ctypes.c_int(-100), d, ctypes.c_uint(1))
        if rc == 0:
            return
        err = ctypes.get_errno()
        if err not in (errno.EINVAL, errno.ENOSYS):   # unsupported FS -> fall through
            raise OSError(err, os.strerror(err), str(dst))
    if os.path.lexists(dst):
        raise FileExistsError(errno.EEXIST, "Destination exists", str(dst))
    os.rename(src, dst)


def _win_rename_noreplace(src: str, dst: str) -> None:
    move = ctypes.WinDLL("kernel32", use_last_error=True).MoveFileExW
    move.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32]
    move.restype = ctypes.c_int
    if not move(src, dst, 0):        # flags 0: fail if dst exists, never copy across volumes
        winerr = ctypes.get_last_error()
        if winerr in (80, 183):      # ERROR_FILE_EXISTS, ERROR_ALREADY_EXISTS
            raise FileExistsError(errno.EEXIST, "Destination exists", dst)
        raise ctypes.WinError(winerr)


def fingerprint(path: Path) -> dict | None:
    """Identity of a file: size, mtime and inode (via lstat, never following links)."""
    try:
        st = os.lstat(path)
    except OSError:
        return None
    if stat.S_ISDIR(st.st_mode):
        # A folder's size and mtime change whenever something inside it changes;
        # its identity is the inode (file ID on Windows).
        return {"size": 0, "mtime": 0.0, "inode": st.st_ino, "dir": True}
    return {"size": st.st_size, "mtime": st.st_mtime, "inode": st.st_ino}


def same_fingerprint(a: dict | None, b: dict | None) -> bool:
    if a and b and (a.get("dir") or b.get("dir")):
        return bool(a.get("dir") and b.get("dir") and a["inode"] == b["inode"])
    return bool(a and b and a["size"] == b["size"] and a["inode"] == b["inode"]
                and abs(a["mtime"] - b["mtime"]) < 1e-3)


# ----------------------------------------------------------------------------- manager
class UndoManager:
    def __init__(self, db: Database, manifest_dir: Path | None = None) -> None:
        self.db = db
        self.manifest_dir = manifest_dir or (app_support_dir() / "manifests")
        self.manifest_dir.mkdir(parents=True, exist_ok=True)

    # -- manifest lifecycle --------------------------------------------------
    def new_manifest(self, kind: str, target: str, moves: list[dict] | None = None,
                     new_dirs: list[str] | None = None, icons: dict | None = None,
                     summary: str = "") -> dict:
        manifest = {
            "id": uuid.uuid4().hex[:12],
            "created": time.time(),
            "kind": kind,                # "organize" | "layout"
            "target": target,
            "summary": summary,
            "status": "pending",
            "moves": [dict(m, status="pending", error="") for m in (moves or [])],
            "created_dirs": [{"path": d, "status": "pending"} for d in (new_dirs or [])],
            "icons": icons or {},        # {"original": {}, "proposed": {}, "status": ...}
            "finder_settings_changed": [],
            "events": [],
        }
        self.save(manifest)
        return manifest

    def save(self, manifest: dict) -> None:
        self.db.save_operation(manifest["id"], manifest["created"], manifest["kind"],
                               manifest["target"], manifest["status"], manifest)
        tmp = self.manifest_dir / f"{manifest['id']}.json.tmp"
        tmp.write_text(json.dumps(manifest, indent=1))
        os.replace(tmp, self.manifest_dir / f"{manifest['id']}.json")

    def log(self, manifest: dict, message: str) -> None:
        manifest["events"].append({"t": time.time(), "msg": message})
        self.save(manifest)

    def history(self) -> list[dict]:
        return self.db.list_operations()

    def get(self, op_id: str) -> dict | None:
        return self.db.load_operation(op_id)

    def last_undoable(self, kind: str | None = None) -> dict | None:
        for m in self.history():
            if m["status"] in ("completed", "failed", "partially_undone") and (
                    kind is None or m["kind"] == kind):
                return m
        return None

    # -- undo ----------------------------------------------------------------
    def undo(self, op_id: str,
             restore_icons: Callable[[dict[str, list[float]]], dict] | None = None) -> dict:
        """Reverse an operation as far as is safe. Returns a report dict."""
        manifest = self.get(op_id)
        if manifest is None:
            raise KeyError(op_id)
        report = {"restored": 0, "skipped": [], "dirs_removed": 0, "icons": None}
        for move in reversed(manifest["moves"]):
            if move["status"] != "done":
                continue
            src, dst = Path(move["src"]), Path(move["dst"])
            reason = self._undo_blocker(move, src, dst)
            if reason:
                move["status"] = "undo_skipped"
                move["error"] = reason
                report["skipped"].append((str(dst), reason))
                self.save(manifest)
                continue
            try:
                safe_rename(dst, src)
                move["status"] = "undone"
                report["restored"] += 1
            except OSError as exc:
                move["status"] = "undo_skipped"
                move["error"] = str(exc)
                report["skipped"].append((str(dst), str(exc)))
            self.save(manifest)
        report["dirs_removed"] = self.remove_created_dirs(manifest)
        icons = manifest.get("icons") or {}
        if restore_icons and icons.get("original") and icons.get("status") in ("applied", "partial"):
            try:
                report["icons"] = restore_icons(icons["original"])
                icons["status"] = "restored"
            except Exception as exc:  # icon restore never blocks file undo
                report["icons"] = {"error": str(exc)}
        manifest["status"] = "undone" if not report["skipped"] else "partially_undone"
        self.log(manifest, f"Undo: restored {report['restored']} files, "
                           f"skipped {len(report['skipped'])}")
        return report

    @staticmethod
    def _undo_blocker(move: dict, src: Path, dst: Path) -> str:
        if not os.path.lexists(dst):
            return "File no longer at its new location"
        if os.path.lexists(src):
            return "Another item now exists at the original path"
        if not same_fingerprint(move.get("fingerprint"), fingerprint(dst)):
            return "File changed after it was moved"
        if not src.parent.is_dir():
            return "Original folder no longer exists"
        return ""

    def remove_created_dirs(self, manifest: dict) -> int:
        """Remove folders this operation created, only if they are empty."""
        removed = 0
        for entry in reversed(manifest["created_dirs"]):
            if entry["status"] != "created":
                continue
            path = Path(entry["path"])
            try:
                visible = [n for n in os.listdir(path) if n != ".DS_Store"]
                if visible:
                    continue
                ds = path / ".DS_Store"
                if ds.exists() and not ds.is_symlink():
                    ds.unlink()   # Finder's own view-settings file inside our empty folder
                path.rmdir()
                entry["status"] = "removed"
                removed += 1
            except FileNotFoundError:
                entry["status"] = "removed"
            except OSError:
                continue
        self.save(manifest)
        return removed
