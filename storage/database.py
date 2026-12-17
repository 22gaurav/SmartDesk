"""SQLite storage for SmartDesk AI.

Holds four kinds of data in one local database file:

* ``embeddings``  – cached embedding vectors keyed by path, mtime, size and model.
* ``extracts``    – cached extracted text/keywords keyed by path, mtime and size.
* ``operations``  – operation manifests used for history and undo.
* ``settings``    – user settings stored as JSON values.

Runtime locations follow macOS conventions:

* ``~/Library/Application Support/SmartDeskAI`` for the database and manifests.
* ``~/Library/Caches/SmartDeskAI`` for model files and demo data.
* ``~/Library/Logs/SmartDeskAI`` for logs.

On Windows: ``%APPDATA%\\SmartDeskAI`` (database, manifests) and
``%LOCALAPPDATA%\\SmartDeskAI\\Cache`` / ``\\Logs``.

Set ``SMARTDESK_DATA_DIR`` to redirect everything (used by tests).
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
import threading
from pathlib import Path
from typing import Any, Iterable

import numpy as np

APP_NAME = "SmartDeskAI"


def _base_override() -> Path | None:
    value = os.environ.get("SMARTDESK_DATA_DIR")
    return Path(value).expanduser() if value else None


def _win_dir(env: str, fallback: str) -> Path:
    value = os.environ.get(env)
    return Path(value) if value else Path.home() / "AppData" / fallback


def app_support_dir() -> Path:
    """Directory for the database, manifests and settings."""
    base = _base_override()
    if base:
        path = base / "support"
    elif sys.platform == "darwin":
        path = Path.home() / "Library" / "Application Support" / APP_NAME
    elif sys.platform == "win32":
        path = _win_dir("APPDATA", "Roaming") / APP_NAME
    else:
        path = Path.home() / ".local" / "share" / APP_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def cache_dir() -> Path:
    """Directory for model downloads and other disposable caches."""
    base = _base_override()
    if base:
        path = base / "cache"
    elif sys.platform == "darwin":
        path = Path.home() / "Library" / "Caches" / APP_NAME
    elif sys.platform == "win32":
        path = _win_dir("LOCALAPPDATA", "Local") / APP_NAME / "Cache"
    else:
        path = Path.home() / ".cache" / APP_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def log_dir() -> Path:
    """Directory for log files."""
    base = _base_override()
    if base:
        path = base / "logs"
    elif sys.platform == "darwin":
        path = Path.home() / "Library" / "Logs" / APP_NAME
    elif sys.platform == "win32":
        path = _win_dir("LOCALAPPDATA", "Local") / APP_NAME / "Logs"
    else:
        path = cache_dir() / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path


_SCHEMA = """
CREATE TABLE IF NOT EXISTS embeddings (
    path TEXT NOT NULL,
    model TEXT NOT NULL,
    mtime REAL NOT NULL,
    size INTEGER NOT NULL,
    dim INTEGER NOT NULL,
    vector BLOB NOT NULL,
    PRIMARY KEY (path, model)
);
CREATE TABLE IF NOT EXISTS extracts (
    path TEXT PRIMARY KEY,
    mtime REAL NOT NULL,
    size INTEGER NOT NULL,
    mode TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS operations (
    id TEXT PRIMARY KEY,
    created REAL NOT NULL,
    kind TEXT NOT NULL,
    target TEXT NOT NULL,
    status TEXT NOT NULL,
    manifest TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class Database:
    """Thread-safe wrapper around a single SQLite connection."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else app_support_dir() / "smartdesk.sqlite3"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------ embeddings
    def get_embeddings(
        self, keys: Iterable[tuple[str, float, int]], model: str
    ) -> dict[str, np.ndarray]:
        """Return cached vectors for (path, mtime, size) keys that are still valid."""
        found: dict[str, np.ndarray] = {}
        with self._lock:
            cur = self._conn.cursor()
            for path, mtime, size in keys:
                row = cur.execute(
                    "SELECT mtime, size, dim, vector FROM embeddings WHERE path=? AND model=?",
                    (path, model),
                ).fetchone()
                if row and abs(row[0] - mtime) < 1e-6 and row[1] == size:
                    found[path] = np.frombuffer(row[3], dtype=np.float32, count=row[2]).copy()
        return found

    def put_embeddings(
        self, rows: Iterable[tuple[str, float, int, np.ndarray]], model: str
    ) -> None:
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO embeddings(path, model, mtime, size, dim, vector)"
                " VALUES (?,?,?,?,?,?)",
                [
                    (p, model, m, s, int(v.shape[0]), np.asarray(v, dtype=np.float32).tobytes())
                    for p, m, s, v in rows
                ],
            )
            self._conn.commit()

    # ------------------------------------------------------------------ extracts
    def get_extract(self, path: str, mtime: float, size: int, mode: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT mtime, size, mode, payload FROM extracts WHERE path=?", (path,)
            ).fetchone()
        if row and abs(row[0] - mtime) < 1e-6 and row[1] == size and row[2] == mode:
            return json.loads(row[3])
        return None

    def put_extract(self, path: str, mtime: float, size: int, mode: str, payload: dict) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO extracts(path, mtime, size, mode, payload) VALUES (?,?,?,?,?)",
                (path, mtime, size, mode, json.dumps(payload)),
            )
            self._conn.commit()

    def clear_caches(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM embeddings")
            self._conn.execute("DELETE FROM extracts")
            self._conn.commit()

    # ------------------------------------------------------------------ operations
    def save_operation(self, op_id: str, created: float, kind: str, target: str,
                       status: str, manifest: dict) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO operations(id, created, kind, target, status, manifest)"
                " VALUES (?,?,?,?,?,?)",
                (op_id, created, kind, target, status, json.dumps(manifest)),
            )
            self._conn.commit()

    def load_operation(self, op_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT manifest FROM operations WHERE id=?", (op_id,)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def list_operations(self, limit: int = 200) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT manifest FROM operations ORDER BY created DESC LIMIT ?", (limit,)
            ).fetchall()
        return [json.loads(r[0]) for r in rows]

    # ------------------------------------------------------------------ settings
    def get_setting(self, key: str, default: Any = None) -> Any:
        with self._lock:
            row = self._conn.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set_setting(self, key: str, value: Any) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO settings(key, value) VALUES (?,?)", (key, json.dumps(value))
            )
            self._conn.commit()
