"""Shared fixtures: every test gets an isolated data dir and temp folders.

No test touches the real Desktop or the user's Application Support folder.
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("SMARTDESK_DATA_DIR", tempfile.mkdtemp(prefix="smartdesk-test-"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def data_dir(tmp_path_factory, monkeypatch):
    d = tmp_path_factory.mktemp("appdata")
    monkeypatch.setenv("SMARTDESK_DATA_DIR", str(d))
    return d


@pytest.fixture
def db(data_dir):
    from storage.database import Database

    database = Database(data_dir / "test.sqlite3")
    yield database
    database.close()


@pytest.fixture
def undo(db, data_dir):
    from core.undo_manager import UndoManager

    return UndoManager(db, data_dir / "manifests")


class TopicEmbedder:
    """Deterministic fake embedder: one axis per topic word found in the text."""

    model_version = "fake-topic-v1"
    cacheable = True
    TOPICS = ["resume", "invoice", "transformer", "screenshot", "travel", "recipe"]

    def __init__(self):
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        out = np.zeros((len(texts), len(self.TOPICS) + 1), dtype=np.float32)
        for i, t in enumerate(texts):
            low = t.lower()
            for j, topic in enumerate(self.TOPICS):
                if topic in low:
                    out[i, j] = 1.0
            out[i, -1] = 0.15      # small shared component
            out[i, i % len(self.TOPICS)] += 0.05   # tiny per-file noise
        return out / np.linalg.norm(out, axis=1, keepdims=True)


@pytest.fixture
def topic_embedder():
    return TopicEmbedder()
