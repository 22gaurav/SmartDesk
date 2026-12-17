"""Shared application state passed to every view."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from core.analyzer import Analyzer
from core.demo import create_demo_desktop
from core.settings import Settings
from core.undo_manager import UndoManager
from integrations.desktop import MockFinder, desktop_dir, native_bridge, native_supported
from storage.database import Database


@dataclass
class AppContext:
    db: Database
    settings: Settings
    undo: UndoManager
    finder: object = None
    desktop: Path = field(default_factory=desktop_dir)
    demo: bool = False

    @classmethod
    def create(cls, demo: bool = False) -> "AppContext":
        db = Database()
        settings = Settings.load(db)
        ctx = cls(db=db, settings=settings, undo=UndoManager(db))
        ctx.set_demo(demo or settings.demo_mode)
        return ctx

    def set_demo(self, demo: bool, reset: bool = False) -> None:
        """Demo mode uses a generated folder and a simulated Finder/Explorer."""
        self.demo = demo
        if demo or not native_supported():
            self.demo = True
            from storage.database import cache_dir

            root = cache_dir() / "demo" / "Desktop"
            if reset or not root.exists():
                create_demo_desktop(root, reset=True)
            self.desktop = root
            self.finder = MockFinder(root)
        else:
            self.finder = native_bridge()
            self.desktop = self.finder.desktop

    def analyzer(self) -> Analyzer:
        return Analyzer(self.db, self.settings)
