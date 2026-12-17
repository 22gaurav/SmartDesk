"""User-adjustable settings, persisted in the SQLite settings table."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields

from storage.database import Database

# Aggressiveness presets adjust the base similarity threshold and how strict
# the cohesion checks are. Values are starting points, not tuned optima.
AGGRESSIVENESS = {
    "Conservative": {"threshold_delta": +0.07, "cohesion_delta": +0.05, "min_group_delta": 1},
    "Balanced": {"threshold_delta": 0.0, "cohesion_delta": 0.0, "min_group_delta": 0},
    "Aggressive": {"threshold_delta": -0.10, "cohesion_delta": -0.07, "min_group_delta": 0},
}

LAYOUT_STYLES = ["Clean", "Category", "Compact", "Balanced"]
NAMING_PROVIDERS = ["Keywords (offline)", "Ollama (local)", "OpenAI (cloud)"]


@dataclass
class Settings:
    top_k: int = 10
    similarity_threshold: float = 0.65
    min_group_size: int = 2
    aggressiveness: str = "Balanced"
    scan_mode: str = "Smart"              # "Smart" or "Quick"
    recursive: bool = False
    sample_existing_folders: bool = True
    numpy_cutoff: int = 300               # below this many files use NumPy instead of FAISS
    max_chars: int = 2000                 # text extracted per file
    pdf_pages: int = 3
    naming_provider: str = "Keywords (offline)"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    openai_model: str = "gpt-4.1-mini"
    cloud_naming_enabled: bool = False
    layout_style: str = "Clean"
    theme: str = "System"                 # System / Light / Dark
    demo_mode: bool = False
    pinned_icons: list[str] | None = None

    @classmethod
    def load(cls, db: Database) -> "Settings":
        stored = db.get_setting("settings", {}) or {}
        known = {f.name for f in fields(cls)}
        s = cls(**{k: v for k, v in stored.items() if k in known})
        if s.pinned_icons is None:
            s.pinned_icons = []
        return s

    def save(self, db: Database) -> None:
        db.set_setting("settings", asdict(self))

    def effective(self) -> tuple[float, float, int]:
        """Return (similarity threshold, cohesion threshold, min group size)."""
        preset = AGGRESSIVENESS.get(self.aggressiveness, AGGRESSIVENESS["Balanced"])
        threshold = min(0.95, max(0.2, self.similarity_threshold + preset["threshold_delta"]))
        cohesion = min(0.95, max(0.15, threshold - 0.05 + preset["cohesion_delta"]))
        min_group = max(2, self.min_group_size + preset["min_group_delta"])
        return threshold, cohesion, min_group
