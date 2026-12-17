"""End-to-end analysis pipeline (read-only with respect to the target folder).

scan -> extract -> embed (cached) -> neighbours/cluster -> name -> proposal
Each stage is timed separately; model cold start is reported on its own.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from core import content_extractor as cx
from core.clustering import cluster_embeddings, match_existing_folders
from core.embedder import (EmbeddingRequest, LexicalEmbedder, SentenceTransformerEmbedder,
                           embed_with_cache, has_full_cache)
from core.folder_namer import ClusterSummary, assign_names, summarize_clusters
from core.organizer import ProposedGroup
from core.scanner import ItemKind, ScanItem, ScanResult, scan_directory
from core.settings import Settings
from storage.database import Database

log = logging.getLogger(__name__)

# Lexical (hashing) similarities run lower than MiniLM cosine similarities for
# the same degree of relatedness, so the threshold is shifted for that embedder.
LEXICAL_THRESHOLD_SHIFT = -0.45

COARSE = {"pdf": "Documents", "document": "Documents", "text": "Documents",
          "spreadsheet": "Documents", "presentation": "Documents", "image": "Media",
          "screenshot": "Media", "video": "Media", "audio": "Media", "code": "Code",
          "archive": "Archives", "other": "Other"}


class Cancelled(Exception):
    pass


@dataclass
class AnalysisResult:
    target: Path
    scan: ScanResult
    files: list[ScanItem]
    groups: list[ProposedGroup]
    ungrouped: list[ScanItem]
    summaries: list[ClusterSummary]
    fingerprints: dict[str, dict]
    timings: dict[str, float] = field(default_factory=dict)
    embedder: str = ""
    backend: str = ""
    warnings: list[str] = field(default_factory=list)

    def group_of(self) -> dict[str, str]:
        """Map file path -> proposed group name."""
        return {str(f): g.name for g in self.groups for f in g.files}


Progress = Callable[[str, float], None]


class Analyzer:
    def __init__(self, db: Database, settings: Settings,
                 embedder_factory: Callable[[str], object] | None = None) -> None:
        self.db = db
        self.settings = settings
        self._embedder_factory = embedder_factory

    # ------------------------------------------------------------------ helpers
    def _check(self, cancel: Callable[[], bool] | None) -> None:
        if cancel and cancel():
            raise Cancelled()

    def _pick_embedder(self, smart: bool, requests: list[EmbeddingRequest],
                       warnings: list[str]):
        if self._embedder_factory:
            return self._embedder_factory("smart" if smart else "quick")
        if SentenceTransformerEmbedder.is_installed():
            st = SentenceTransformerEmbedder()
            if smart or has_full_cache(requests, st.model_version, self.db):
                return st
        elif smart:
            warnings.append("sentence-transformers is not installed; using lexical similarity.")
        return LexicalEmbedder()

    def _extract_all(self, files: list[ScanItem], smart: bool, progress: Progress,
                     cancel) -> list[cx.Extracted]:
        mode = f"{'smart' if smart else 'quick'}:{self.settings.max_chars}:{self.settings.pdf_pages}"
        out = []
        for i, item in enumerate(files):
            self._check(cancel)
            cached = self.db.get_extract(str(item.path), item.mtime, item.size, mode)
            if cached is not None:
                out.append(cx.Extracted.from_dict(cached))
            else:
                ex = cx.extract(item, smart=smart, max_chars=self.settings.max_chars,
                                pdf_pages=self.settings.pdf_pages)
                self.db.put_extract(str(item.path), item.mtime, item.size, mode, ex.to_dict())
                out.append(ex)
            if i % 10 == 0:
                progress("Reading file contents", 0.1 + 0.3 * i / max(1, len(files)))
        return out

    # ------------------------------------------------------------------ main entry
    def analyze(self, target: Path, smart: bool | None = None, recursive: bool | None = None,
                progress: Progress | None = None, cancel: Callable[[], bool] | None = None
                ) -> AnalysisResult:
        s = self.settings
        smart = (s.scan_mode == "Smart") if smart is None else smart
        recursive = s.recursive if recursive is None else recursive
        progress = progress or (lambda *_: None)
        timings: dict[str, float] = {}
        warnings: list[str] = []

        t = time.perf_counter()
        progress("Scanning", 0.02)
        scan = scan_directory(Path(target), recursive=recursive,
                              sample_folders=s.sample_existing_folders, cancel=cancel)
        timings["scan"] = time.perf_counter() - t
        files = scan.files()
        folders = [f for f in scan.folders() if "/" not in f.relative and not f.is_protected]
        if scan.errors:
            warnings.extend(f"{p}: {e}" for p, e in scan.errors[:5])

        t = time.perf_counter()
        extracts = self._extract_all(files, smart, progress, cancel)
        timings["extraction"] = time.perf_counter() - t

        reps = [cx.build_representation(f, e, include_content=smart) for f, e in zip(files, extracts)]
        requests = [EmbeddingRequest(str(f.path), f.mtime, f.size, r) for f, r in zip(files, reps)]
        self._check(cancel)
        progress("Generating embeddings", 0.45)
        embedder = self._pick_embedder(smart, requests, warnings)
        t = time.perf_counter()
        emb, folder_emb = np.zeros((0, 1)), np.zeros((0, 1))
        try:
            if isinstance(embedder, SentenceTransformerEmbedder) and files:
                embedder.load()
                timings["model_load"] = SentenceTransformerEmbedder.last_load_seconds \
                    if SentenceTransformerEmbedder.last_load_was_cold else 0.0
            t = time.perf_counter()
            if files:
                emb, new = embed_with_cache(requests, embedder, self.db)
                timings["embedded_new"] = float(new)
        except Exception as exc:
            if isinstance(embedder, LexicalEmbedder):
                raise
            warnings.append(f"Embedding model unavailable ({exc}); using lexical similarity.")
            embedder = LexicalEmbedder()
            emb, _ = embed_with_cache(requests, embedder, self.db) if files else (emb, 0)
        if folders and len(files):
            folder_reps = [cx.build_representation(f, cx.Extracted()) for f in folders]
            if getattr(embedder, "cacheable", True):
                folder_emb = embedder.encode(folder_reps)
            else:   # corpus-fitted embedder: files and folders must share one space
                joint = embedder.encode(reps + folder_reps)
                emb, folder_emb = joint[: len(files)], joint[len(files):]
        timings["embedding"] = time.perf_counter() - t

        self._check(cancel)
        progress("Finding similar files", 0.7)
        t = time.perf_counter()
        threshold, cohesion, min_group = s.effective()
        if isinstance(embedder, LexicalEmbedder):
            threshold += LEXICAL_THRESHOLD_SHIFT
            cohesion += LEXICAL_THRESHOLD_SHIFT
        result = cluster_embeddings(emb, k=s.top_k, threshold=threshold, cohesion=cohesion,
                                    min_group=min_group, numpy_cutoff=s.numpy_cutoff) \
            if len(files) else None
        clusters = result.clusters if result else []
        matches = match_existing_folders(clusters, folder_emb, threshold) if clusters else []
        timings["clustering"] = time.perf_counter() - t

        self._check(cancel)
        progress("Naming folders", 0.85)
        t = time.perf_counter()
        summaries = summarize_clusters(
            [e.title + " " + e.text for e in extracts], [f.name for f in files],
            [f.category for f in files], [c.members for c in clusters],
            emb if len(files) else None)
        llm_names = None
        if summaries and s.naming_provider.startswith("Ollama"):
            from integrations.llm_client import LLMError, OllamaClient

            try:
                llm_names = OllamaClient(s.ollama_url, s.ollama_model).name_clusters(
                    [x.to_llm_dict() for x in summaries])
            except LLMError as exc:
                warnings.append(f"Ollama naming failed, used keyword names: {exc}")
        existing_names = {i.name for i in scan.items if "/" not in i.relative}
        names = assign_names(summaries, llm_names, existing_names)
        timings["naming"] = time.perf_counter() - t

        groups = []
        grouped_idx: set[int] = set()
        for c, summ, match in zip(clusters, summaries, matches):
            grouped_idx.update(c.members)
            groups.append(ProposedGroup(
                gid=summ.cluster_id, name=names[summ.cluster_id],
                files=[files[m].path for m in c.members], confidence=c.confidence,
                keywords=summ.keywords[:8],
                existing_match=folders[match].path if match is not None else None))
        ungrouped = [f for i, f in enumerate(files) if i not in grouped_idx]
        fingerprints = {str(f.path): {"size": f.size, "mtime": f.mtime, "inode": f.inode}
                        for f in files}
        progress("Done", 1.0)
        timings["total"] = sum(v for k, v in timings.items() if k not in ("embedded_new",))
        return AnalysisResult(Path(target), scan, files, groups, ungrouped, summaries,
                              fingerprints, timings, embedder.model_version,
                              result.backend if result else "none", warnings)

    def rename_with_llm(self, result: AnalysisResult, llm_names: dict[str, str]) -> None:
        """Apply (validated) LLM names to an existing result."""
        existing = {i.name for i in result.scan.items if "/" not in i.relative}
        names = assign_names(result.summaries, llm_names, existing)
        for g in result.groups:
            if g.gid in names:
                g.name = names[g.gid]


def layout_group_for(item: ScanItem, group_names: dict[str, str]) -> str:
    """Label used to place an icon spatially."""
    if item.kind in (ItemKind.APPLICATION, ItemKind.ALIAS, ItemKind.SHORTCUT):
        return "Applications"
    if item.kind == ItemKind.FOLDER:
        return "Folders"
    return group_names.get(str(item.path)) or COARSE.get(item.category, "Other")
