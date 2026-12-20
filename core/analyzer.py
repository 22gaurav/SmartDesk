"""End-to-end analysis pipeline (read-only with respect to the target folder).

scan -> rules -> extract (lazy, cached) -> embed (cached, batched) -> planner
(user rules first, then embedding clusters) -> names -> proposal.
Each stage is timed separately; model cold start is reported on its own.

``replan`` re-runs only the planner with new instructions, reusing the scan,
extracted text and embeddings held in memory, so editing a plan in plain language
takes milliseconds plus at most one short LLM call.
"""
from __future__ import annotations

import dataclasses

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from core import content_extractor as cx
from core.clustering import match_existing_folders
from core.embedder import (EmbeddingRequest, LexicalEmbedder, SentenceTransformerEmbedder,
                           embed_with_cache, has_full_cache, normalize)
from core.folder_namer import ClusterSummary, assign_names
from core.instructions import Operation
from core.organizer import ProposedGroup
from core.planner import ClusterParams, Corpus, Planner
from core.scanner import ItemKind, ScanItem, ScanResult, scan_directory
from core.settings import Settings
from core.undo_manager import fingerprint as fs_fingerprint
from storage.database import Database

log = logging.getLogger(__name__)

# Lexical (hashing) similarities run lower than MiniLM cosine similarities for
# the same degree of relatedness, so the threshold is shifted for that embedder.
LEXICAL_THRESHOLD_SHIFT = -0.45
EXTRACT_VERSION = "v2"          # bump when extracted metadata changes (v2: image features)

COARSE = {"pdf": "Documents", "document": "Documents", "text": "Documents",
          "spreadsheet": "Documents", "presentation": "Documents", "image": "Media",
          "screenshot": "Media", "video": "Media", "audio": "Media", "code": "Code",
          "archive": "Archives", "executable": "Applications", "other": "Other"}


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
    corpus: Corpus | None = field(default=None, repr=False)
    operations: list[Operation] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)          # what each rule did
    excluded: dict[str, str] = field(default_factory=dict)  # path -> why it stays
    reasons: dict[str, str] = field(default_factory=dict)   # path -> why it is in its group
    params: ClusterParams | None = field(default=None, repr=False)
    base_warnings: list[str] = field(default_factory=list)  # from scanning/embedding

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
            st = SentenceTransformerEmbedder(batch_size=16 if self.settings.low_memory_mode else 32)
            if smart or has_full_cache(requests, st.model_version, self.db):
                return st
        elif smart:
            warnings.append("sentence-transformers is not installed; using lexical similarity.")
        return LexicalEmbedder()

    def _extract_all(self, files: list[ScanItem], smart: bool, progress: Progress,
                     cancel) -> list[cx.Extracted]:
        """Bounded extraction with a SQLite cache; uncached files run in a small pool."""
        mode = (f"{'smart' if smart else 'quick'}:{self.settings.max_chars}:"
                f"{self.settings.pdf_pages}:{EXTRACT_VERSION}")
        out: list[cx.Extracted | None] = [None] * len(files)
        todo: list[int] = []
        for i, item in enumerate(files):
            if item.kind != ItemKind.FILE:
                out[i] = cx.Extracted(keywords=cx.top_keywords(cx.clean_filename(item.name)))
                continue
            cached = self.db.get_extract(str(item.path), item.mtime, item.size, mode)
            if cached is not None:
                out[i] = cx.Extracted.from_dict(cached)
            else:
                todo.append(i)
        workers = 2 if self.settings.low_memory_mode else min(4, (os.cpu_count() or 2))
        max_chars, pages = self.settings.max_chars, self.settings.pdf_pages
        done = 0
        # Bounded parallelism: at most ``workers`` files are open at any moment.
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for start in range(0, len(todo), 32):
                self._check(cancel)
                chunk = todo[start:start + 32]
                results = pool.map(lambda i: cx.extract(files[i], smart=smart,
                                                        max_chars=max_chars, pdf_pages=pages),
                                   chunk)
                for i, ex in zip(chunk, results):
                    out[i] = ex
                    self.db.put_extract(str(files[i].path), files[i].mtime, files[i].size,
                                        mode, ex.to_dict())
                done += len(chunk)
                progress("Reading file contents", 0.1 + 0.3 * done / max(1, len(todo)))
        return [e or cx.Extracted() for e in out]

    def _params(self, lexical: bool) -> ClusterParams:
        s = self.settings
        threshold, cohesion, min_group = s.effective()
        if lexical:
            threshold += LEXICAL_THRESHOLD_SHIFT
            cohesion += LEXICAL_THRESHOLD_SHIFT
        return ClusterParams(s.top_k, threshold, cohesion, min_group, s.numpy_cutoff)

    def _llm(self):
        s = self.settings
        if s.llm_backend == "Off":
            return None
        try:
            from integrations.local_llm import make_local_llm

            llm = make_local_llm(s)
            if llm is not None and llm.available()[0]:
                return llm
            # No model file yet: use Ollama if it is running with a chat model.
            from integrations.local_llm import find_ollama_model

            model = find_ollama_model(s.ollama_url, s.ollama_model)
            if model:
                alt = dataclasses.replace(s, llm_backend="Ollama", ollama_model=model)
                llm = make_local_llm(alt)
                if llm is not None and llm.available()[0]:
                    return llm
        except Exception as exc:
            log.info("local LLM unavailable: %s", exc)
        return None

    def _helpers(self, warnings: list[str]):
        """(decider, namer) for the planner; the LLM loads only if one is called."""
        llm = self._llm()
        decider = llm.decide if llm else None
        namer = llm.name_clusters if llm and self.settings.naming_provider == "Local LLM" else None
        if self.settings.naming_provider == "Local LLM" and not llm:
            warnings.append("Local LLM naming is selected but no local model is available; "
                            "used keyword names.")
        return decider, namer

    # ------------------------------------------------------------------ main entry
    def analyze(self, target: Path, smart: bool | None = None, recursive: bool | None = None,
                progress: Progress | None = None, cancel: Callable[[], bool] | None = None,
                operations: list[Operation] | None = None) -> AnalysisResult:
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
        top_dirs = [i for i in scan.items if "/" not in i.relative.replace("\\", "/")
                    and i.kind in (ItemKind.FOLDER, ItemKind.APPLICATION, ItemKind.BUNDLE,
                                   ItemKind.SHORTCUT)]
        # Candidates: loose files first, then top-level folders / apps / shortcuts. Only user
        # rules can move the latter; automatic grouping only ever moves loose files.
        items = files + top_dirs
        if scan.errors:
            warnings.extend(f"{p}: {e}" for p, e in scan.errors[:5])

        t = time.perf_counter()
        extracts = self._extract_all(items, smart, progress, cancel)
        timings["extraction"] = time.perf_counter() - t

        reps = [cx.build_representation(f, e, include_content=smart) for f, e in zip(items, extracts)]
        requests = [EmbeddingRequest(str(f.path), f.mtime, f.size, r) for f, r in zip(items, reps)]
        self._check(cancel)
        progress("Generating embeddings", 0.45)
        embedder = self._pick_embedder(smart, requests, warnings)
        t = time.perf_counter()
        emb = np.zeros((0, 1), dtype=np.float32)
        try:
            if isinstance(embedder, SentenceTransformerEmbedder) and items:
                embedder.load()
                timings["model_load"] = SentenceTransformerEmbedder.last_load_seconds \
                    if SentenceTransformerEmbedder.last_load_was_cold else 0.0
            t = time.perf_counter()
            if items:
                emb, new = embed_with_cache(requests, embedder, self.db)
                timings["embedded_new"] = float(new)
        except Exception as exc:
            if isinstance(embedder, LexicalEmbedder):
                raise
            warnings.append(f"Embedding model unavailable ({exc}); using lexical similarity.")
            embedder = LexicalEmbedder()
            emb, _ = embed_with_cache(requests, embedder, self.db) if items else (emb, 0)
        timings["embedding"] = time.perf_counter() - t
        lexical = isinstance(embedder, LexicalEmbedder)
        encode = self._query_encoder(embedder, reps)

        existing = {i.name for i in scan.items if "/" not in i.relative.replace("\\", "/")}
        corpus = Corpus(Path(target), items, extracts, emb, encode, lexical, existing,
                        {i.name.lower(): i.path for i in scan.items
                         if i.kind == ItemKind.FOLDER and "/" not in i.relative.replace("\\", "/")
                         and not i.is_protected},
                        self._ocr if s.ocr_enabled else None)
        fingerprints = {}
        for f in items:
            if f.kind == ItemKind.FILE:
                fingerprints[str(f.path)] = {"size": f.size, "mtime": f.mtime, "inode": f.inode}
            else:
                fingerprints[str(f.path)] = fs_fingerprint(f.path)
        result = AnalysisResult(Path(target), scan, files, [], [], [], fingerprints, timings,
                                embedder.model_version, "none", warnings, corpus,
                                params=self._params(lexical))
        self._check(cancel)
        progress("Grouping files", 0.7)
        self.replan(result, operations or [])
        progress("Done", 1.0)
        timings["total"] = sum(v for k, v in timings.items()
                               if k not in ("embedded_new", "llm"))
        return result

    @staticmethod
    def _ocr(item: ScanItem) -> str:
        from core.image_features import ocr_text

        return ocr_text(item.path)

    def _query_encoder(self, embedder, reps: list[str]):  # noqa: ARG002
        """Embed instruction text in the same space as the files."""
        if getattr(embedder, "cacheable", True):
            return lambda texts: normalize(embedder.encode(list(texts)))
        # Corpus-fitted TF-IDF: project the query with the vocabulary fitted on the files.
        return lambda texts: embedder.transform(list(texts))

    def replan(self, result: AnalysisResult, operations: list[Operation]) -> AnalysisResult:
        """Rebuild groups for new instructions without rescanning or re-embedding."""
        corpus = result.corpus
        if not result.base_warnings:
            result.base_warnings = list(result.warnings)
        warnings = list(result.base_warnings)
        t = time.perf_counter()
        decider, namer = self._helpers(warnings) if (operations or
                                                     self.settings.naming_provider == "Local LLM") \
            else (None, None)
        planner = Planner(corpus, result.params, decider, namer)
        outcome = planner.plan(operations)
        result.timings["naming"] = outcome.naming_seconds
        result.timings["clustering"] = time.perf_counter() - t - outcome.naming_seconds
        # Suggest existing folders for automatic groups (never used without approval).
        folder_idx = [i for i, it in enumerate(corpus.items)
                      if it.kind == ItemKind.FOLDER and not it.is_protected]
        auto = [g for g in outcome.groups if g.origin == "auto"]
        if auto and folder_idx and len(corpus.emb):
            index = {str(it.path): i for i, it in enumerate(corpus.items)}
            fe = corpus.emb[folder_idx]
            from core.clustering import Cluster

            clusters = []
            for g in auto:
                m = [index[str(f)] for f in g.files if str(f) in index]
                c = corpus.emb[m].mean(axis=0)
                clusters.append(Cluster(m, g.confidence, c / (np.linalg.norm(c) or 1.0)))
            for g, match in zip(auto, match_existing_folders(clusters, fe, result.params.threshold)):
                if match is not None:
                    g.existing_match = corpus.items[folder_idx[match]].path
        result.groups = outcome.groups
        result.ungrouped = outcome.ungrouped
        result.summaries = outcome.summaries
        result.backend = outcome.backend
        result.operations = list(operations)
        result.notes = outcome.notes
        result.excluded = outcome.excluded
        result.reasons = outcome.reasons
        if outcome.ambiguous and not decider:
            warnings.append(f"{outcome.ambiguous} file(s) matched more than one requested "
                            "folder; the closest match was used (no local LLM available).")
        if outcome.unsure:
            warnings.append(f"{outcome.unsure} file(s) could not be sorted confidently and stay "
                            "where they are" + ("" if decider else
                                                " (a local LLM can decide these)") + ".")
        if outcome.llm_decisions:
            result.notes.append(f"Local LLM decided {outcome.llm_decisions} ambiguous file(s)")
        result.warnings = warnings
        return result

    def rename_with_llm(self, result: AnalysisResult, llm_names: dict[str, str]) -> None:
        """Apply (validated) LLM names to the automatic groups of a result."""
        existing = {i.name for i in result.scan.items if "/" not in i.relative}
        existing |= {g.name for g in result.groups if g.origin == "rule"}
        names = assign_names(result.summaries, llm_names, existing)
        for g in result.groups:
            if g.origin == "auto" and g.gid in names:
                g.name = names[g.gid]


def layout_group_for(item: ScanItem, group_names: dict[str, str]) -> str:
    """Label used to place an icon spatially."""
    if item.kind in (ItemKind.APPLICATION, ItemKind.ALIAS, ItemKind.SHORTCUT):
        return "Applications"
    if item.kind == ItemKind.FOLDER:
        return "Folders"
    return group_names.get(str(item.path)) or COARSE.get(item.category, "Other")
