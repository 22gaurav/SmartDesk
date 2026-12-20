"""Hybrid organization planner: user rules first, then embedding clusters.

Workflow (all read-only; the result is only a preview):

1. Explicit user rules (``core.instructions.Operation``) claim items. Later
   instructions win over earlier ones; within one instruction an item goes to the
   best-matching folder, and near-ties are handed to the LLM (if one is available)
   in a single batched question.
2. Remaining loose files are clustered with cached embeddings
   (``core.clustering``), near-duplicate images are kept together using perceptual
   hashes, and clusters are named from keywords (optionally the LLM).
3. Plan edits ("merge A and B", "rename X to Y", "organize receipts by year",
   "separate personal and office documents") are applied to the resulting groups.

The planner never touches the file system.
"""
from __future__ import annotations

import datetime as _dt
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from core.clustering import cluster_embeddings
from core.content_extractor import Extracted
from core.folder_namer import (CATEGORY_SUFFIX, ClusterSummary, assign_names, make_unique,
                               summarize_clusters, validate_name)
from core.image_features import hamming
from core.instructions import Operation, Selector, _title, default_name, phrase_to_selector
from core.organizer import ProposedGroup
from core.rules import RuleContext, describe_match, score_selector, semantic_scores
from core.scanner import ItemKind, ScanItem

log = logging.getLogger(__name__)

TIE_MARGIN = 0.05
NEAR_DUPLICATE_BITS = 6

PERSONAL_WORDS = {"personal", "family", "home", "health", "medical", "doctor", "bank",
                  "insurance", "passport", "aadhaar", "visa", "travel", "trip", "vacation",
                  "holiday", "wedding", "birthday", "recipe", "hobby", "rent", "lease",
                  "hotel", "flight", "itinerary", "boarding", "ticket", "grocery", "personal",
                  "school", "marksheet", "certificate", "id", "license", "kids", "mom", "dad"}
WORK_WORDS = {"work", "office", "company", "client", "meeting", "minutes", "project",
              "report", "quarterly", "q1", "q2", "q3", "q4", "proposal", "contract", "team",
              "salary", "payslip", "employer", "business", "corporate", "invoice", "agenda",
              "roadmap", "kpi", "budget", "presentation", "strategy", "hr", "onboarding"}

# Callable used for ambiguous items: (question, items, options) -> {item id: option}
Decider = Callable[[str, list[dict], list[str]], dict[str, str]]
Namer = Callable[[list[dict]], dict[str, str]]


@dataclass
class Corpus:
    target: Path
    items: list[ScanItem]                 # candidates: loose files + top-level folders/apps
    extracts: list[Extracted]
    emb: np.ndarray                       # aligned with items, L2-normalised
    encode: Callable[[list[str]], np.ndarray] | None = None
    lexical: bool = False
    existing_names: set[str] = field(default_factory=set)
    existing_folders: dict[str, Path] = field(default_factory=dict)   # lower name -> path
    ocr: Callable[[ScanItem], str] | None = None


@dataclass
class ClusterParams:
    k: int = 10
    threshold: float = 0.65
    cohesion: float = 0.6
    min_group: int = 2
    numpy_cutoff: int = 300


@dataclass
class PlanOutcome:
    groups: list[ProposedGroup]
    ungrouped: list[ScanItem]
    excluded: dict[str, str]                  # path -> reason (stays in place)
    summaries: list[ClusterSummary]           # for the auto groups (LLM renaming)
    notes: list[str]
    backend: str = "none"
    reasons: dict[str, str] = field(default_factory=dict)   # path -> why it is in its group
    ambiguous: int = 0
    llm_decisions: int = 0
    naming_seconds: float = 0.0
    unsure: int = 0


# ----------------------------------------------------------------------------- helpers
def _norm(name: str) -> str:
    n = re.sub(r"[^a-z0-9 ]+", " ", name.lower())
    n = re.sub(r"\b(the|my|folder|folders|group|groups|files)\b", " ", n)
    n = re.sub(r"\s+", " ", n).strip()
    return re.sub(r"(?<=[a-z]{3})s\b", "", n)          # receipts -> receipt


def find_groups(name: str, groups: list[ProposedGroup], strict: bool = False
                ) -> list[ProposedGroup]:
    """Groups the user means by ``name``: exact, plural-insensitive, then partial."""
    want = _norm(name)
    if not want:
        return []
    top = lambda g: g.name.split("/")[0]                       # noqa: E731
    exact = [g for g in groups if _norm(g.name) == want or _norm(top(g)) == want]
    if exact or strict:
        return exact
    words = set(want.split())
    partial = [g for g in groups if words and words <= set(_norm(g.name).split())]
    if partial:
        return partial
    return [g for g in groups if want in _norm(g.name) or _norm(g.name) in want]


def file_year(item: ScanItem, extracted: Extracted | None) -> int:
    this_year = _dt.date.today().year
    m = re.search(r"(?<!\d)(19[9]\d|20[0-4]\d)(?!\d)", item.name)
    if m and 1990 <= int(m.group(1)) <= this_year + 1:
        return int(m.group(1))
    date = (extracted.metadata.get("DateTime") if extracted else "") or ""
    m = re.match(r"(\d{4})[:\-]", date)
    if m and 1990 <= int(m.group(1)) <= this_year + 1:
        return int(m.group(1))
    return _dt.datetime.fromtimestamp(item.mtime).year


def file_month(item: ScanItem, extracted: Extracted | None) -> str:
    date = (extracted.metadata.get("DateTime") if extracted else "") or ""
    m = re.match(r"(\d{4})[:\-](\d{2})", date)
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    d = _dt.datetime.fromtimestamp(item.mtime)
    return f"{d.year}-{d.month:02d}"


# ----------------------------------------------------------------------------- planner
NARROW_CATEGORIES = {"document_image", "photo", "screenshot", "receipt", "resume", "project",
                     "application"}


def _specificity(sel) -> int:
    """2 = narrow concept, 1 = broad type or extension, 0 = free keywords only."""
    if set(sel.categories) & NARROW_CATEGORIES:
        return 2
    if sel.categories or sel.extensions:
        return 1
    return 0


class Planner:
    def __init__(self, corpus: Corpus, params: ClusterParams | None = None,
                 decider: Decider | None = None, namer: Namer | None = None) -> None:
        self.c = corpus
        self.params = params or ClusterParams()
        self.decider = decider
        self.namer = namer
        self.ctx = RuleContext(corpus.items, corpus.extracts, corpus.emb, corpus.encode,
                               corpus.lexical, corpus.ocr)
        self.notes: list[str] = []
        self.reasons: dict[str, str] = {}
        self.ambiguous = 0
        self.unsure = 0
        self.llm_decisions = 0
        self._gid = 0
        self.naming_seconds = 0.0

    def _next_gid(self) -> int:
        self._gid += 1
        return self._gid

    # -- step 1: user rules claim items ---------------------------------------
    def _claim(self, ops: list[Operation]) -> tuple[dict[int, str], dict[int, Operation]]:
        """item index -> group name ('' = excluded) and the op that decided it."""
        decided: dict[int, str] = {}
        by_op: dict[int, Operation] = {}
        claim_ops = [o for o in ops if o.op in ("create_group", "exclude")]
        for batch in sorted({o.batch for o in claim_ops}, reverse=True):
            bops = sorted((o for o in claim_ops if o.batch == batch), key=lambda o: o.seq)
            scores = np.stack([score_selector(o.match, self.ctx) for o in bops])
            ambiguous: list[tuple[int, list[int]]] = []
            for i in range(len(self.c.items)):
                if i in decided:
                    continue                          # a later instruction already decided
                col = scores[:, i]
                if col.max() <= 0:
                    continue
                order = np.argsort(-col, kind="stable")
                best = int(order[0])
                # Safety first: "keep X in place" beats a folder rule of the same
                # instruction that matches X about as well.
                keep = [int(k) for k in order if bops[k].op == "exclude"
                        and col[k] > 0 and col[best] - col[k] <= TIE_MARGIN]
                if keep:
                    best = keep[0]
                tied = [int(k) for k in order if col[k] > 0 and col[best] - col[k] <= TIE_MARGIN
                        and bops[k].op == "create_group"]
                if len(tied) > 1 and bops[best].op == "create_group":
                    # "document images" is more specific than "images": the narrower rule wins.
                    spec = [_specificity(bops[k].match) for k in tied]
                    top = max(spec)
                    narrow = [k for k, sp in zip(tied, spec) if sp == top]
                    if len(narrow) == 1:
                        best, tied = narrow[0], narrow
                    else:
                        tied = narrow
                if len(tied) > 1 and bops[best].op == "create_group":
                    best = tied[0] if best not in tied else best
                    ambiguous.append((i, tied))
                decided[i] = bops[best].name if bops[best].op == "create_group" else ""
                by_op[i] = bops[best]
                self.reasons[str(self.c.items[i].path)] = (
                    describe_match(bops[best].match, i, self.ctx) + f" · “{bops[best].source}”"
                    if bops[best].source else describe_match(bops[best].match, i, self.ctx))
            if ambiguous:
                self._resolve(ambiguous, bops, decided, by_op)
            for o in bops:
                n = sum(1 for i, op in by_op.items() if op is o)
                self.notes.append(f"{o.describe()}: {n} item(s)")
        return decided, by_op

    def _resolve(self, ambiguous, bops, decided, by_op) -> None:
        self.ambiguous += len(ambiguous)
        if not self.decider:
            return
        items = []
        for i, _ in ambiguous[:40]:
            it, ex = self.c.items[i], self.c.extracts[i]
            items.append({"id": str(i), "name": it.name, "type": it.type_label,
                          "keywords": ex.keywords[:6], "title": ex.title[:80]})
        options = sorted({bops[k].name for _, ks in ambiguous for k in ks})
        try:
            answer = self.decider("Which folder does each file belong in?", items, options)
        except Exception as exc:
            log.warning("LLM decision failed: %s", exc)
            self.notes.append(f"Local LLM unavailable for ambiguous files: {exc}")
            return
        for i, ks in ambiguous[:40]:
            choice = answer.get(str(i))
            match = [k for k in ks if bops[k].name == choice]
            if match:
                decided[i] = bops[match[0]].name
                by_op[i] = bops[match[0]]
                self.llm_decisions += 1
                self.reasons[str(self.c.items[i].path)] += " · decided by local LLM"

    # -- step 2: automatic clustering -----------------------------------------
    def _auto_cluster(self, free: list[int], taken_names: set[str]
                      ) -> tuple[list[ProposedGroup], list[ClusterSummary], str]:
        p = self.params
        if len(free) < p.min_group:
            return [], [], "none"
        sub = self.c.emb[free]
        if not self.c.lexical:
            sub = self._with_type_signal(free, sub)
        res = cluster_embeddings(sub, k=p.k, threshold=p.threshold, cohesion=p.cohesion,
                                 min_group=p.min_group, numpy_cutoff=p.numpy_cutoff)
        clusters = [list(c.members) for c in res.clusters]
        confs = [c.confidence for c in res.clusters]
        clusters, confs = self._near_duplicates(free, clusters, confs)
        import time as _time

        t0 = _time.perf_counter()
        items = [self.c.items[i] for i in free]
        extracts = [self.c.extracts[i] for i in free]
        summaries = summarize_clusters([e.title + " " + e.text for e in extracts],
                                       [f.name for f in items], [f.category for f in items],
                                       clusters, sub)
        llm_names = None
        if summaries and self.namer:
            try:
                llm_names = self.namer([s.to_llm_dict() for s in summaries])
            except Exception as exc:
                self.notes.append(f"LLM folder naming failed, used keyword names: {exc}")
        names = assign_names(summaries, llm_names, taken_names)
        groups = []
        for members, conf, summ in zip(clusters, confs, summaries):
            g = ProposedGroup(self._next_gid(), names[summ.cluster_id],
                              [items[m].path for m in members], conf, summ.keywords[:8],
                              origin="auto")
            summ.cluster_id = g.gid            # later LLM renames are keyed by group id
            groups.append(g)
        self.naming_seconds = _time.perf_counter() - t0
        return groups, summaries, res.backend

    TYPE_BUCKET = {"pdf": "doc", "document": "doc", "text": "doc", "spreadsheet": "sheet",
                   "presentation": "slides", "image": "image", "screenshot": "screenshot",
                   "code": "code", "archive": "archive", "audio": "audio", "video": "video",
                   "executable": "app"}
    TYPE_WEIGHT = 0.12

    def _with_type_signal(self, free: list[int], sub: np.ndarray) -> np.ndarray:
        """Blend a small file-type signal into the semantic vectors:
        cos' = 0.88·cos + 0.12·[same kind of file]. Screenshots and camera photos of the
        same topic then stay apart, while documents of one topic still group across
        PDF, Word and text files. Only used with MiniLM (TF-IDF thresholds are lower)."""
        buckets = []
        for i in free:
            it = self.c.items[i]
            b = self.TYPE_BUCKET.get(it.category, "other")
            if b == "image" and self.ctx.doc_score(i) >= 0.6:
                b = "docimage"
            buckets.append(b)
        names = sorted(set(buckets))
        onehot = np.zeros((len(free), len(names)), dtype=np.float32)
        for r, b in enumerate(buckets):
            onehot[r, names.index(b)] = 1.0
        w = self.TYPE_WEIGHT
        out = np.hstack([sub * np.sqrt(1 - w), onehot * np.sqrt(w)]).astype(np.float32)
        return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)

    def _near_duplicates(self, free: list[int], clusters: list[list[int]], confs: list[float]):
        """Keep near-identical images (perceptual hash) together."""
        hashes = {j: self.c.extracts[i].metadata.get("dhash", "")
                  for j, i in enumerate(free) if self.c.items[i].category in ("image", "screenshot")}
        hashes = {j: h for j, h in hashes.items() if h}
        if len(hashes) < 2:
            return clusters, confs
        member_of = {m: ci for ci, c in enumerate(clusters) for m in c}
        keys = list(hashes)
        for a_i, a in enumerate(keys):
            for b in keys[a_i + 1:]:
                if hamming(hashes[a], hashes[b]) > NEAR_DUPLICATE_BITS:
                    continue
                ca, cb = member_of.get(a), member_of.get(b)
                if ca is None and cb is None:
                    clusters.append([a, b])
                    confs.append(0.9)
                    member_of[a] = member_of[b] = len(clusters) - 1
                elif ca is None:
                    clusters[cb].append(a)
                    member_of[a] = cb
                elif cb is None:
                    clusters[ca].append(b)
                    member_of[b] = ca
        return clusters, confs

    # -- step 3: plan edits ------------------------------------------------------
    def _apply_edit(self, o: Operation, groups: list[ProposedGroup],
                    excluded: set[int]) -> list[ProposedGroup]:
        if o.op == "rename_group":
            found = find_groups(o.groups[0], groups)
            if not found:
                self.notes.append(f"No folder called “{o.groups[0]}” to rename")
                return groups
            for g in found:
                parts = g.name.split("/")
                parts[0] = o.name
                g.name = "/".join(parts)
                g.origin = "rule"
                self._retarget(g)
            self.notes.append(o.describe())
            return groups
        if o.op == "merge_groups":
            found: list[ProposedGroup] = []
            for name in o.groups:
                hits = find_groups(name, groups)
                if not hits:
                    self.notes.append(f"No folder called “{name}” to merge")
                found += [h for h in hits if h not in found]
            if len(found) < 2 and not (found and o.name):
                return groups
            keep = max(found, key=lambda g: len(g.files))
            for g in found:
                if g is not keep:
                    keep.files += g.files
                    keep.keywords = list(dict.fromkeys(keep.keywords + g.keywords))[:8]
            keep.name = o.name or keep.name.split("/")[0]
            keep.origin, keep.note = "rule", o.source
            self._retarget(keep)
            self.notes.append(f"{o.describe()} → “{keep.name}”")
            return [g for g in groups if g is keep or g not in found]
        if o.op == "split_group":
            return self._split(o, groups, excluded)
        return groups

    def _retarget(self, g: ProposedGroup) -> None:
        """A user-named folder that already exists on disk becomes the destination."""
        existing = self.c.existing_folders.get(g.name.lower()) if "/" not in g.name else None
        g.existing_match, g.use_existing = (existing, True) if existing else (None, False)

    def _split(self, o: Operation, groups: list[ProposedGroup], excluded: set[int]
               ) -> list[ProposedGroup]:
        index = {str(it.path): i for i, it in enumerate(self.c.items)}
        found = find_groups(o.groups[0], groups, strict=True) if o.groups else []
        created_for_split = False
        if not found:
            # No such folder yet: collect the described files first.
            sel = o.match if not o.match.is_empty() else phrase_to_selector(o.groups[0])
            scores = score_selector(sel, self.ctx)
            # Files already placed by an explicit folder rule keep that folder.
            ruled = {str(f) for g in groups if g.origin == "rule" for f in g.files}
            pick = [i for i in np.nonzero(scores > 0)[0] if int(i) not in excluded
                    and str(self.c.items[int(i)].path) not in ruled]
            if not pick:
                self.notes.append(f"Nothing matched “{o.groups[0] if o.groups else sel.label()}”")
                return groups
            picked = {str(self.c.items[int(i)].path) for i in pick}
            for g in groups:
                g.files = [f for f in g.files if str(f) not in picked]
            groups = [g for g in groups if g.files]
            name = default_name(sel) or _title(o.groups[0])
            parent = ProposedGroup(self._next_gid(), name,
                                   [self.c.items[int(i)].path for i in pick], 0.0,
                                   origin="rule", note=o.source)
            groups.append(parent)
            found = [parent]
            created_for_split = True
        out = [g for g in groups if g not in found]
        for parent in found:
            files = list(parent.files)
            idx = [index[str(f)] for f in files if str(f) in index]
            base = parent.name.split("/")[0]
            buckets: dict[str, list[Path]] = {}
            leftover: list[Path] = []
            if o.by in ("year", "month", "type"):
                for i in idx:
                    it, ex = self.c.items[i], self.c.extracts[i]
                    if o.by == "year":
                        key = str(file_year(it, ex))
                    elif o.by == "month":
                        key = file_month(it, ex)
                    else:
                        key = CATEGORY_SUFFIX.get(it.category, "Other Files")
                    buckets.setdefault(f"{base}/{key}", []).append(it.path)
            else:
                assignment = self._assign_subgroups(idx, o)
                for i in idx:
                    target = assignment.get(i)
                    if target:
                        buckets.setdefault(target, []).append(self.c.items[i].path)
                    else:
                        leftover.append(self.c.items[i].path)
            for name, members in sorted(buckets.items()):
                out.append(ProposedGroup(self._next_gid(), name, members, parent.confidence,
                                         parent.keywords, origin="rule", note=o.source))
            if leftover and not created_for_split:
                parent.files = leftover
                out.append(parent)
            elif leftover:
                self.notes.append(f"{len(leftover)} file(s) could not be sorted confidently "
                                  f"into {' or '.join(s['name'] for s in o.subgroups)} and "
                                  "stay where they are")
        self.notes.append(f"{o.describe()}: {sum(len(g.files) for g in out if g.note == o.source)}"
                          " file(s)")
        return out

    def _assign_subgroups(self, idx: list[int], o: Operation) -> dict[int, str]:
        subs = o.subgroups
        names = [s["name"] for s in subs]
        score = np.zeros((len(subs), len(idx)), dtype=np.float32)
        for k, s in enumerate(subs):
            sims = semantic_scores(s.get("description") or s["name"], self.ctx)
            if sims is not None and idx:
                # Compare relative to these files: some descriptions are closer to every
                # document (MiniLM bias); centring keeps the comparison fair.
                sims = sims - float(np.mean(sims[idx]))
            words = set(re.findall(r"[a-z0-9]+", (s.get("description", "") + " " + s["name"]).lower()))
            if o.by == "personal_work":
                words |= PERSONAL_WORDS if k == 0 else WORK_WORDS
            for j, i in enumerate(idx):
                toks = self.ctx.name_tokens(i)
                content = set(re.findall(r"[a-z0-9]+", self.ctx.content(i)))
                kw = 0.25 * len(toks & words) + 0.08 * len(content & words)
                score[k, j] = (float(sims[i]) if sims is not None else 0.0) + min(0.5, kw)
        out: dict[int, str] = {}
        unsure: list[int] = []
        for j, i in enumerate(idx):
            col = score[:, j]
            order = np.argsort(-col)
            if col[order[0]] <= 0.05:
                unsure.append(i)
                continue
            if len(order) > 1 and col[order[0]] - col[order[1]] < 0.03:
                unsure.append(i)
                continue
            out[i] = names[int(order[0])]
        if unsure and self.decider:
            items = [{"id": str(i), "name": self.c.items[i].name,
                      "keywords": self.c.extracts[i].keywords[:6]} for i in unsure[:40]]
            try:
                answer = self.decider(f"Sort these files into {' or '.join(names)}.", items,
                                      names + ["unsure"])
                for i in unsure[:40]:
                    if answer.get(str(i)) in names:
                        out[i] = answer[str(i)]
                        self.llm_decisions += 1
            except Exception as exc:
                self.notes.append(f"Local LLM unavailable for ambiguous files: {exc}")
        self.unsure += len([i for i in unsure if i not in out])
        return out

    # -- entry point ------------------------------------------------------------
    def plan(self, ops: list[Operation]) -> PlanOutcome:
        ops = sorted(ops, key=lambda o: o.seq)
        decided, by_op = self._claim(ops)
        excluded_idx = {i for i, name in decided.items() if name == ""}
        excluded = {str(self.c.items[i].path): f"kept in place · “{by_op[i].source}”"
                    if by_op[i].source else "kept in place by your rule" for i in excluded_idx}
        # Rule groups
        rule_groups: dict[str, ProposedGroup] = {}
        for i in sorted(decided):
            name = decided[i]
            if not name:
                continue
            key = name.lower()
            if key not in rule_groups:
                op = by_op[i]
                g = ProposedGroup(self._next_gid(), name, [], 1.0, op.match.keywords[:8],
                                  origin="rule", note=op.source)
                existing = self.c.existing_folders.get(key)
                if existing is not None:
                    g.existing_match, g.use_existing = existing, True
                rule_groups[key] = g
            g = rule_groups[key]
            if g.existing_match is not None and self.c.items[i].path == g.existing_match:
                continue                      # a folder is never moved into itself
            g.files.append(self.c.items[i].path)
        # Automatic clusters for what is left (loose files only, never folders/apps)
        free = [i for i, it in enumerate(self.c.items)
                if i not in decided and it.kind == ItemKind.FILE and it.is_movable_file]
        taken = set(self.c.existing_names) | {g.name for g in rule_groups.values()}
        auto, summaries, backend = self._auto_cluster(free, taken)
        groups = list(rule_groups.values()) + auto
        # Plan edits, oldest first, so the latest instruction has the final word.
        for o in ops:
            if o.op in ("merge_groups", "rename_group", "split_group"):
                groups = self._apply_edit(o, groups, excluded_idx)
        groups = self._finalize(groups)
        in_group = {str(f) for g in groups for f in g.files}
        ungrouped = [it for it in self.c.items
                     if it.kind == ItemKind.FILE and str(it.path) not in in_group]
        return PlanOutcome(groups, ungrouped, excluded, summaries, self.notes, backend,
                           self.reasons, self.ambiguous, self.llm_decisions, self.naming_seconds, self.unsure)

    def _finalize(self, groups: list[ProposedGroup]) -> list[ProposedGroup]:
        """Drop empty groups, merge same-named ones, make top-level names unique."""
        merged: dict[str, ProposedGroup] = {}
        for g in groups:
            if not g.files:
                continue
            parts = [validate_name(p) for p in g.name.split("/")]
            if not all(parts):
                parts = [validate_name(g.name.replace("/", " ")) or "Related Files"]
            g.name = "/".join(parts[:2])
            key = g.name.lower()
            if key in merged:
                merged[key].files += [f for f in g.files if f not in merged[key].files]
            else:
                merged[key] = g
        out = list(merged.values())
        # Automatic names never reuse an existing folder; rule names may (the folder
        # is then used as the destination, shown as "Existing folder" in the preview).
        taken = set(self.c.existing_names)
        tops: dict[str, str] = {}
        for g in out:
            top, _, rest = g.name.partition("/")
            if g.origin == "auto" and not g.use_existing:
                if top.lower() not in tops:
                    tops[top.lower()] = make_unique(top, taken)
                    taken.add(tops[top.lower()])
                top = tops[top.lower()]
            g.name = top + (f"/{rest}" if rest else "")
        out.sort(key=lambda g: (0, g.name.lower(), 0) if g.origin == "rule"
                 else (1, "", -len(g.files)))
        return out
