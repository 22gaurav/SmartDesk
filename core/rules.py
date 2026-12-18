"""Match files against instruction selectors (deterministic first, then embeddings).

Scoring for one selector and one item, 0 = no match, up to 1:

1. Hard constraints: listed categories / extensions / name patterns. If any are given,
   the item must satisfy at least one of them.
2. Keywords refine: the item must mention one (name 1.0, content 0.7), or be
   semantically close to the description.
3. Description only (no hard constraints, no keywords): cosine similarity between the
   item embedding and the embedded description, with an absolute floor and a
   relative margin over the rest of the folder, so a vague request never sweeps up
   unrelated files.

Folders, app bundles and project folders are only ever matched by a selector that
explicitly asks for applications, projects or folders.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from core.content_extractor import Extracted, clean_filename, tokenize
from core.instructions import Selector
from core.scanner import ItemKind, ScanItem

log = logging.getLogger(__name__)

RECEIPT_WORDS = {"receipt", "receipts", "invoice", "invoices", "bill", "bills", "billing",
                 "payment", "paid", "transaction", "transactions", "order", "purchase",
                 "refund", "gst", "vat", "subtotal", "total", "amount", "due", "tax",
                 "txn", "upi", "booking", "confirmation", "statement", "fees", "fee"}
RECEIPT_NAME_WORDS = {"receipt", "receipts", "invoice", "invoices", "bill", "bills",
                      "payment", "transaction", "transactions", "txn", "order", "purchase",
                      "refund", "fee", "fees", "challan", "gst"}
DOC_IMAGE_WORDS = {"scan", "scanned", "document", "doc", "receipt", "invoice", "id", "aadhaar",
                   "aadhar", "pan", "passport", "license", "licence", "certificate", "marksheet",
                   "sign", "signature", "form", "bill", "card", "page", "letter", "copy"}
RESUME_WORDS = {"resume", "cv", "curriculum", "vitae", "biodata"}
SCREENSHOT_WORDS = {"screenshot", "screen", "screenshots", "snip", "cleanshot", "capture"}
DOC_CATS = {"pdf", "document", "text", "spreadsheet", "presentation"}
FILE_LIKE = {ItemKind.FILE, ItemKind.SHORTCUT, ItemKind.BUNDLE}
DIR_CONCEPTS = {"application", "project", "folder"}

SEMANTIC_FLOOR = 0.40          # MiniLM query-to-file cosine for "clearly about this"
SEMANTIC_MARGIN = 0.12         # above the folder's median similarity to the query
LEXICAL_FLOOR = 0.18           # same for the TF-IDF fallback (scores run lower)


@dataclass
class RuleContext:
    """Everything the matcher may look at. Built once per analysis."""

    items: list[ScanItem]
    extracts: list[Extracted]
    emb: np.ndarray | None = None                 # aligned with items, L2-normalised
    encode: Callable[[list[str]], np.ndarray] | None = None   # same space as emb
    lexical: bool = False
    ocr: Callable[[ScanItem], str] | None = None   # lazy OCR for document images
    _tokens: list[set[str]] = field(default_factory=list, repr=False)
    _text: list[str] = field(default_factory=list, repr=False)
    _ocr_done: dict[int, str] = field(default_factory=dict, repr=False)
    made_by_user: bool = False                    # set while scoring "apps I made"

    def __post_init__(self) -> None:
        self._tokens = [set(tokenize(clean_filename(it.name))) |
                        set(re.findall(r"[a-z]+", it.name.lower())) for it in self.items]
        self._text = [f"{ex.title} {ex.text} {' '.join(ex.keywords)}".lower()
                      for ex in self.extracts]

    def name_tokens(self, i: int) -> set[str]:
        return self._tokens[i]

    def content(self, i: int) -> str:
        return self._text[i] + " " + self._ocr_done.get(i, "")

    def meta(self, i: int) -> dict:
        return self.extracts[i].metadata if i < len(self.extracts) else {}

    def doc_score(self, i: int) -> float:
        try:
            return float(self.meta(i).get("doc_score", 0) or 0)
        except ValueError:
            return 0.0

    def ocr_text(self, i: int) -> str:
        """OCR an image once, only when a rule needs it."""
        if i not in self._ocr_done:
            self._ocr_done[i] = (self.ocr(self.items[i]) if self.ocr else "").lower()
        return self._ocr_done[i]


# ----------------------------------------------------------------------------- concepts
VENDOR_BUNDLE_PREFIXES = ("com.apple.", "com.microsoft.", "com.google.", "org.mozilla.",
                          "com.adobe.", "com.spotify.", "us.zoom.", "com.tinyspeck.",
                          "com.hnc.", "com.brave.", "com.operasoftware.", "net.whatsapp.",
                          "com.jetbrains.", "com.docker.", "com.anaconda.", "com.github.")
MADE_RE = re.compile(r"\b(i|we)\s+(made|built|created|wrote|developed|coded)\b|\bmy own\b",
                     re.IGNORECASE)


def _vendor_app(it: ScanItem) -> bool:
    """True for a third-party app bundle (by its bundle identifier)."""
    plist = it.path / "Contents" / "Info.plist"
    try:
        import plistlib

        with open(plist, "rb") as fh:
            ident = str(plistlib.load(fh).get("CFBundleIdentifier", ""))
    except Exception:
        return False
    return ident.lower().startswith(VENDOR_BUNDLE_PREFIXES)


def _is_image(it: ScanItem) -> bool:
    return it.category in ("image", "screenshot")


def concept_score(concept: str, i: int, ctx: RuleContext) -> float:
    it = ctx.items[i]
    toks = ctx.name_tokens(i)
    if it.kind == ItemKind.ALIAS:
        return 0.0
    is_dir = it.kind in (ItemKind.FOLDER, ItemKind.APPLICATION)
    if is_dir and concept not in DIR_CONCEPTS:
        return 0.0
    if concept == "document":
        return 1.0 if it.category in DOC_CATS else 0.0
    if concept in ("pdf", "spreadsheet", "presentation", "text", "code", "archive", "video",
                   "audio"):
        return 1.0 if it.category == concept else 0.0
    if concept == "image":
        return 1.0 if _is_image(it) else 0.0
    if concept == "screenshot":
        return 1.0 if it.category == "screenshot" or (
            _is_image(it) and toks & SCREENSHOT_WORDS) else 0.0
    if concept == "photo":
        if it.category != "image" or it.ext in ("svg", "psd", "ai", "sketch", "fig"):
            return 0.0
        if ctx.meta(i).get("camera") == "yes" or ctx.meta(i).get("Make"):
            return 1.0
        if toks & DOC_IMAGE_WORDS or ctx.doc_score(i) >= 0.6:
            return 0.0
        return 0.8 if it.ext in ("jpg", "jpeg", "heic", "heif", "png", "webp") else 0.5
    if concept == "document_image":
        if not _is_image(it) or it.category == "screenshot":
            return 0.0
        if toks & DOC_IMAGE_WORDS:
            return 1.0
        ds = ctx.doc_score(i)
        return 0.9 if ds >= 0.6 else (0.6 if ds >= 0.5 else 0.0)
    if concept == "receipt":
        if is_dir:
            return 0.0
        if toks & RECEIPT_NAME_WORDS:
            return 1.0
        if it.category in DOC_CATS:
            hits = {w for w in RECEIPT_WORDS if re.search(rf"\b{w}\b", ctx.content(i))}
            strong = hits & {"receipt", "invoice", "subtotal", "gst", "vat", "paid",
                             "transaction"}
            if len(hits) >= 3 and strong:
                return 0.85
            return 0.0
        if _is_image(it) and it.category != "screenshot" and ctx.doc_score(i) >= 0.5:
            # A photographed or scanned page: read it (OCR) only now that it matters.
            text = ctx.ocr_text(i)
            hits = {w for w in RECEIPT_WORDS if re.search(rf"\b{w}\b", text)}
            return 0.85 if len(hits) >= 2 else 0.0
        return 0.0
    if concept == "resume":
        if toks & RESUME_WORDS:
            return 1.0
        if it.category in DOC_CATS:
            content = ctx.content(i)
            hits = sum(1 for w in ("experience", "education", "skills", "resume", "projects",
                                   "objective", "internship", "linkedin") if w in content)
            return 0.8 if hits >= 3 else 0.0
        return 0.0
    if concept == "application":
        if it.kind == ItemKind.APPLICATION:
            return 0.0 if ctx.made_by_user and _vendor_app(it) else 1.0
        if it.category == "executable":
            return 1.0
        if it.kind == ItemKind.FOLDER and it.is_protected:
            return 0.9                          # a software project folder
        if it.kind == ItemKind.BUNDLE and it.path.suffix in (".xcodeproj", ".xcworkspace"):
            return 0.9
        return 0.0
    if concept == "project":
        return 1.0 if it.kind == ItemKind.FOLDER and it.is_protected else 0.0
    if concept == "folder":
        return 1.0 if it.kind == ItemKind.FOLDER else 0.0
    if concept == "shortcut":
        return 1.0 if it.kind == ItemKind.SHORTCUT else 0.0
    return 0.0


# ----------------------------------------------------------------------------- scoring
def _keyword_score(keywords: list[str], i: int, ctx: RuleContext) -> float:
    if not keywords:
        return 0.0
    toks = ctx.name_tokens(i)
    name_low = ctx.items[i].name.lower()
    best = 0.0
    for k in keywords:
        k = k.lower()
        if k in toks or (len(k) >= 4 and k in name_low):
            return 1.0
        if re.search(rf"\b{re.escape(k)}\b", ctx.content(i)):
            best = 0.7
    return best


def semantic_scores(text: str, ctx: RuleContext) -> np.ndarray | None:
    """Cosine similarity of every item to ``text`` (None without an encoder)."""
    if ctx.encode is None or ctx.emb is None or not len(ctx.items) or not text.strip():
        return None
    try:
        q = ctx.encode([text])
    except Exception as exc:              # never let a model problem break the preview
        log.warning("query embedding failed: %s", exc)
        return None
    if q is None or q.shape[-1] != ctx.emb.shape[1]:
        return None
    return (ctx.emb @ q.reshape(-1)).astype(np.float32)


def _semantic_match(sims: np.ndarray, ctx: RuleContext) -> np.ndarray:
    floor = LEXICAL_FLOOR if ctx.lexical else SEMANTIC_FLOOR
    margin = SEMANTIC_MARGIN * (0.6 if ctx.lexical else 1.0)
    median = float(np.median(sims)) if len(sims) > 4 else 0.0
    ok = (sims >= floor) & (sims >= median + margin)
    return np.where(ok, np.clip(0.5 + (sims - floor), 0.5, 0.95), 0.0)


def score_selector(sel: Selector, ctx: RuleContext) -> np.ndarray:
    n = len(ctx.items)
    scores = np.zeros(n, dtype=np.float32)
    if n == 0 or sel.is_empty():
        return scores
    hard = bool(sel.categories or sel.extensions or sel.name_patterns)
    ctx.made_by_user = bool(MADE_RE.search(sel.description or ""))
    wants_dirs = bool(set(sel.categories) & DIR_CONCEPTS)
    exts = {e.lower() for e in sel.extensions}
    sem = None
    if sel.description and (sel.keywords or not hard):
        sem = semantic_scores(sel.description + (" " + " ".join(sel.keywords)
                                                  if sel.keywords else ""), ctx)
    sem_ok = _semantic_match(sem, ctx) if sem is not None else None
    for i, it in enumerate(ctx.items):
        if it.kind == ItemKind.ALIAS:
            continue
        if it.kind not in FILE_LIKE and not wants_dirs:
            continue
        s = 0.0
        if hard:
            if sel.categories:
                s = max(s, max(concept_score(c, i, ctx) for c in sel.categories))
            if exts and it.ext in exts and it.kind in FILE_LIKE:
                s = max(s, 1.0)
            if sel.name_patterns and sel.matches_name(it.name):
                s = max(s, 1.0)
            if s <= 0:
                continue
            if sel.keywords:
                kw = _keyword_score(sel.keywords, i, ctx)
                if kw <= 0 and not (sem_ok is not None and sem_ok[i] > 0):
                    continue
                s = min(s, max(kw, float(sem_ok[i]) if sem_ok is not None else 0.0))
        else:
            kw = _keyword_score(sel.keywords, i, ctx)
            s = max(kw, float(sem_ok[i]) if sem_ok is not None else 0.0)
        scores[i] = s
    return scores


def describe_match(sel: Selector, i: int, ctx: RuleContext) -> str:
    """One-line reason shown in the preview tooltip."""
    it = ctx.items[i]
    for c in sel.categories:
        if concept_score(c, i, ctx) > 0:
            return f"matches {c.replace('_', ' ')}"
    if it.ext in sel.extensions:
        return f".{it.ext} file"
    if sel.keywords and _keyword_score(sel.keywords, i, ctx) > 0:
        return "mentions " + ", ".join(sel.keywords[:3])
    return "similar in meaning"
