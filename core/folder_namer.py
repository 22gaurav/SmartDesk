"""Folder naming: cluster keyword summaries, offline naming and name validation.

The LLM (optional) receives only the summaries built here: keywords,
a few representative filenames and a file count. Never file contents.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

import numpy as np

from core.content_extractor import STOPWORDS, clean_filename, tokenize

GENERIC_NAMES = {"misc", "miscellaneous", "other", "others", "files", "file", "folder",
                 "new folder", "untitled", "untitled folder", "stuff", "documents", "group",
                 "items", "various", "random", "unsorted", "cluster", "general"}
INVALID_CHARS = re.compile(r'[/\\:*?"<>|\x00-\x1f\x7f]')
# Windows device names are reserved with or without an extension.
RESERVED = ({".", "..", "con", "prn", "aux", "nul", "conin$", "conout$"}
            | {f"{d}{i}" for d in ("com", "lpt") for i in range(1, 10)})
MAX_NAME_LEN = 50

# Topic rules for offline naming: (name, trigger words, minimum hits).
TOPIC_RULES: list[tuple[str, set[str], int]] = [
    ("Job Applications", {"resume", "cv", "cover", "letter", "job", "application", "applicant",
                          "interview", "offer", "recruiter", "hiring", "candidate", "position",
                          "description", "experience", "employment", "career"}, 2),
    ("Screenshots", {"screenshot", "screen", "shot", "cleanshot", "capture"}, 1),
    ("Research Papers", {"paper", "research", "arxiv", "literature", "review", "thesis",
                         "abstract", "journal", "conference", "proceedings", "citation",
                         "survey", "study", "references"}, 2),
    ("Machine Learning Code", {"model", "neural", "training", "dataset", "torch", "pytorch",
                               "tensorflow", "attention", "transformer", "embedding", "layer",
                               "encoder", "decoder", "learning", "keras", "gradient"}, 2),
    ("Finance and Receipts", {"invoice", "receipt", "bill", "tax", "payment", "bank",
                              "statement", "salary", "payslip", "budget", "expense",
                              "expenses", "transaction", "refund", "order"}, 2),
    ("Travel Plans", {"travel", "flight", "ticket", "booking", "itinerary", "hotel", "boarding",
                      "trip", "visa", "passport", "airline", "reservation"}, 2),
    ("Coursework", {"lecture", "assignment", "homework", "course", "syllabus", "exam", "quiz",
                    "semester", "tutorial", "lab", "notes", "midterm"}, 2),
    ("Meeting Notes", {"meeting", "minutes", "agenda", "standup", "sync", "retro"}, 2),
    ("Legal Documents", {"contract", "agreement", "nda", "legal", "terms", "lease", "policy",
                         "clause"}, 2),
    ("Photos", {"photo", "iphone", "camera", "vacation", "holiday", "family", "portrait"}, 2),
]

CATEGORY_SUFFIX = {
    "code": "Code", "screenshot": "Screenshots", "image": "Images", "video": "Videos",
    "audio": "Audio", "archive": "Archives", "presentation": "Presentations",
    "spreadsheet": "Spreadsheets", "pdf": "Documents", "document": "Documents",
    "text": "Notes",
}


@dataclass
class ClusterSummary:
    cluster_id: int
    keywords: list[str]
    representative_files: list[str]
    file_count: int
    dominant_category: str

    def to_llm_dict(self) -> dict:
        """The exact data shared with an LLM – metadata only."""
        return {"cluster_id": self.cluster_id, "keywords": self.keywords,
                "representative_files": self.representative_files,
                "file_count": self.file_count}


def summarize_clusters(texts: list[str], names: list[str], categories: list[str],
                       clusters: list[list[int]], embeddings: np.ndarray | None = None,
                       top_n: int = 15) -> list[ClusterSummary]:
    """Build keyword summaries with TF-IDF contrast + filename token frequency."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    summaries: list[ClusterSummary] = []
    if not clusters:
        return summaries
    docs = [f"{clean_filename(n)} {clean_filename(n)} {t}" for n, t in zip(names, texts)]
    try:
        vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                              max_features=5000, sublinear_tf=True)
        matrix = vec.fit_transform(docs)
        vocab = np.array(vec.get_feature_names_out())
        global_mean = np.asarray(matrix.mean(axis=0)).ravel()
    except ValueError:  # empty vocabulary
        matrix, vocab, global_mean = None, np.array([]), None
    for cid, members in enumerate(clusters, start=1):
        scores: Counter[str] = Counter()
        if matrix is not None and len(vocab):
            cluster_mean = np.asarray(matrix[members].mean(axis=0)).ravel()
            contrast = cluster_mean - 0.5 * global_mean      # cluster-specific terms
            for j in np.argsort(-contrast)[: top_n * 2]:
                if contrast[j] > 0:
                    scores[vocab[j]] += float(contrast[j]) * 10
        name_tokens = Counter(t for m in members for t in set(tokenize(clean_filename(names[m]))))
        for tok, count in name_tokens.items():
            if count >= 2 or len(members) <= 2:
                scores[tok] += count / len(members) * 2
        keywords = [w for w, _ in scores.most_common(top_n) if w not in STOPWORDS]
        reps = _representatives(members, names, embeddings)
        cat = Counter(categories[m] for m in members).most_common(1)[0][0]
        summaries.append(ClusterSummary(cid, keywords, reps, len(members), cat))
    return summaries


def _representatives(members: list[int], names: list[str], emb: np.ndarray | None,
                     limit: int = 4) -> list[str]:
    if emb is None or len(members) <= limit:
        return [names[m] for m in members[:limit]]
    centroid = emb[members].mean(axis=0)
    order = np.argsort(-(emb[members] @ centroid))
    return [names[members[i]] for i in order[:limit]]


def keyword_name(summary: ClusterSummary) -> str:
    """Offline, deterministic folder name from a cluster summary."""
    kw = summary.keywords
    kwset = set(kw[:12]) | {t for f in summary.representative_files
                            for t in tokenize(clean_filename(f))}
    best_rule, best_hits = None, 0
    for name, triggers, need in TOPIC_RULES:
        hits = len(kwset & triggers)
        if hits >= need and hits > best_hits:
            best_rule, best_hits = name, hits
    if best_rule == "Machine Learning Code" and summary.dominant_category != "code":
        best_rule = "Machine Learning"
    if best_rule == "Screenshots" and summary.dominant_category not in ("screenshot", "image", "video"):
        best_rule = None
    if summary.dominant_category == "screenshot":
        best_rule = "Screenshots"
    if best_rule:
        return best_rule
    words = [w for w in kw if len(w) > 2][:2]
    suffix = CATEGORY_SUFFIX.get(summary.dominant_category, "")
    if not words:
        return suffix or "Related Files"
    base = " ".join(w.capitalize() for w in words)
    if suffix and suffix.lower() not in base.lower():
        return f"{base} {suffix}"
    return base


def validate_name(name: object) -> str | None:
    """Return a safe folder name or None if the candidate is unusable."""
    if not isinstance(name, str):
        return None
    name = unicodedata.normalize("NFC", name)
    name = INVALID_CHARS.sub(" ", name)
    name = re.sub(r"\s+", " ", name).strip().strip(".").strip()
    if not name or name.lower() in RESERVED or name.split(".")[0].lower() in RESERVED or name.lower() in GENERIC_NAMES:
        return None
    if re.fullmatch(r"(group|cluster|folder|files?)\s*\d+", name, re.IGNORECASE):
        return None
    words = name.split(" ")
    if len(words) > 6:
        name = " ".join(words[:4])
    if len(name) > MAX_NAME_LEN:
        name = name[:MAX_NAME_LEN].rstrip()
    return name or None


def make_unique(name: str, taken: set[str]) -> str:
    """Avoid collisions (case-insensitive, like APFS) with existing or proposed names."""
    lowered = {t.lower() for t in taken}
    if name.lower() not in lowered:
        return name
    i = 2
    while f"{name} {i}".lower() in lowered:
        i += 1
    return f"{name} {i}"


def assign_names(summaries: list[ClusterSummary], llm_names: dict[str, str] | None,
                 existing_names: set[str]) -> dict[int, str]:
    """Combine LLM output (validated) with keyword fallback; guarantee uniqueness."""
    taken = set(existing_names)
    result: dict[int, str] = {}
    for s in summaries:
        candidate = validate_name((llm_names or {}).get(str(s.cluster_id)))
        if candidate is None:
            candidate = validate_name(keyword_name(s)) or "Related Files"
        candidate = make_unique(candidate, taken)
        taken.add(candidate)
        result[s.cluster_id] = candidate
    return result
