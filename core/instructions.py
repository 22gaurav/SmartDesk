"""Natural-language organization instructions: schema, validation and a rule parser.

An instruction such as "create one folder for all my receipts and another for
document images" becomes a list of ``Operation`` objects. Operations are plain data:
they describe *which* files go *where* and are turned into a preview by
``core.planner``. Nothing here (and nothing an LLM returns) can run a command or
touch the file system.

Two parsers produce operations:

* ``parse_instruction``: a deterministic parser for the common phrasings (create,
  put/move, merge, rename, keep/do not move, organize by year, separate A and B).
  It is instant and needs no model.
* ``integrations.local_llm`` asks a small local LLM for the same JSON when the
  rule parser does not understand a clause. Its output is checked by
  ``validate_operations`` against ``OPERATIONS_SCHEMA`` before use.
"""
from __future__ import annotations

import fnmatch
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from core.folder_namer import validate_name

OPS = ("create_group", "exclude", "merge_groups", "rename_group", "split_group")
SPLIT_BY = ("year", "month", "type", "personal_work", "custom")

# Concepts a selector can name. The description is shown to the LLM.
CATEGORIES: dict[str, str] = {
    "document": "documents: PDFs, Word files, text notes, spreadsheets, presentations",
    "pdf": "PDF files",
    "spreadsheet": "spreadsheets and CSV files",
    "presentation": "slide decks",
    "text": "plain text and Markdown notes",
    "image": "any image or picture",
    "photo": "camera or phone photos",
    "screenshot": "screenshots",
    "document_image": "images of paper documents: scans, photographed receipts, IDs, forms",
    "receipt": "receipts, invoices, bills and payment confirmations (PDFs or images)",
    "resume": "resumes and CVs",
    "code": "source code files and scripts",
    "application": "applications, programs, installers and software projects the user made",
    "project": "software project folders (contain .git, package.json, pyproject.toml ...)",
    "archive": "zip and other compressed archives",
    "video": "video files",
    "audio": "music and audio recordings",
    "folder": "existing folders",
    "shortcut": "shortcuts and links",
}

DEFAULT_NAMES = {
    "document": "Documents", "pdf": "PDFs", "spreadsheet": "Spreadsheets",
    "presentation": "Presentations", "text": "Notes", "image": "Images", "photo": "Photos",
    "screenshot": "Screenshots", "document_image": "Document Images", "receipt": "Receipts",
    "resume": "Resumes", "code": "Code", "application": "Applications", "project": "Projects",
    "archive": "Archives", "video": "Videos", "audio": "Audio", "folder": "Folders",
    "shortcut": "Shortcuts",
}

# Phrase -> concept. Longer phrases are tried first.
CONCEPT_ALIASES: dict[str, str] = {}
for _concept, _phrases in {
    "application": ["applications i made", "applications i built", "applications i created",
                    "apps i made", "apps i built", "apps i created", "apps i wrote",
                    "programs i made", "programs i wrote", "software i made", "my applications",
                    "my apps", "my programs", "applications", "application", "apps", "app",
                    "programs", "software", "installers", "executables", "projects i made",
                    "things i built"],
    "project": ["projects", "project folders", "software projects", "code projects",
                "repositories", "repos"],
    "receipt": ["receipts", "receipt", "invoices", "invoice", "bills", "bill",
                "payment receipts", "purchase receipts", "transaction receipts",
                "payment confirmations", "transactions"],
    "document_image": ["document images", "images of documents", "document photos",
                       "photos of documents", "scanned documents", "scans", "scanned images",
                       "scanned copies", "scanned files", "doc images", "document scans",
                       "pictures of documents", "id cards", "id documents"],
    "screenshot": ["screenshots", "screenshot", "screen shots", "screen captures", "snips"],
    "photo": ["photos", "photographs", "pictures", "pics", "camera photos", "phone photos"],
    "image": ["images", "image files", "graphics"],
    "resume": ["resumes", "resume", "cvs", "cv", "curriculum vitae", "job applications"],
    "document": ["documents", "docs", "office files", "paperwork", "document files"],
    "pdf": ["pdfs", "pdf files", "pdf documents"],
    "spreadsheet": ["spreadsheets", "excel files", "excel sheets", "sheets", "csv files"],
    "presentation": ["presentations", "slides", "slide decks", "powerpoints", "decks"],
    "text": ["notes", "text files", "markdown files"],
    "code": ["code", "source code", "code files", "scripts", "source files", "programming files",
             "coding", "coding files", "programming", "programming stuff", "my code"],
    "archive": ["archives", "zip files", "zips", "compressed files"],
    "video": ["videos", "movies", "video files", "recordings", "screen recordings"],
    "audio": ["music", "songs", "audio", "audio files", "sound files", "podcasts"],
    "folder": ["folders", "existing folders", "directories"],
    "shortcut": ["shortcuts", "links", "aliases"],
}.items():
    for _p in _phrases:
        CONCEPT_ALIASES[_p] = _concept

EXT_ALIASES: dict[str, list[str]] = {
    "python": ["py", "pyw", "ipynb"], "jupyter": ["ipynb"], "notebook": ["ipynb"],
    "notebooks": ["ipynb"], "javascript": ["js", "mjs", "cjs", "jsx"],
    "typescript": ["ts", "tsx"], "java": ["java"], "c++": ["cpp", "cc", "hpp", "cxx"],
    "c#": ["cs"], "go": ["go"], "rust": ["rs"], "ruby": ["rb"], "swift": ["swift"],
    "kotlin": ["kt"], "shell": ["sh", "zsh", "bash"], "html": ["html", "htm"],
    "css": ["css", "scss"], "sql": ["sql"], "r": ["r"], "matlab": ["m", "mat"],
    "word": ["doc", "docx"], "excel": ["xls", "xlsx", "csv"], "powerpoint": ["ppt", "pptx"],
    "pdf": ["pdf"], "markdown": ["md", "markdown"], "json": ["json"], "yaml": ["yaml", "yml"],
    "zip": ["zip"], "mp3": ["mp3"], "mp4": ["mp4"], "jpeg": ["jpg", "jpeg"], "jpg": ["jpg", "jpeg"],
    "png": ["png"], "heic": ["heic"], "svg": ["svg"], "csv": ["csv"], "text": ["txt"],
    "latex": ["tex", "bib"], "dmg": ["dmg"], "exe": ["exe"], "installer": ["exe", "msi", "dmg", "pkg"],
}

STOP = {"all", "the", "my", "of", "any", "every", "files", "file", "items", "item", "some",
        "those", "these", "that", "which", "i", "have", "a", "an", "and", "in", "this",
        "folder", "on", "desktop", "here", "from", "type", "kind", "kinds", "types", "our",
        "to", "for", "about", "with", "at", "by", "related", "me", "we", "is", "are"}

_NAME_MAX = 50

WORK_WORDS = {"job", "work", "office", "my job", "work related", "job related", "office related",
              "professional", "business", "company", "career"}
WORK_KEYWORDS = {"job", "work", "office", "offer", "salary", "payslip", "appointment",
                 "employment", "company", "meeting", "client", "project", "report", "resume"}
PERSONAL_WORDS_SEL = {"personal", "private", "home", "family", "personal life"}
PERSONAL_KEYWORDS = {"personal", "family", "home", "travel", "trip", "hotel", "ticket",
                     "medical", "passport", "aadhaar", "bank", "insurance"}


@dataclass
class Selector:
    """Which items an operation applies to. Empty fields are ignored."""

    categories: list[str] = field(default_factory=list)
    extensions: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    name_patterns: list[str] = field(default_factory=list)
    description: str = ""

    def is_empty(self) -> bool:
        return not (self.categories or self.extensions or self.keywords or self.name_patterns
                    or self.description.strip())

    def label(self) -> str:
        if self.description:
            return self.description
        parts = [CATEGORIES.get(c, c).split(":")[0] for c in self.categories]
        parts += [f".{e} files" for e in self.extensions]
        parts += [f"“{k}”" for k in self.keywords]
        parts += self.name_patterns
        return ", ".join(parts) or "files"

    def matches_name(self, filename: str) -> bool:
        low = filename.lower()
        return any(fnmatch.fnmatch(low, p.lower()) for p in self.name_patterns)


@dataclass
class Operation:
    op: str
    name: str = ""                         # create: folder; rename: new name; merge: result
    match: Selector = field(default_factory=Selector)
    groups: list[str] = field(default_factory=list)   # merge sources / rename+split target
    by: str = ""                           # split_group: year|month|type|personal_work|custom
    subgroups: list[dict] = field(default_factory=list)   # [{"name", "description"}]
    source: str = ""                       # the user's words, for the preview
    seq: int = 0                           # later operations take priority
    batch: int = 0                         # operations from one instruction share a batch

    def describe(self) -> str:
        if self.op == "create_group":
            return f"Folder “{self.name}”: {self.match.label()}"
        if self.op == "exclude":
            return f"Leave in place: {self.match.label()}"
        if self.op == "merge_groups":
            into = f" into “{self.name}”" if self.name else ""
            return f"Merge {', '.join(f'“{g}”' for g in self.groups)}{into}"
        if self.op == "rename_group":
            return f"Rename “{self.groups[0]}” to “{self.name}”"
        if self.op == "split_group":
            what = self.groups[0] if self.groups else self.match.label()
            if self.by == "personal_work" or self.by == "custom":
                names = " / ".join(s["name"] for s in self.subgroups)
                return f"Separate {what} into {names}"
            return f"Organize {what} by {self.by}"
        return self.op

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Operation":
        d = dict(d)
        d["match"] = Selector(**(d.get("match") or {}))
        return cls(**d)


# ----------------------------------------------------------------------------- schema
OPERATIONS_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "operations": {
            "type": "array",
            "maxItems": 12,
            "items": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": list(OPS)},
                    "name": {"type": "string"},
                    "groups": {"type": "array", "items": {"type": "string"}},
                    "categories": {"type": "array",
                                   "items": {"type": "string", "enum": list(CATEGORIES)}},
                    "extensions": {"type": "array", "items": {"type": "string"}},
                    "keywords": {"type": "array", "items": {"type": "string"}},
                    "description": {"type": "string"},
                    "by": {"type": "string", "enum": [""] + list(SPLIT_BY)},
                    "subgroups": {
                        "type": "array",
                        "items": {"type": "object",
                                  "properties": {"name": {"type": "string"},
                                                 "description": {"type": "string"}},
                                  "required": ["name", "description"]}},
                },
                "required": ["op", "name", "groups", "categories", "extensions", "keywords",
                             "description", "by", "subgroups"],
            },
        },
    },
    "required": ["operations"],
}

_EXT_RE = re.compile(r"^[a-z0-9+#]{1,12}$")


def _clean_str(value: Any, limit: int = 120) -> str:
    if not isinstance(value, str):
        return ""
    value = re.sub(r"[\x00-\x1f\x7f]", " ", value)
    return re.sub(r"\s+", " ", value).strip()[:limit]


def _clean_list(value: Any, limit: int = 20, item_limit: int = 60) -> list[str]:
    if not isinstance(value, list):
        return []
    out = []
    for v in value[:limit]:
        s = _clean_str(v, item_limit)
        if s and s not in out:
            out.append(s)
    return out


def _folder_name(value: Any) -> str:
    """A safe single folder name, or ''."""
    text = re.sub(r"\.{2,}|[/\\]", " ", _clean_str(value, _NAME_MAX))
    return validate_name(text) or ""


def validate_operations(data: Any, seq_start: int = 0, source: str = ""
                        ) -> tuple[list[Operation], list[str]]:
    """Check LLM (or any untrusted) output against the schema.

    Returns (valid operations, problems). Invalid operations are dropped, never
    "repaired" into something the user did not ask for.
    """
    problems: list[str] = []
    if isinstance(data, dict):
        items = data.get("operations")
    else:
        items = data
    if not isinstance(items, list):
        return [], ["Response has no 'operations' list"]
    ops: list[Operation] = []
    for i, raw in enumerate(items[:12]):
        if not isinstance(raw, dict):
            problems.append(f"Operation {i + 1} is not an object")
            continue
        op = raw.get("op")
        if op not in OPS:
            problems.append(f"Operation {i + 1}: unknown op {op!r}")
            continue
        cats = [c for c in _clean_list(raw.get("categories")) if c in CATEGORIES]
        exts = []
        for e in _clean_list(raw.get("extensions")):
            e = e.lower().lstrip("*").lstrip(".")
            if _EXT_RE.match(e):
                exts.append(e)
        sel = Selector(categories=cats, extensions=exts,
                       keywords=[k.lower() for k in _clean_list(raw.get("keywords"), 12, 40)],
                       name_patterns=[p for p in _clean_list(raw.get("name_patterns"), 8, 60)
                                      if "/" not in p and "\\" not in p],
                       description=_clean_str(raw.get("description"), 160))
        name = _folder_name(raw.get("name"))
        groups = _clean_list(raw.get("groups"), 8, _NAME_MAX)
        if op == "rename_group" and not name and len(groups) == 2:
            groups, name = groups[:1], _folder_name(groups[1])     # ["Old", "New"]
        by = raw.get("by") or ""
        subs = []
        for s in (raw.get("subgroups") or [])[:6] if isinstance(raw.get("subgroups"), list) else []:
            if isinstance(s, dict) and _folder_name(s.get("name")):
                subs.append({"name": _folder_name(s.get("name")),
                             "description": _clean_str(s.get("description"), 160)})
        o = Operation(op, name, sel, groups, by if by in SPLIT_BY else "", subs,
                      source, seq_start + i, seq_start)
        err = _check(o)
        if err:
            problems.append(f"Operation {i + 1} ({op}): {err}")
            continue
        ops.append(o)
    return ops, problems


def _check(o: Operation) -> str:
    if o.op == "create_group":
        if o.match.is_empty() and o.name:
            # Small models sometimes name the folder but leave its selector empty:
            # read the folder name itself as the description ("Receipts" -> receipts).
            o.match = phrase_to_selector(o.name)
        if o.match.is_empty():
            return "no files described"
        if not o.name:
            o.name = default_name(o.match)
        return "" if o.name else "no valid folder name"
    if o.op == "exclude":
        return "no files described" if o.match.is_empty() else ""
    if o.op == "merge_groups":
        return "" if len(o.groups) >= 2 or (o.groups and o.name) else "needs two groups"
    if o.op == "rename_group":
        return "" if o.groups and o.name else "needs a group and a new name"
    if o.op == "split_group":
        if o.by not in SPLIT_BY:
            return "unknown split"
        if not o.groups and o.match.is_empty():
            return "nothing to split"
        if o.by in ("personal_work", "custom") and len(o.subgroups) < 2:
            if o.by == "personal_work":
                base = (o.groups[0] if o.groups else default_name(o.match)) or "Documents"
                o.subgroups = personal_work_subgroups(base)
            else:
                return "needs at least two subgroups"
        return ""
    return "unknown op"


def default_name(sel: Selector) -> str:
    if set(sel.keywords) == WORK_KEYWORDS:
        return "Work"
    if set(sel.keywords) == PERSONAL_KEYWORDS:
        return "Personal"
    for c in sel.categories:
        if c in DEFAULT_NAMES:
            return DEFAULT_NAMES[c]
    if sel.description:
        return _folder_name(_title(sel.description))
    if sel.keywords:
        return _folder_name(_title(" ".join(sel.keywords[:3])))
    if sel.extensions:
        return _folder_name(f"{sel.extensions[0].upper()} Files")
    return ""


def personal_work_subgroups(base: str) -> list[dict]:
    noun = base if base.lower() not in ("documents", "docs", "files") else "Documents"
    return [{"name": _folder_name(f"Personal {noun}") or "Personal",
             "description": "personal life: family, home, health, bank, insurance, travel, "
                            "hobbies, ID documents, personal letters"},
            {"name": _folder_name(f"Office {noun}") or "Office",
             "description": "work and office: company, employer, meetings, clients, projects, "
                            "reports, contracts, salary, business invoices"}]


def _title(text: str) -> str:
    small = {"and", "or", "of", "for", "the", "a", "an", "to", "in", "on"}
    words = text.split()
    return " ".join(w if (w.lower() in small and i) else (w[:1].upper() + w[1:])
                    for i, w in enumerate(words))


# ----------------------------------------------------------------------------- parsing
def phrase_to_selector(phrase: str) -> Selector:
    """'all my receipts' -> Selector(categories=['receipt']); 'python files' -> extensions."""
    raw = _clean_str(phrase, 160)
    text = raw.lower().strip(" .,!?:;\"'“”")
    text = re.sub(r"^(?:all|any|every|each)\s+(?:of\s+)?", "", text)
    text = re.sub(r"^(?:the|my|our)\s+", "", text)
    text = re.sub(r"\s+(?:here|on (?:the|my) desktop|in (?:this|the|my) "
                  r"(?:folder|directory|desktop|document|place|location))$", "", text)
    text = re.sub(r"^(?:all|the|my|our)\s+", "", text)
    # "coding things", "job stuff", "work related files": the filler word adds nothing.
    text = re.sub(r"\s+(?:things|stuff|items|related stuff|related things|related files|"
                  r"related documents|related)$", "", text).strip() or text
    text = text.strip()
    if text in WORK_WORDS:
        return Selector(keywords=sorted(WORK_KEYWORDS), description="work, job and office files")
    if text in PERSONAL_WORDS_SEL:
        return Selector(keywords=sorted(PERSONAL_KEYWORDS), description="personal and family files")
    for phrase_ in sorted(CONCEPT_ALIASES, key=len, reverse=True):
        if re.fullmatch(rf"(?:my\s+|the\s+|all\s+)?{re.escape(phrase_)}(?:\s+files?)?", text):
            concept = CONCEPT_ALIASES[phrase_]
            sel = Selector(categories=[concept], description=raw if concept in (
                "application", "receipt", "document_image", "resume") else "")
            if concept == "application":
                sel.categories = ["application", "project"]
            return sel
    # "python files", ".py files", "png and jpg files", "files ending in .txt"
    exts: list[str] = []
    for tok in re.findall(r"\.?[a-z0-9+#]+", text):
        t = tok.lstrip(".")
        if t in EXT_ALIASES:
            exts += EXT_ALIASES[t]
        elif tok.startswith(".") and _EXT_RE.match(t):
            exts.append(t)
    if exts and re.search(r"\bfiles?\b|^\.\w+|\bscripts?\b|\bnotebooks?\b|\bdocuments?\b", text):
        return Selector(extensions=sorted(set(exts)))
    # Concept followed by a qualifier: "photos of my trip to goa", "receipts from amazon"
    for phrase_ in sorted(CONCEPT_ALIASES, key=len, reverse=True):
        m = re.match(rf"^{re.escape(phrase_)}\s+(?:of|from|about|for|related to|with|on|at)\s+(.+)$",
                     text)
        if m:
            qualifier = [w for w in re.findall(r"[a-z0-9]+", m.group(1)) if w not in STOP]
            concept = CONCEPT_ALIASES[phrase_]
            cats = ["application", "project"] if concept == "application" else [concept]
            return Selector(categories=cats, keywords=qualifier[:4], description=raw)
    # Concept with a qualifier: "tax receipts", "office documents", "vacation photos"
    for phrase_ in sorted(CONCEPT_ALIASES, key=len, reverse=True):
        m = re.search(rf"\b{re.escape(phrase_)}$", text)
        if m and m.start() > 0:
            qualifier = [w for w in re.findall(r"[a-z0-9]+", text[:m.start()]) if w not in STOP]
            concept = CONCEPT_ALIASES[phrase_]
            return Selector(categories=[concept], keywords=qualifier[:4], description=raw)
    words = [w for w in re.findall(r"[a-z0-9]+", text) if w not in STOP and len(w) > 1]
    if "*" in text or "?" in text:
        return Selector(name_patterns=[text.strip()])
    return Selector(keywords=words[:6], description=raw)


@dataclass
class ParseResult:
    operations: list[Operation]
    unparsed: list[str]


_QUOTE = "\"'“”‘’"
_NAME = rf"[{_QUOTE}]?(?P<name>[^{_QUOTE},;]+?)[{_QUOTE}]?"


def split_clauses(text: str) -> list[str]:
    text = _clean_str(text, 2000)
    text = re.sub(r"^(?:please|pls|kindly|can you|could you)\s+", "", text, flags=re.I)
    text = re.sub(r"^(?:in|for|inside)\s+(?:this|the|my)\s+(?:folder|desktop|directory)\s*,?\s*",
                  "", text, flags=re.I)
    text = re.sub(r"\b(?:in|inside|from)\s+(?:this|the|my)\s+(?:folder|directory|desktop|document)\b",
                  "", text, flags=re.I)
    text = re.sub(r"\s{2,}", " ", text)
    parts = re.split(r"\s*(?:;|\.(?:\s+|$)|\n)\s*", text)
    out: list[str] = []
    for p in parts:
        p = p.strip(" ,.")
        if not p:
            continue
        # "..., another for X, and another for Y" / "... and one more for X"
        sub = re.split(r",?\s*(?:and\s+)?(?:then\s+)?(?<!\bin )(?<!\binto )(?<!\binside )(?=\b(?:another|one more|a third|a second|"
                       r"also (?:create|make|put|move|keep)|then (?:create|make|put|move))\b)"
                       r"|,?\s+(?:and|but)\s+(?:then\s+|also\s+|please\s+)?(?=(?:do\s*n[o']?t|don'?t|"
                       r"never|keep|leave|exclude|ignore|rename|merge|combine|organi[sz]e|sort|"
                       r"put|move|create|make|group|separate)\b)",
                       p, flags=re.I)
        for piece in sub:
            out += re.split(r"(?<=\bfolder)(?:\s*,\s*(?:and\s+)?|\s+and\s+)(?:then\s+)?", piece,
                            flags=re.I)
        out = [x for x in out if x.strip(" ,.")]
    return [x.strip(" ,.") for x in out]


def _parse_clause(clause: str, seq: int) -> list[Operation]:
    c = clause.strip()
    low = c.lower()

    def op(kind: str, **kw) -> Operation:
        return Operation(kind, source=clause, seq=seq, **kw)

    # rename
    m = re.match(rf"^(?:rename|call)\s+(?:the\s+)?[{_QUOTE}]?(?P<old>[^{_QUOTE}]+?)[{_QUOTE}]?"
                 rf"(?:\s+(?:folder|group))?\s+(?:to|as|into)\s+{_NAME}(?:\s+(?:folder|group))?$",
                 c, re.I)
    if m and _folder_name(m["name"]):
        return [op("rename_group", name=_folder_name(m["name"]), groups=[m["old"].strip()])]
    # merge
    m = re.match(r"^(?:merge|combine|join)\s+(?:the\s+)?(?P<a>.+?)\s+(?:and|with|&)\s+(?:the\s+)?"
                 r"(?P<b>.+?)(?:\s+(?:folders?|groups?))?(?:\s+(?:into|as)\s+(?:one\s+)?(?:folder\s+)?"
                 rf"(?:called\s+|named\s+)?{_NAME})?$", c, re.I)
    if m:
        a = re.sub(r"\s+(?:folders?|groups?)$", "", m["a"].strip(), flags=re.I)
        bs = [x.strip() for x in re.split(r",\s*|\s+and\s+", m["b"]) if x.strip()]
        groups = [a] + bs
        return [op("merge_groups", groups=groups,
                   name=_folder_name(m["name"]) if m["name"] else "")]
    # exclusions
    m = (re.match(r"^(?:do\s*n[o']?t|don'?t|never|please don'?t)\s+(?:move|touch|organi[sz]e|"
                  r"group|change|include)\s+(?P<what>.+?)$", c, re.I)
         or re.match(r"^(?:keep|leave)\s+(?P<what>.+?)\s+(?:outside(?:\s+(?:of\s+)?(?:all\s+|any\s+)?"
                     r"(?:the\s+)?folders?)?|out(?:side)? of (?:all |any )?(?:the )?folders?|"
                     r"where (?:they|it) (?:are|is)|in place|alone|on the desktop|loose|"
                     r"unchanged|as (?:they are|is)|untouched|ungrouped)$", c, re.I)
         or re.match(r"^(?:exclude|ignore|skip)\s+(?P<what>.+?)$", c, re.I))
    if m:
        what = re.sub(r"\s+(?:at all|anywhere|from (?:any|all) (?:folders?|groups?))$", "",
                      m["what"], flags=re.I)
        return [op("exclude", match=phrase_to_selector(what))]
    # organize X by year/month/type
    m = re.match(r"^(?:organi[sz]e|sort|group|arrange|split|file|put)\s+(?:the\s+|my\s+|all\s+)*"
                 r"(?P<what>.+?)\s+(?:by|per|into)\s+(?:the\s+)?(?:their\s+)?(?:folders?\s+(?:by|per)\s+)?"
                 r"(?P<by>year|month|type|file type|date)s?(?:\s+folders?)?$", c, re.I)
    if m:
        by = {"date": "year", "file type": "type"}.get(m["by"].lower(), m["by"].lower())
        what = m["what"].strip()
        return [op("split_group", groups=[what], by=by, match=phrase_to_selector(what))]
    # separate A and B (X)
    m = re.match(r"^(?:separate|split|divide|distinguish)\s+(?:the\s+|my\s+)?(?P<a>.+?)\s+"
                 r"(?:and|from|vs\.?|versus)\s+(?:the\s+|my\s+)?(?P<b>.+?)$", c, re.I)
    if m:
        a, b = m["a"].strip(), m["b"].strip()
        b_words = b.split()
        noun = b_words[-1] if len(b_words) > 1 else ""
        if not noun:
            noun = "documents"
        work_words = {"office", "work", "business", "job", "professional", "company"}
        pers_words = {"personal", "private", "home", "family"}
        al, bl = a.lower().split()[0], b_words[0].lower()
        if {al, bl} & work_words and {al, bl} & pers_words:
            target = noun
            subs = personal_work_subgroups(_title(noun))
            # Keep the user's own words for the two folders.
            first = a if len(a.split()) > 1 else f"{a} {noun}"
            names = [_folder_name(_title(first)), _folder_name(_title(b))]
            if al in work_words:            # "separate office and personal documents"
                names = names[::-1]
            for s, n in zip(subs, names):
                s["name"] = n or s["name"]
            return [op("split_group", groups=[target], by="personal_work", subgroups=subs,
                       match=phrase_to_selector(target))]
        a_full = a if len(a.split()) > 1 or not noun else f"{a} {noun}"
        return [op("create_group", name=_folder_name(_title(a_full)), match=phrase_to_selector(a_full)),
                op("create_group", name=_folder_name(_title(b)), match=phrase_to_selector(b))]
    # put/move X into Y
    m = re.match(r"^(?:also\s+|then\s+)?(?:put|move|place|collect|gather|send|file)\s+(?:all\s+)?"
                 r"(?:of\s+)?(?:the\s+|my\s+)?(?P<what>.+?)\s+(?:in|into|inside|under|to)\s+"
                 r"(?:a\s+|the\s+|one\s+|its own\s+|their own\s+)?(?:new\s+|separate\s+|single\s+)?"
                 r"(?:folder\s+)?(?:called\s+|named\s+)?" + _NAME + r"(?:\s+folder)?$", c, re.I)
    if m:
        name = m["name"].strip()
        generic = name.lower() in ("folder", "a folder", "one folder", "its own folder",
                                   "their own folder", "own folder", "separate folder", "one")
        sel = phrase_to_selector(m["what"])
        return [op("create_group", match=sel,
                   name=default_name(sel) if generic else _folder_name(name))]
    # create a folder (called Y) for X / another for X
    m = re.match(r"^(?:also\s+|then\s+)?(?:create|make|add|build|set up|i want|i need|we need)?\s*"
                 r"(?:one|a|an|another|one more|a second|a third|a new|new|separate)?\s*"
                 r"(?:new\s+|separate\s+)?(?:folder|one|group|directory)?\s*"
                 r"(?:(?:called|named)\s+" + _NAME + r"\s+)?"
                 r"(?:for|with|containing|holding|of|to hold|that (?:has|contains|holds)|"
                 r"which (?:has|contains|holds))\s+(?P<what>.+?)"
                 r"(?:\s*,?\s+(?:called|named)\s+[" + _QUOTE + r"]?(?P<name2>[^" + _QUOTE +
                 r",;]+?)[" + _QUOTE + r"]?)?$", c, re.I)
    if m and re.match(r"^(?:also\s+|then\s+)?(?:create|make|add|build|set up|i want|i need|we need|"
                      r"one|a |an |another|new|separate|folder|group|directory)", low):
        what = m["what"]
        sel = phrase_to_selector(what)
        name = _folder_name(m["name"] or m["name2"] or "") or default_name(sel)
        return [op("create_group", name=name, match=sel)]
    # "I want my images in one folder", "document images in another folder",
    # "all the coding things to be in 1 folder (called Code)"
    m = re.match(r"^(?:(?:i|we)\s+(?:want|would like|need)\s+(?:to\s+(?:have|keep|put|see)\s+)?|"
                 r"(?:please\s+)?(?:put|keep|have)\s+)?(?P<what>.+?)\s+"
                 r"(?:(?:to\s+be|should\s+be|should\s+go|to\s+go|go|goes|are|will\s+be|be)\s+)?"
                 r"(?:in|into|inside|under)\s+(?:(?:a|one|1|another|an other|one more|a single|"
                 r"single|a separate|separate|its own|their own|its|a new|new|different|"
                 r"a different|second|third|fourth|the second|the third)\s+)+"
                 r"(?:new\s+|separate\s+)?folder"
                 r"(?:\s*,?\s*(?:called|named)\s+" + _NAME + r")?$", c, re.I)
    if m:
        sel = phrase_to_selector(m["what"])
        name = _folder_name(m["name"] or "") or default_name(sel)
        return [op("create_group", name=name, match=sel)]
    # group X together
    m = re.match(r"^(?:group|collect|gather|bundle)\s+(?:all\s+)?(?:the\s+|my\s+)?(?P<what>.+?)"
                 r"(?:\s+together)?(?:\s+in(?:to)?\s+(?:one|a)\s+folder)?$", c, re.I)
    if m:
        sel = phrase_to_selector(m["what"])
        return [op("create_group", name=default_name(sel), match=sel)]
    return []


def parse_instruction(text: str, seq_start: int = 0) -> ParseResult:
    """Deterministic parser for common phrasings. Unknown clauses are returned."""
    ops: list[Operation] = []
    unparsed: list[str] = []
    for clause in split_clauses(text):
        parsed = _parse_clause(clause, seq_start + len(ops))
        valid = [o for o in parsed if not _check(o)]
        if valid:
            ops += valid
        else:
            unparsed.append(clause)
    for i, o in enumerate(ops):
        o.seq = seq_start + i
        o.batch = seq_start
    return ParseResult(ops, unparsed)
