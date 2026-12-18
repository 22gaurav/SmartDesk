"""Lightweight, format-specific content extraction.

Every extractor reads only a bounded slice of the file (first pages, first
characters, first rows) and falls back to filename + metadata on any error.
Images get cheap thumbnail features (perceptual hash, document score). OCR is\nonly run later, on demand, when a user rule needs the text of a document image.
"""
from __future__ import annotations

import csv
import io
import re
import subprocess
import sys
import tarfile
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from core.scanner import ScanItem

STOPWORDS = set("""
a about above after again against all am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further
had has have having he her here hers herself him himself his how i if in into is it its
itself just me more most my myself no nor not now of off on once only or other our ours out
over own same she should so some such than that the their theirs them then there these they
this those through to too under until up very was we were what when where which while who
whom why will with you your yours yourself yourselves new copy final draft untitled document
file files img image dsc pdf docx doc txt md png jpg jpeg heic py js ts java cpp version
page pages null none true false return import self def class var let const from print www
http https com org net html v1 v2 v3 rev edited updated using use used also may one two
""".split())

TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z]+")
CAMEL_RE = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
DATE_RE = re.compile(r"\b(19|20)\d{2}[-_.]?\d{2}[-_.]?\d{2}\b|\b\d{1,2}[.:]\d{2}[.:]\d{2}\b")
NOISE_RE = re.compile(r"\b(copy|final|draft|v\d+|\(\d+\)|\d+)\b", re.IGNORECASE)


@dataclass
class Extracted:
    title: str = ""
    text: str = ""
    keywords: list[str] = field(default_factory=list)
    metadata: dict[str, str] = field(default_factory=dict)
    ok: bool = True
    error: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Extracted":
        return cls(**data)


def clean_filename(name: str) -> str:
    """'Transformer_Attention-v2 (1).py' -> 'Transformer Attention'."""
    stem = Path(name).stem
    stem = CAMEL_RE.sub(" ", stem)
    stem = DATE_RE.sub(" ", stem)
    stem = re.sub(r"[_\-.+=~#@,;\[\]{}()]+", " ", stem)
    stem = NOISE_RE.sub(" ", stem)
    return re.sub(r"\s+", " ", stem).strip()


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(CAMEL_RE.sub(" ", text))
            if len(t) > 2 and t.lower() not in STOPWORDS]


def top_keywords(text: str, limit: int = 8) -> list[str]:
    counts = Counter(tokenize(text))
    return [w for w, _ in counts.most_common(limit)]


# ----------------------------------------------------------------------------- extractors
def _pdf(path: Path, max_chars: int, pages: int) -> Extracted:
    import fitz  # PyMuPDF

    with fitz.open(path) as doc:
        meta = doc.metadata or {}
        parts = []
        for i in range(min(pages, doc.page_count)):
            parts.append(doc.load_page(i).get_text("text"))
            if sum(len(p) for p in parts) > max_chars:
                break
        return Extracted(title=(meta.get("title") or "").strip(),
                         text=" ".join(parts)[:max_chars],
                         metadata={"pages": str(doc.page_count),
                                   "author": meta.get("author") or ""})


def _docx(path: Path, max_chars: int, _: int) -> Extracted:
    import docx  # python-docx

    document = docx.Document(str(path))
    title = (document.core_properties.title or "").strip()
    parts, total = [], 0
    for para in document.paragraphs:
        if para.text.strip():
            if not title and para.style is not None and para.style.name.lower().startswith(("title", "heading")):
                title = para.text.strip()
            parts.append(para.text.strip())
            total += len(para.text)
            if total > max_chars:
                break
    return Extracted(title=title, text=" ".join(parts)[:max_chars])


def _pptx(path: Path, max_chars: int, _: int) -> Extracted:
    from pptx import Presentation

    prs = Presentation(str(path))
    parts: list[str] = []
    title = ""
    for slide in list(prs.slides)[:6]:
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text_frame.text.strip():
                if not title and shape == getattr(slide.shapes, "title", None):
                    title = shape.text_frame.text.strip()
                parts.append(shape.text_frame.text.strip())
    return Extracted(title=title or (prs.core_properties.title or ""),
                     text=" ".join(parts)[:max_chars],
                     metadata={"slides": str(len(prs.slides))})


def _xlsx(path: Path, max_chars: int, _: int) -> Extracted:
    import openpyxl

    wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    try:
        parts = []
        for ws in wb.worksheets[:3]:
            parts.append(f"Sheet {ws.title}:")
            for row in ws.iter_rows(max_row=8, values_only=True):
                parts.append(" ".join(str(c) for c in row[:12] if c is not None))
        return Extracted(title=wb.properties.title or "", text=" ".join(parts)[:max_chars],
                         metadata={"sheets": ", ".join(wb.sheetnames[:5])})
    finally:
        wb.close()


def _csv(path: Path, max_chars: int, _: int) -> Extracted:
    with open(path, "r", errors="replace", newline="") as fh:
        rows = []
        for i, row in enumerate(csv.reader(io.StringIO(fh.read(max_chars * 2)))):
            rows.append(" ".join(row[:15]))
            if i >= 8:
                break
    return Extracted(text=" ".join(rows)[:max_chars],
                     metadata={"columns": rows[0][:200] if rows else ""})


def _text(path: Path, max_chars: int, _: int) -> Extracted:
    with open(path, "r", errors="replace") as fh:
        text = fh.read(max_chars)
    title = ""
    for line in text.splitlines():
        if line.strip():
            title = line.strip().lstrip("#").strip()[:120]
            break
    return Extracted(title=title, text=text)


def _code(path: Path, max_chars: int, _: int) -> Extracted:
    """Keep comments, docstrings and identifiers: they describe the topic best."""
    with open(path, "r", errors="replace") as fh:
        raw = fh.read(max_chars * 2)
    comments = re.findall(r"(?:#|//|--)\s*(.+)|\"\"\"([\s\S]*?)\"\"\"|/\*([\s\S]*?)\*/", raw)
    comment_text = " ".join(" ".join(c) for c in comments)
    identifiers = re.findall(r"(?:def|class|function|import|from|struct|interface|fn|func)\s+([\w.]+)", raw)
    text = f"{comment_text} {' '.join(identifiers)} {raw[: max_chars // 2]}"
    return Extracted(text=text[:max_chars])


def _image(path: Path, _: int, __: int) -> Extracted:
    meta: dict[str, str] = {}
    try:
        from PIL import ExifTags, Image

        if path.suffix.lower() in (".heic", ".heif"):
            from pillow_heif import register_heif_opener  # optional HEIC support

            register_heif_opener()

        with Image.open(path) as img:
            meta["dimensions"] = f"{img.width}x{img.height}"
            exif = img.getexif()
            for tag_id, value in exif.items():
                tag = ExifTags.TAGS.get(tag_id, "")
                if tag in {"DateTime", "Model", "Make", "Software", "ImageDescription"}:
                    meta[tag] = str(value)[:60]
    except Exception:
        meta.update(_mdls(path))
    # Thumbnail-sized features: perceptual hash and "looks like a scanned document".
    from core.image_features import analyze_image

    feats = analyze_image(path)
    if feats is not None:
        meta.update({k: v for k, v in feats.to_meta().items() if k != "dimensions"})
    return Extracted(text="", metadata=meta)


def _archive(path: Path, max_chars: int, _: int) -> Extracted:
    names: list[str] = []
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()[:40]
    elif tarfile.is_tarfile(path):
        with tarfile.open(path) as tf:
            for i, member in enumerate(tf):
                names.append(member.name)
                if i >= 40:
                    break
    readable = " ".join(clean_filename(n.rstrip("/").split("/")[-1]) for n in names)
    return Extracted(text=readable[:max_chars], metadata={"entries": str(len(names))})


def _media(path: Path, _: int, __: int) -> Extracted:
    return Extracted(metadata=_mdls(path))


def _mdls(path: Path) -> dict[str, str]:
    """Read Spotlight metadata on macOS (fast, already indexed, read-only)."""
    if sys.platform != "darwin":
        return {}
    attrs = ["kMDItemTitle", "kMDItemAuthors", "kMDItemDurationSeconds", "kMDItemAlbum",
             "kMDItemPixelWidth", "kMDItemPixelHeight", "kMDItemWhereFroms"]
    cmd = ["mdls"] + [a for attr in attrs for a in ("-name", attr)] + [str(path)]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=2).stdout
    except Exception:
        return {}
    meta = {}
    for line in out.splitlines():
        if "=" in line and "(null)" not in line:
            key, value = line.split("=", 1)
            meta[key.strip().replace("kMDItem", "")] = value.strip().strip('"')[:80]
    return meta


EXTRACTORS = {
    "pdf": _pdf, "docx": _docx, "pptx": _pptx, "xlsx": _xlsx, "xlsm": _xlsx,
    "csv": _csv, "tsv": _csv, "txt": _text, "md": _text, "markdown": _text, "rst": _text,
    "log": _text, "tex": _text,
    "zip": _archive, "tar": _archive, "gz": _archive, "tgz": _archive,
}


def extract(item: ScanItem, smart: bool = True, max_chars: int = 2000,
            pdf_pages: int = 3) -> Extracted:
    """Extract a bounded amount of content; never raises."""
    if not smart or item.in_icloud_only:
        return Extracted(keywords=top_keywords(clean_filename(item.name)))
    ext = item.ext
    func = EXTRACTORS.get(ext)
    if func is None:
        if item.category == "code":
            func = _code
        elif item.category in ("image", "screenshot"):
            func = _image
        elif item.category in ("audio", "video"):
            func = _media
    try:
        result = func(item.path, max_chars, pdf_pages) if func else Extracted()
    except Exception as exc:  # corrupt/unsupported/encrypted: fall back to name
        result = Extracted(ok=False, error=f"{type(exc).__name__}: {exc}"[:200])
    result.text = re.sub(r"\s+", " ", result.text or "").strip()
    result.keywords = top_keywords(f"{clean_filename(item.name)} {result.title} {result.text}")
    return result


def build_representation(item: ScanItem, extracted: Extracted, include_content: bool = True) -> str:
    """Text fed to the embedding model."""
    lines = [
        f"Filename: {item.name}",
        f"Name: {clean_filename(item.name)}",
        f"File type: {item.type_label}",
    ]
    if extracted.title:
        lines.append(f"Title: {extracted.title}")
    if extracted.keywords:
        lines.append(f"Keywords: {', '.join(extracted.keywords)}")
    if item.sample_children:
        lines.append(f"Contains: {', '.join(clean_filename(c) for c in item.sample_children)}")
    meta = {k: v for k, v in extracted.metadata.items()
            if v and k not in ("dhash", "doc_score", "colorful", "camera")}
    if extracted.metadata.get("doc_score") and float(extracted.metadata["doc_score"]) >= 0.6:
        lines.append("Looks like: scanned document or photo of paper")
    if meta:
        lines.append("Metadata: " + "; ".join(f"{k} {v}" for k, v in list(meta.items())[:5]))
    if include_content and extracted.text:
        lines.append(f"Content: {extracted.text[:800]}")
    return "\n".join(lines)
