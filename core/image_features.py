"""Cheap image features: perceptual hash and a "looks like a document" score.

Everything works on a small thumbnail (JPEG files are decoded at reduced size with
``Image.draft``), so a 12-megapixel photo costs a few milliseconds and little RAM.

* ``dhash``: 64-bit difference hash. Near-identical images (resized copies, re-saved
  screenshots) differ in only a few bits, so it groups duplicates and burst shots.
* ``document_score``: 0..1, high for scans and photos of paper (receipts, ID cards,
  forms): mostly white/very light, low colour saturation and lots of sharp
  dark-on-light edges (text). Photos and illustrations score low.
* ``ocr_text``: optional OCR (``pytesseract`` or ``rapidocr_onnxruntime`` if
  installed). Only called when a user rule needs the text of a document image.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

THUMB = 128


@dataclass
class ImageFeatures:
    width: int = 0
    height: int = 0
    dhash: str = ""              # 16 hex chars
    document_score: float = 0.0
    colorfulness: float = 0.0
    has_camera_exif: bool = False

    def to_meta(self) -> dict[str, str]:
        return {"dimensions": f"{self.width}x{self.height}", "dhash": self.dhash,
                "doc_score": f"{self.document_score:.2f}",
                "colorful": f"{self.colorfulness:.2f}",
                "camera": "yes" if self.has_camera_exif else "no"}


def _open_small(path: Path):
    from PIL import Image

    if path.suffix.lower() in (".heic", ".heif"):
        try:
            from pillow_heif import register_heif_opener

            register_heif_opener()
        except Exception:
            pass
    img = Image.open(path)
    size = img.size
    try:
        img.draft("RGB", (THUMB * 2, THUMB * 2))       # JPEG: decode at 1/2..1/8 scale
    except Exception:
        pass
    exif = {}
    try:
        exif = dict(img.getexif())
    except Exception:
        pass
    img = img.convert("RGB")
    img.thumbnail((THUMB, THUMB))
    return img, size, exif


def dhash_from_gray(gray: np.ndarray) -> str:
    """64-bit difference hash of a grayscale array."""
    from PIL import Image

    small = np.asarray(Image.fromarray(gray.astype(np.uint8)).resize((9, 8)), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return f"{value:016x}"


def hamming(a: str, b: str) -> int:
    if not a or not b:
        return 64
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def document_score_from_rgb(rgb: np.ndarray) -> tuple[float, float]:
    """(document score, colourfulness) for an RGB uint8 array."""
    arr = rgb.astype(np.float32)
    gray = arr.mean(axis=2)
    light = float((gray > 200).mean())                      # paper background
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    rg, yb = r - g, 0.5 * (r + g) - b                        # Hasler–Süsstrunk
    colorful = float(np.sqrt(rg.std() ** 2 + yb.std() ** 2)
                     + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)) / 100.0
    # Text: many strong horizontal intensity steps, on a light page.
    dx = np.abs(np.diff(gray, axis=1))
    edges = float((dx > 60).mean())
    dark = float((gray < 90).mean())
    text_like = min(1.0, edges * 12) if 0.01 < dark < 0.35 else min(1.0, edges * 4)
    score = 0.55 * min(1.0, light / 0.6) + 0.30 * text_like + 0.15 * max(0.0, 1 - colorful * 2)
    if light < 0.2:
        score *= 0.5
    return round(min(1.0, score), 3), round(colorful, 3)


def analyze_image(path: Path) -> ImageFeatures | None:
    try:
        img, (w, h), exif = _open_small(Path(path))
    except Exception as exc:
        log.debug("image features failed for %s: %s", path, exc)
        return None
    rgb = np.asarray(img)
    doc, colorful = document_score_from_rgb(rgb)
    gray = rgb.mean(axis=2)
    # EXIF 271 = Make, 272 = Model: present on camera and phone photos.
    camera = bool(exif.get(271) or exif.get(272))
    return ImageFeatures(w, h, dhash_from_gray(gray), doc, colorful, camera)


_OCR_ENGINE: object | None = None


def ocr_available() -> bool:
    for mod in ("pytesseract", "rapidocr_onnxruntime"):
        try:
            __import__(mod)
            if mod == "pytesseract":
                import pytesseract

                pytesseract.get_tesseract_version()
            return True
        except Exception:
            continue
    return False


def ocr_text(path: Path, max_chars: int = 1000) -> str:
    """Best-effort OCR of one image; '' when no OCR engine is installed."""
    global _OCR_ENGINE
    try:
        from PIL import Image

        try:
            import pytesseract

            with Image.open(path) as img:
                img = img.convert("L")
                img.thumbnail((1600, 1600))
                return pytesseract.image_to_string(img)[:max_chars]
        except ImportError:
            pass
        from rapidocr_onnxruntime import RapidOCR

        if _OCR_ENGINE is None:
            _OCR_ENGINE = RapidOCR()
        result, _ = _OCR_ENGINE(str(path))
        return " ".join(r[1] for r in (result or []))[:max_chars]
    except Exception as exc:
        log.debug("OCR unavailable or failed for %s: %s", path, exc)
        return ""
