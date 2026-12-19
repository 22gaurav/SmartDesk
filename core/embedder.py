"""Embedding generation with SQLite caching.

* ``SentenceTransformerEmbedder`` – all-MiniLM-L6-v2 (384-d), loaded lazily on
  first use and kept in memory afterwards. Uses Apple's MPS backend when present.
* ``LexicalEmbedder`` – a dependency-light hashing embedder over filename and
  metadata tokens. Used by Quick Scan and as a fallback when the transformer
  model is unavailable (not installed / not downloaded yet / offline).

All vectors are L2-normalised so cosine similarity equals the inner product.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

# Must be imported before torch. faiss, torch and scikit-learn each ship their own
# libomp on macOS, and faiss searches segfault if torch's copy is loaded first.
try:
    import faiss  # noqa: F401
except Exception:
    pass

from storage.database import Database, cache_dir

log = logging.getLogger(__name__)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim == 1:
        vectors = vectors[None, :]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


class Embedder(Protocol):
    model_version: str

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class LexicalEmbedder:
    """TF-IDF over word and character n-grams, fitted on the current file set.

    Needs no model download, so it powers Quick Scan and acts as the fallback
    when the transformer model is unavailable. Because the vocabulary is fitted
    per analysis, its vectors are not cached (it takes milliseconds anyway).
    """

    model_version = "lexical-tfidf-v2"
    cacheable = False
    # Field labels from build_representation() carry no topic information.
    LABEL_WORDS = ["filename", "name", "file", "type", "title", "keywords", "content",
                   "metadata", "contains", "document", "source", "code", "image", "pdf"]

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        stop = list(ENGLISH_STOP_WORDS.union(self.LABEL_WORDS))
        blocks = []
        self._fitted = []
        for vec, weight in (
            # Vocabulary caps bound memory on large folders (dense float32 matrix).
            (TfidfVectorizer(stop_words=stop, sublinear_tf=True, token_pattern=r"[A-Za-z]{3,}",
                             min_df=1, max_features=6000, dtype=np.float32), 1.0),
            (TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 5), sublinear_tf=True,
                             max_features=10000, dtype=np.float32,
                             preprocessor=lambda t: " ".join(
                                 w for w in t.lower().split() if w.strip(":,") not in stop)), 0.6),
        ):
            try:
                blocks.append(vec.fit_transform(texts).toarray() * weight)
                self._fitted.append((vec, weight))
            except ValueError:   # empty vocabulary
                continue
        if not blocks:
            return normalize(np.ones((len(texts), 1), dtype=np.float32))
        return normalize(np.hstack(blocks))

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        """Project new text (e.g. an instruction) into the space fitted by ``encode``."""
        fitted = getattr(self, "_fitted", [])
        if not fitted:
            return np.zeros((len(texts), 1), dtype=np.float32)
        return normalize(np.hstack([v.transform(list(texts)).toarray() * w for v, w in fitted]))


class SentenceTransformerEmbedder:
    """Lazy wrapper around sentence-transformers' all-MiniLM-L6-v2."""

    # @2: inputs truncated at 128 tokens (the length MiniLM was trained with; ~2x faster).
    model_version = "all-MiniLM-L6-v2@2"
    MAX_TOKENS = 128
    cacheable = True
    _shared_model = None
    _lock = threading.Lock()
    last_load_seconds: float = 0.0
    last_load_was_cold: bool = False

    def __init__(self, batch_size: int = 32) -> None:
        self.batch_size = batch_size

    @staticmethod
    def is_installed() -> bool:
        try:
            import sentence_transformers  # noqa: F401
            return True
        except Exception:
            return False

    @classmethod
    def is_loaded(cls) -> bool:
        return cls._shared_model is not None

    @classmethod
    def load(cls):
        """Load the model once per process; report cold start time separately."""
        with cls._lock:
            if cls._shared_model is not None:
                cls.last_load_was_cold = False
                return cls._shared_model
            start = time.perf_counter()
            from sentence_transformers import SentenceTransformer

            device = pick_torch_device()
            folder = cache_dir() / "models"
            folder.mkdir(parents=True, exist_ok=True)
            from core.bundled import bundled_minilm

            local = bundled_minilm()            # shipped inside the app: no download
            cls._shared_model = SentenceTransformer(str(local) if local else MODEL_NAME,
                                                    device=device, cache_folder=str(folder))
            cls._shared_model.max_seq_length = cls.MAX_TOKENS
            cls.last_load_seconds = time.perf_counter() - start
            cls.last_load_was_cold = True
            log.info("Loaded %s on %s in %.2fs", MODEL_NAME, device, cls.last_load_seconds)
            return cls._shared_model

    @classmethod
    def unload(cls) -> bool:
        """Release the model (low-memory mode does this before loading the LLM)."""
        with cls._lock:
            if cls._shared_model is None:
                return False
            cls._shared_model = None
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:
            pass
        log.info("Unloaded %s", MODEL_NAME)
        return True

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        model = self.load()
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        # Batches bound peak memory: one batch of tokenised text is alive at a time.
        out = []
        texts = list(texts)
        for start in range(0, len(texts), self.batch_size * 8):
            chunk = texts[start:start + self.batch_size * 8]
            out.append(model.encode(chunk, batch_size=self.batch_size,
                                    normalize_embeddings=True, show_progress_bar=False,
                                    convert_to_numpy=True))
        return normalize(np.vstack(out))


def pick_torch_device() -> str:
    """CUDA GPU, Apple GPU (MPS) or CPU, whichever is available."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


@dataclass
class EmbeddingRequest:
    path: str
    mtime: float
    size: int
    text: str


def embed_with_cache(requests: list[EmbeddingRequest], embedder: Embedder,
                     db: Database | None) -> tuple[np.ndarray, int]:
    """Return (matrix aligned with requests, number of newly computed vectors).

    Only files whose (path, mtime, size, model) changed are re-encoded.
    """
    if not requests:
        return np.zeros((0, 1), dtype=np.float32), 0
    if not getattr(embedder, "cacheable", True):
        return embedder.encode([r.text for r in requests]), len(requests)
    cached = db.get_embeddings([(r.path, r.mtime, r.size) for r in requests],
                               embedder.model_version) if db else {}
    missing = [r for r in requests if r.path not in cached]
    if missing:
        vectors = embedder.encode([r.text for r in missing])
        new_rows = []
        for r, v in zip(missing, vectors):
            cached[r.path] = v
            new_rows.append((r.path, r.mtime, r.size, v))
        if db:
            db.put_embeddings(new_rows, embedder.model_version)
    return normalize(np.stack([cached[r.path] for r in requests])), len(missing)


def has_full_cache(requests: list[EmbeddingRequest], model_version: str, db: Database) -> bool:
    """True when every request already has a cached vector for ``model_version``."""
    if not requests:
        return False
    cached = db.get_embeddings([(r.path, r.mtime, r.size) for r in requests], model_version)
    return len(cached) == len(requests)
