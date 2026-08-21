"""
Pluggable text-embedding backends for taxonomy matching.

Why pluggable: the *matching algorithm* (cosine similarity over a category
index) is identical whether the vectors come from TF-IDF or from a neural
sentence embedding model. Only vector production changes. This lets the
prototype run fully offline (`TfidfEmbedder`, no model download, no GPU)
while production deploys swap in `SentenceTransformerEmbedder`
(all-MiniLM-L6-v2 or a domain fine-tune) with a one-line config change and
zero changes to `classifier.py`.
"""
from __future__ import annotations

import abc
import hashlib
import logging
import pickle
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


class BaseEmbedder(abc.ABC):
    """Common interface every embedding backend must implement."""

    @abc.abstractmethod
    def fit(self, corpus: list[str]) -> None:
        """Fit/prepare the backend against the full category corpus. Called once
        at index build time (see `classifier.CategoryIndex.build`)."""

    @abc.abstractmethod
    def transform(self, texts: list[str]) -> np.ndarray | sparse.spmatrix:
        """Vectorize a batch of texts using the already-fit backend."""

    def similarity(self, query_vec, matrix) -> np.ndarray:
        """Cosine similarity of one query vector against every row of `matrix`.
        Shared implementation works for both dense (sentence-transformer) and
        sparse (TF-IDF) matrices."""
        return cosine_similarity(query_vec, matrix).ravel()


class TfidfEmbedder(BaseEmbedder):
    """Offline, dependency-light default. Character+word n-gram TF-IDF is
    surprisingly strong for this task because category names/product titles
    are short, keyword-dense strings (e.g. "Sofas and Armchairs", "Bonded
    Leather Sofa") rather than prose -- exactly where classic bag-of-n-grams
    beats semantic embeddings on precision, and it needs no model weights.
    """

    # See classifier.Z_SCORE_CAP docstring: TF-IDF's sparse, spiky score
    # distribution puts strong genuine matches at z=25-50 (measured on the
    # real product/taxonomy data, not assumed) -- this is TF-IDF's own cap,
    # read by CategoryIndex.query() via getattr, independent of whatever
    # cap other embedders declare.
    ZSCORE_CAP = 25.0

    def __init__(self) -> None:
        self.word_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=1, max_features=50_000, sublinear_tf=True,
            stop_words="english",  # drop "by", "and", "the", "with" etc. -- pure noise for this task
        )
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=50_000, sublinear_tf=True,
        )
        self._fitted = False

    def fit(self, corpus: list[str]) -> None:
        self.word_vectorizer.fit(corpus)
        self.char_vectorizer.fit(corpus)
        self._fitted = True

    def transform(self, texts: list[str]) -> sparse.spmatrix:
        if not self._fitted:
            raise RuntimeError("TfidfEmbedder.fit() must be called before transform().")
        word_vec = self.word_vectorizer.transform(texts)
        char_vec = self.char_vectorizer.transform(texts)
        # Weight word n-grams higher than char n-grams; char n-grams mainly
        # help with typos/plurals/compounding (e.g. "armchair" vs "arm chair").
        return sparse.hstack([word_vec * 0.85, char_vec * 0.15], format="csr")


class SentenceTransformerEmbedder(BaseEmbedder):
    """Production backend: dense semantic embeddings via `sentence-transformers`.

    Not used by default in this prototype because it requires downloading
    model weights from huggingface.co, which this sandboxed environment
    cannot reach -- but it is the recommended production backend since it
    generalizes to titles/descriptions that don't share exact vocabulary
    with the taxonomy (e.g. "Chesterfield settee" -> "Sofas and Armchairs").

    Swap it in with:
        classifier.CategoryIndex(embedder=SentenceTransformerEmbedder())
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _get_model(self):
        # Lazy singleton load: the model is ~90MB and loading it per-worker
        # (not per-request) is what makes Celery concurrency cheap.
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer  # local import: optional dep
                    self._model = SentenceTransformer(self.model_name)
        return self._model

    def fit(self, corpus: list[str]) -> None:
        # No fitting needed for a pretrained transformer; this just warms the
        # model cache so the first real `transform()` call isn't slow.
        self._get_model()

    def transform(self, texts: list[str]) -> np.ndarray:
        model = self._get_model()
        return model.encode(texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)


DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / ".embedding_cache"
DEFAULT_SEMANTIC_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class _EmbeddingDiskCache:
    """Requirement #12: cache category embeddings on disk keyed by a hash of
    (model name, exact texts), so a full ~15k-category taxonomy is only ever
    embedded once per model version -- not once per process restart, and
    not once per Celery worker. Query-time (single-product) embeddings are
    NOT cached here; only large, static batches (the category corpus) are,
    since caching per-product text would mostly be cache misses (product
    text is rarely identical across rows) for little benefit."""

    def __init__(self, cache_dir: Path = DEFAULT_CACHE_DIR, min_batch_size: int = 50) -> None:
        self.cache_dir = cache_dir
        self.min_batch_size = min_batch_size

    def _key(self, model_name: str, texts: list[str]) -> str:
        h = hashlib.sha256()
        h.update(model_name.encode("utf-8"))
        for t in texts:
            h.update(b"\x00")
            h.update(t.encode("utf-8"))
        return h.hexdigest()

    def get(self, model_name: str, texts: list[str]) -> np.ndarray | None:
        if len(texts) < self.min_batch_size:
            return None
        path = self.cache_dir / f"{self._key(model_name, texts)}.pkl"
        if not path.exists():
            return None
        try:
            with open(path, "rb") as fh:
                return pickle.load(fh)
        except Exception:  # noqa: BLE001 - a corrupt cache file should never break classification
            logger.warning("Failed to load embedding cache %s; recomputing.", path)
            return None

    def put(self, model_name: str, texts: list[str], vectors: np.ndarray) -> None:
        if len(texts) < self.min_batch_size:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_dir / f"{self._key(model_name, texts)}.pkl"
        try:
            with open(path, "wb") as fh:
                pickle.dump(vectors, fh)
        except Exception:  # noqa: BLE001
            logger.warning("Failed to write embedding cache %s; continuing without it.", path)


class HybridEmbedder(BaseEmbedder):
    """
    Production-recommended backend: `final_score = w * semantic_cosine +
    (1-w) * lexical_cosine` (requirement: hybrid, not embeddings-only).

    Rationale for hybrid rather than swapping TF-IDF out entirely: exact,
    highly-distinctive matches (e.g. "Bathroom Vanity Cabinet" -> "Bathroom
    Vanity Sets") are already near-perfect under pure lexical matching, and
    a semantic model can occasionally *dilute* an exact match by pulling in
    fuzzier neighbors. Blending keeps the lexical component's precision on
    easy cases while adding the semantic component's ability to resolve the
    keyword-collision failures (marble/toys, wall-mount/fans, steel/
    cleaning, channel/knives) that pure TF-IDF cannot.

    Degrades gracefully: if the semantic backend's model weights can't be
    downloaded (e.g. no route to huggingface.co), `fit()` catches that once,
    logs a warning, and every subsequent call runs lexical-only -- the
    pipeline never crashes for lack of a semantic backend, it just silently
    reverts to the TfidfEmbedder behavior.
    """

    # NOT a fixed class attribute -- see the `ZSCORE_CAP` property below.
    # Measured on real data (prototype/inspect_zscore_distribution.py):
    # when semantic scoring is actually blended in, strong genuine matches
    # land at z=11-14 (e.g. "Garner Bar Stool" -> Bar Stools at z=11.3,
    # vs z=29.3 for the identical query under pure TF-IDF) -- roughly half
    # of TF-IDF's range, because sentence-transformer cosine similarities
    # are far more compressed. But when the semantic backend is unavailable
    # and HybridEmbedder has silently fallen back to lexical-only, its
    # score distribution IS TF-IDF's, so using the compressed cap in that
    # state would be wrong in the other direction -- hence a property that
    # checks `_semantic_ok()` rather than a static constant.
    _HYBRID_ZSCORE_CAP = 14.0

    @property
    def ZSCORE_CAP(self) -> float:
        return self._HYBRID_ZSCORE_CAP if self._semantic_ok() else TfidfEmbedder.ZSCORE_CAP

    def __init__(
        self,
        semantic_weight: float = 0.6,
        model_name: str = DEFAULT_SEMANTIC_MODEL,
        cache_dir: Path = DEFAULT_CACHE_DIR,
    ) -> None:
        self.semantic_weight = semantic_weight
        self.lexical = TfidfEmbedder()
        self.semantic = SentenceTransformerEmbedder(model_name)
        self.model_name = model_name
        self.cache = _EmbeddingDiskCache(cache_dir)
        self._semantic_available: bool | None = None

    def _semantic_ok(self) -> bool:
        if self._semantic_available is None:
            try:
                self.semantic._get_model()  # triggers the (possibly network) model load once
                self._semantic_available = True
            except Exception as exc:  # noqa: BLE001 - any load failure -> permanent fallback for this process
                logger.warning(
                    "Semantic embedding backend unavailable (%s). "
                    "Falling back to lexical-only (TF-IDF) matching for this process. "
                    "To enable semantic matching, run `pip install sentence-transformers` "
                    "on a machine with internet access to huggingface.co.",
                    exc,
                )
                self._semantic_available = False
        return self._semantic_available

    def fit(self, corpus: list[str]) -> None:
        self.lexical.fit(corpus)
        self._semantic_ok()  # warm/check once at index-build time, not on the first query

    def transform(self, texts: list[str]) -> dict:
        lexical_vec = self.lexical.transform(texts)
        semantic_vec = None
        if self._semantic_ok():
            cached = self.cache.get(self.model_name, texts)
            if cached is not None:
                semantic_vec = cached
            else:
                semantic_vec = self.semantic.transform(texts)
                self.cache.put(self.model_name, texts, semantic_vec)
        return {"lexical": lexical_vec, "semantic": semantic_vec}

    def similarity(self, query_vec: dict, matrix: dict) -> np.ndarray:
        lexical_sims = cosine_similarity(query_vec["lexical"], matrix["lexical"]).ravel()
        if query_vec["semantic"] is None or matrix["semantic"] is None:
            return lexical_sims  # semantic backend unavailable -> pure lexical, same as TfidfEmbedder
        semantic_sims = cosine_similarity(query_vec["semantic"], matrix["semantic"]).ravel()
        w = self.semantic_weight
        return w * semantic_sims + (1 - w) * lexical_sims


@lru_cache(maxsize=1)
def get_hybrid_embedder() -> BaseEmbedder:
    """Process-wide singleton for the recommended production backend. Prefer
    this over a bare `TfidfEmbedder()` on any machine with internet access;
    it degrades to pure-lexical automatically if the semantic model can't be
    downloaded, so it is always safe to use as the default."""
    return HybridEmbedder()
