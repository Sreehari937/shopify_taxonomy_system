"""
Real per-category image matching (replaces the flat `return 70.0` placeholder
that used to live in tasks.py's `_try_image_signal`).

Architecture mirrors the text `CategoryIndex` deliberately: build once per
worker process (embed every leaf category name with CLIP's text tower,
cached to disk exactly like `embedder._EmbeddingDiskCache` does for the
text path), then at query time embed one product image and rank it against
every category by cosine similarity -- retrieval, not a trained classifier,
same reasoning as the text path (see ANSWERS.md Q1).

CONFIDENCE CALIBRATION -- DELIBERATELY LEFT UNCALIBRATED, NOT GUESSED:
this session already found and fixed a real bug caused by inventing a
confidence formula from too little data (see classifier.py's "Confidence
overstatement fix" section). Doing the same thing here -- hand-picking
numbers for CLIP cosine-similarity thresholds without ever having run CLIP
against a single real product photo -- would repeat that exact mistake.
So `_DEFAULT_SIM_FLOOR`/`_DEFAULT_SIM_CEILING` below are explicitly labelled
as a starting point sourced from commonly-reported CLIP similarity ranges
(not measured by this project), and `prototype/calibrate_image_confidence.py`
is the real tool to replace them with measured numbers once this runs on a
machine with actual product photos.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from taxonomy.classification.clip_embedder import ClipEmbedder, DEFAULT_CLIP_MODEL
from taxonomy.classification.embedder import DEFAULT_CACHE_DIR, _EmbeddingDiskCache

logger = logging.getLogger(__name__)

# NOT measured on this project's own data (no route to real product photos
# in the environment this was built in). These are the commonly-cited
# approximate bounds for CLIP ViT-B/32 cosine similarity between a photo and
# its correct caption vs. an unrelated one (roughly 0.2-0.35 for a genuine
# match, ~0.1-0.2 for noise, in the original CLIP paper's reported ranges
# and widely repeated in follow-up work). Treat these as a conservative,
# clearly-labelled placeholder -- see the module docstring.
_DEFAULT_SIM_FLOOR = 0.18
_DEFAULT_SIM_CEILING = 0.32


class ImageCategoryMatch:
    __slots__ = ("category_id", "full_name", "raw_score", "confidence")

    def __init__(self, category_id: int, full_name: str, raw_score: float, confidence: float) -> None:
        self.category_id = category_id
        self.full_name = full_name
        self.raw_score = raw_score
        self.confidence = confidence

    def __repr__(self) -> str:  # pragma: no cover - debugging aid only
        return f"ImageCategoryMatch({self.full_name!r}, raw={self.raw_score:.3f}, conf={self.confidence:.1f})"


def _raw_to_confidence(raw: float, floor: float = _DEFAULT_SIM_FLOOR, ceiling: float = _DEFAULT_SIM_CEILING) -> float:
    span = ceiling - floor
    if span <= 0:
        return 0.0
    return round(100 * max(0.0, min(1.0, (raw - floor) / span)), 2)


class ImageCategoryIndex:
    """Built once per worker process (see `get_image_category_index` in
    tasks.py), analogous to the text `CategoryIndex`."""

    def __init__(
        self,
        records: list,  # CategoryRecord, kept loosely typed to avoid a classifier.py<->image_index.py import cycle
        clip: ClipEmbedder | None = None,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        sim_floor: float = _DEFAULT_SIM_FLOOR,
        sim_ceiling: float = _DEFAULT_SIM_CEILING,
        cache_min_batch_size: int = 50,
    ) -> None:
        self.records = [r for r in records if r.is_leaf]  # image matching only makes sense against concrete leaves
        self.clip = clip or ClipEmbedder()
        self.cache = _EmbeddingDiskCache(cache_dir, min_batch_size=cache_min_batch_size)
        self.sim_floor = sim_floor
        self.sim_ceiling = sim_ceiling
        self._matrix: np.ndarray | None = None
        self._available = False

    @property
    def available(self) -> bool:
        return self._available

    def build(self) -> "ImageCategoryIndex":
        if not self.records:
            return self
        names = [r.name for r in self.records]
        cache_key_model = f"clip-text::{self.clip.model_name}"
        cached = self.cache.get(cache_key_model, names)
        if cached is not None:
            self._matrix = cached
            self._available = True
            logger.info("ImageCategoryIndex loaded %d category text embeddings from disk cache.", len(names))
            return self

        matrix = self.clip.embed_texts(names)
        if matrix is None:
            # CLIP unavailable (no model, no network, or a genuine error) --
            # same graceful-degradation contract as HybridEmbedder falling
            # back to lexical-only: callers must check `.available` and
            # treat this exactly like "no image signal".
            logger.warning("CLIP text embedding unavailable; image matching disabled for this process.")
            self._available = False
            return self

        self.cache.put(cache_key_model, names, matrix)
        self._matrix = matrix
        self._available = True
        logger.info("ImageCategoryIndex built %d CLIP text embeddings for image matching.", len(names))
        return self

    def query(self, image_vector: np.ndarray | None, top_k: int = 5) -> list[ImageCategoryMatch]:
        if not self._available or image_vector is None or self._matrix is None:
            return []
        # Both sides are L2-normalized (see clip_embedder.py), so the dot
        # product IS the cosine similarity -- no separate norm division needed.
        sims = self._matrix @ image_vector
        top_idx = np.argsort(sims)[::-1][:top_k]
        return [
            ImageCategoryMatch(
                category_id=self.records[i].id,
                full_name=self.records[i].full_name,
                raw_score=float(sims[i]),
                confidence=_raw_to_confidence(float(sims[i]), self.sim_floor, self.sim_ceiling),
            )
            for i in top_idx
        ]
