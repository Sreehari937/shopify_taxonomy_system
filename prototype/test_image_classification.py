"""
Tests for the CLIP-based image classification path (clip_embedder.py,
image_index.py, image_handler.py's embed_image, and tasks.py's fusion
logic).

WHY A FAKE MODEL: this environment has no route to huggingface.co, so the
real CLIP weights can't be downloaded here (same constraint documented for
the sentence-transformers hybrid backend). Rather than skip testing the
image path entirely, these tests inject a small deterministic fake in
place of the real model -- everything AROUND the model call (caching,
ranking, error handling, fusion with text matches) is real project code
and is genuinely exercised. Only the actual CLIP forward pass itself needs
verifying separately, on a machine with real internet access -- see
prototype/smoke_test_clip.py for that.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from taxonomy.classification.classifier import CategoryMatch, CategoryRecord, combine_text_and_image
from taxonomy.classification.clip_embedder import ClipEmbedder
from taxonomy.classification.image_index import ImageCategoryIndex, ImageCategoryMatch, _raw_to_confidence


# --------------------------------------------------------------------------
# Fake CLIP model: deterministic, hash-based "embeddings" so identical
# strings/bytes always produce identical vectors (needed for the self-match
# tests below) without ever touching a real model or the network.
# --------------------------------------------------------------------------

class _FakeClipEmbedder(ClipEmbedder):
    """Drop-in replacement for ClipEmbedder that fakes both towers with a
    deterministic hash-based embedding, so 'a photo of a bar stool' (text)
    and a picture we ALSO seed with the 'bar stool' hash produce a
    near-perfect cosine match -- letting us test real ranking logic without
    a real model."""

    def __init__(self, dim: int = 32, image_label_map: dict[bytes, str] | None = None) -> None:
        super().__init__(model_name="fake-clip-for-tests")
        self.dim = dim
        self.image_label_map = image_label_map or {}
        self.fail_text = False
        self.fail_image = False

    def _vec_for(self, label: str) -> np.ndarray:
        rng = np.random.default_rng(abs(hash(label)) % (2**32))
        v = rng.normal(size=self.dim)
        return v / np.linalg.norm(v)

    def embed_texts(self, names: list[str]) -> np.ndarray | None:
        if self.fail_text:
            return None
        return np.stack([self._vec_for(n) for n in names])

    def embed_image_bytes(self, image_bytes: bytes) -> np.ndarray | None:
        if self.fail_image:
            return None
        label = self.image_label_map.get(image_bytes, "unknown-image")
        return self._vec_for(label)


@pytest.fixture
def fake_records() -> list[CategoryRecord]:
    names = ["Bar Stools", "Pendant Light Fixtures", "Coffee Tables", "Garden Hoses"]
    return [
        CategoryRecord(id=i + 1, name=n, full_name=f"Home & Garden > {n}", search_text=n.lower(), is_leaf=True)
        for i, n in enumerate(names)
    ]


# --------------------------------------------------------------------------
# ImageCategoryIndex: real ranking logic against a fake model
# --------------------------------------------------------------------------

def test_image_index_ranks_matching_category_first(fake_records, tmp_path):
    fake_image_bytes = b"fake-bar-stool-photo"
    clip = _FakeClipEmbedder(image_label_map={fake_image_bytes: "Bar Stools"})
    index = ImageCategoryIndex(records=fake_records, clip=clip, cache_dir=tmp_path).build()
    assert index.available

    image_vec = clip.embed_image_bytes(fake_image_bytes)
    matches = index.query(image_vec, top_k=4)
    assert matches
    assert matches[0].category_id == 1  # "Bar Stools"
    assert matches[0].full_name == "Home & Garden > Bar Stools"


def test_image_index_unavailable_when_model_fails(fake_records, tmp_path):
    clip = _FakeClipEmbedder()
    clip.fail_text = True
    index = ImageCategoryIndex(records=fake_records, clip=clip, cache_dir=tmp_path).build()
    assert not index.available
    assert index.query(np.zeros(32)) == []  # never raises, just empty


def test_image_index_disk_cache_roundtrip(fake_records, tmp_path):
    clip = _FakeClipEmbedder()
    index1 = ImageCategoryIndex(records=fake_records, clip=clip, cache_dir=tmp_path, cache_min_batch_size=1).build()
    assert index1.available

    # A second index built with a model that WOULD fail if actually called --
    # if the cache load works, build() never needs to call embed_texts again.
    clip2 = _FakeClipEmbedder()
    clip2.fail_text = True
    clip2.model_name = clip.model_name  # same cache key
    index2 = ImageCategoryIndex(records=fake_records, clip=clip2, cache_dir=tmp_path, cache_min_batch_size=1).build()
    assert index2.available  # loaded from disk cache despite fail_text=True
    np.testing.assert_array_equal(index1._matrix, index2._matrix)


def test_raw_to_confidence_clips_to_0_100_range():
    assert _raw_to_confidence(-1.0) == 0.0
    assert _raw_to_confidence(10.0) == 100.0
    mid = _raw_to_confidence(0.25, floor=0.18, ceiling=0.32)
    assert 0 < mid < 100


# --------------------------------------------------------------------------
# embed_image (image_handler.py): graceful degradation contract
# --------------------------------------------------------------------------

def test_embed_image_returns_none_on_model_failure(monkeypatch):
    from taxonomy.classification import image_handler

    class _AlwaysFails(_FakeClipEmbedder):
        def embed_image_bytes(self, image_bytes):
            raise RuntimeError("simulated model crash")

    monkeypatch.setattr(image_handler, "_shared_clip_embedder", _AlwaysFails())
    result = image_handler.embed_image(b"irrelevant bytes")
    assert result is None  # never raises out of embed_image, per its contract


def test_embed_image_returns_vector_on_success(monkeypatch):
    from taxonomy.classification import image_handler

    fake = _FakeClipEmbedder(image_label_map={b"a real photo": "Bar Stools"})
    monkeypatch.setattr(image_handler, "_shared_clip_embedder", fake)
    result = image_handler.embed_image(b"a real photo")
    assert result is not None
    assert len(result) == fake.dim


# --------------------------------------------------------------------------
# tasks.py fusion logic: the actual bug fix (flat 70.0 -> real per-category)
# --------------------------------------------------------------------------

def test_fusion_blends_confidence_only_for_the_matching_category():
    """The bug this replaces: a single flat image confidence used to be
    applied to EVERY text candidate uniformly, regardless of which category
    the image actually supported. This verifies only the overlapping
    category gets blended, and others are left as pure text confidence."""
    from taxonomy.tasks import _fuse_text_and_image_matches

    text_matches = [
        CategoryMatch(category_id=1, full_name="Bar Stools", raw_score=0.4, confidence=60.0),
        CategoryMatch(category_id=3, full_name="Coffee Tables", raw_score=0.3, confidence=50.0),
    ]
    image_matches = [
        ImageCategoryMatch(category_id=1, full_name="Bar Stools", raw_score=0.3, confidence=90.0),
    ]

    fused = _fuse_text_and_image_matches(text_matches, image_matches)
    by_id = {m.category_id: m for m in fused}

    expected_blend = combine_text_and_image(60.0, 90.0)
    assert by_id[1].confidence == expected_blend  # image-corroborated category: blended
    assert by_id[3].confidence == 50.0             # untouched: image said nothing about this category


def test_fusion_adds_image_only_category_not_in_text_results():
    """An image can surface a real answer the text missed entirely (e.g. a
    generic title with an unambiguous photo) -- verifies it gets added as a
    genuine candidate, not silently dropped."""
    from taxonomy.tasks import _fuse_text_and_image_matches

    text_matches = [
        CategoryMatch(category_id=3, full_name="Coffee Tables", raw_score=0.2, confidence=40.0),
    ]
    image_matches = [
        ImageCategoryMatch(category_id=1, full_name="Bar Stools", raw_score=0.3, confidence=85.0),
    ]

    fused = _fuse_text_and_image_matches(text_matches, image_matches)
    ids = {m.category_id for m in fused}
    assert 1 in ids  # image-only category was added
    assert fused[0].category_id == 1  # and it's genuinely ranked first (85 > 40)


def test_fusion_caps_image_only_additions():
    """A noisy image shouldn't be able to flood the alternatives list with
    unrelated image-only candidates."""
    from taxonomy.tasks import _fuse_text_and_image_matches

    text_matches = [CategoryMatch(category_id=99, full_name="Something", raw_score=0.5, confidence=70.0)]
    image_matches = [
        ImageCategoryMatch(category_id=i, full_name=f"Cat {i}", raw_score=0.3, confidence=60.0)
        for i in range(1, 10)  # far more than the cap
    ]
    fused = _fuse_text_and_image_matches(text_matches, image_matches)
    assert len(fused) <= 1 + 3  # original text match + at most 3 image-only additions
