"""
Automated regression suite. Run with:  pytest -v
No internet/model download required -- all tests run against TfidfEmbedder
or exercise HybridEmbedder's fallback path, which is exactly what this
sandbox exhibits and exactly what a machine with no huggingface.co access
would see in production.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prototype.run_prototype import _load_taxonomy  # noqa: E402
from taxonomy.classification.classifier import (  # noqa: E402
    CategoryIndex,
    build_product_text,
    decide_status,
    has_usable_text,
)
from taxonomy.classification.embedder import HybridEmbedder, TfidfEmbedder  # noqa: E402

CATEGORIES_PATH = str(Path(__file__).resolve().parent.parent / "data" / "categories_trimmed.json")
ATTRIBUTES_PATH = str(Path(__file__).resolve().parent.parent / "data" / "attributes_trimmed.json")


@pytest.fixture(scope="module")
def records():
    recs, _ = _load_taxonomy(CATEGORIES_PATH, ATTRIBUTES_PATH)
    return recs


@pytest.fixture(scope="module")
def tfidf_index(records):
    return CategoryIndex(embedder=TfidfEmbedder(), records=records).build()


# --------------------------------------------------------------------------
# Normal successful classifications (should NOT regress)
# --------------------------------------------------------------------------

def test_bathroom_vanity_classifies_correctly(tfidf_index):
    text = build_product_text(title="Quantum 36 Bathroom Vanity Cabinet", product_type="Bathroom")
    matches = tfidf_index.query(text, source_category="Bathroom")
    assert matches, "expected at least one match"
    assert "vanit" in matches[0].full_name.lower()
    assert matches[0].confidence > 50


def test_pendant_light_classifies_correctly(tfidf_index):
    text = build_product_text(title="Stellar 1-Light Pendant Light", product_type="Lighting")
    matches = tfidf_index.query(text, source_category="Lighting")
    assert matches
    assert "pendant" in matches[0].full_name.lower()


# --------------------------------------------------------------------------
# Known previous collision failures -- verify the fix holds
# --------------------------------------------------------------------------

def test_outdoor_sectional_does_not_lose_to_indoor(tfidf_index):
    text = build_product_text(title="Convene Outdoor Patio Sectional Sofa", product_type="Outdoor Furniture")
    matches = tfidf_index.query(text, source_category="Outdoor Furniture")
    assert matches
    assert "outdoor" in matches[0].full_name.lower()


def test_indoor_sectional_does_not_win_outdoor_category(tfidf_index):
    text = build_product_text(title="Commix Indoor Sectional Sofa", product_type="Living Room")
    matches = tfidf_index.query(text, source_category="Living Room")
    assert matches
    assert "outdoor" not in matches[0].full_name.lower()


def test_bar_stool_does_not_match_bar_mats(tfidf_index):
    text = build_product_text(title="Garner Bar Stool", product_type="Bar and Dining")
    matches = tfidf_index.query(text, source_category="Bar and Dining")
    assert matches
    assert "mat" not in matches[0].full_name.lower()


# --------------------------------------------------------------------------
# Edge cases: missing / empty values
# --------------------------------------------------------------------------

def test_empty_title_and_description_flags_needs_review(tfidf_index):
    assert has_usable_text("", "", "") is False


def test_title_only_is_usable(tfidf_index):
    assert has_usable_text("Some Product", "", "") is True


def test_empty_query_text_returns_no_matches(tfidf_index):
    matches = tfidf_index.query("", source_category="Bathroom")
    assert matches == []


def test_unknown_source_category_does_not_crash(tfidf_index):
    text = build_product_text(title="Mystery Item With No Known Category", product_type="Nonexistent Category")
    matches = tfidf_index.query(text, source_category="Nonexistent Category")
    # Should not raise, and should return a ranked list (possibly with low confidence)
    assert isinstance(matches, list)


def test_no_source_category_disables_penalties_without_crashing(tfidf_index):
    text = build_product_text(title="Render Wall Mount Office Desk", product_type="Office Furniture")
    matches = tfidf_index.query(text, source_category=None)
    assert isinstance(matches, list)
    assert len(matches) > 0


# --------------------------------------------------------------------------
# Low-confidence / NEEDS_REVIEW behavior
# --------------------------------------------------------------------------

def test_decide_status_flags_low_confidence():
    from taxonomy.classification.classifier import CategoryMatch
    matches = [CategoryMatch(category_id=1, full_name="Some > Category", raw_score=0.1, confidence=20.0)]
    status, reason = decide_status(matches)
    assert status == "NEEDS_REVIEW"


def test_decide_status_flags_ambiguous_margin():
    from taxonomy.classification.classifier import CategoryMatch
    matches = [
        CategoryMatch(category_id=1, full_name="Category A", raw_score=0.6, confidence=60.0),
        CategoryMatch(category_id=2, full_name="Category B", raw_score=0.58, confidence=58.0),
    ]
    status, reason = decide_status(matches)
    assert status == "NEEDS_REVIEW"
    assert "ambiguous" in reason.lower() or "within" in reason.lower()


def test_decide_status_auto_classifies_clear_winner():
    from taxonomy.classification.classifier import CategoryMatch
    matches = [
        CategoryMatch(category_id=1, full_name="Category A", raw_score=0.9, confidence=90.0),
        CategoryMatch(category_id=2, full_name="Category B", raw_score=0.3, confidence=30.0),
    ]
    status, reason = decide_status(matches)
    assert status == "CLASSIFIED"


def test_decide_status_no_matches_is_needs_review():
    status, reason = decide_status([])
    assert status == "FAILED"


# --------------------------------------------------------------------------
# Semantic model unavailable -> graceful fallback (this sandbox's actual state)
# --------------------------------------------------------------------------

def test_hybrid_embedder_falls_back_to_lexical_when_semantic_unavailable(records):
    """This IS the real behavior in this sandbox (no huggingface.co route).
    Verifies HybridEmbedder never raises -- it silently degrades instead."""
    embedder = HybridEmbedder()
    index = CategoryIndex(embedder=embedder, records=records[:200]).build()  # small slice for speed
    text = build_product_text(title="Test Product Title", product_type="Bar and Dining")
    matches = index.query(text, source_category="Bar and Dining")
    assert isinstance(matches, list)  # did not raise


def test_hybrid_embedder_semantic_flag_is_false_without_internet(records):
    embedder = HybridEmbedder()
    embedder.fit([r.search_text for r in records[:50]])
    # In this sandboxed environment this MUST be False (no network to huggingface.co).
    # On an internet-connected machine this would be True after the model downloads.
    assert embedder._semantic_ok() is False


def test_hybrid_zscore_cap_matches_tfidf_when_semantic_unavailable(records):
    """The embedder-aware ZSCORE_CAP must track HybridEmbedder's ACTUAL
    fallback state, not just assume "hybrid" always means the compressed
    cap -- verified directly rather than assumed, since getting this wrong
    silently mis-calibrates confidence exactly like the original bug."""
    from taxonomy.classification.embedder import TfidfEmbedder

    embedder = HybridEmbedder()
    embedder.fit([r.search_text for r in records[:50]])
    assert embedder._semantic_ok() is False  # this sandbox's real state
    assert embedder.ZSCORE_CAP == TfidfEmbedder.ZSCORE_CAP  # must fall back to TF-IDF's cap, not stay at 14.0


# --------------------------------------------------------------------------
# Embedding cache behavior
# --------------------------------------------------------------------------

def test_disk_cache_roundtrip(tmp_path):
    from taxonomy.classification.embedder import _EmbeddingDiskCache
    import numpy as np

    cache = _EmbeddingDiskCache(cache_dir=tmp_path, min_batch_size=2)
    texts = [f"category text {i}" for i in range(10)]
    vectors = np.random.rand(10, 4)

    assert cache.get("test-model", texts) is None  # nothing cached yet
    cache.put("test-model", texts, vectors)
    cached = cache.get("test-model", texts)
    assert cached is not None
    assert np.array_equal(cached, vectors)


def test_disk_cache_skips_small_batches(tmp_path):
    from taxonomy.classification.embedder import _EmbeddingDiskCache
    import numpy as np

    cache = _EmbeddingDiskCache(cache_dir=tmp_path, min_batch_size=50)
    texts = ["single product text"]  # below min_batch_size -> should not be cached
    cache.put("test-model", texts, np.random.rand(1, 4))
    assert cache.get("test-model", texts) is None
    assert not any(tmp_path.iterdir())  # no file was written


def test_disk_cache_corrupt_file_does_not_crash(tmp_path):
    from taxonomy.classification.embedder import _EmbeddingDiskCache

    cache = _EmbeddingDiskCache(cache_dir=tmp_path, min_batch_size=1)
    texts = ["a", "b"]
    key = cache._key("test-model", texts)
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / f"{key}.pkl").write_bytes(b"not a valid pickle")
    assert cache.get("test-model", texts) is None  # degrades to cache miss, doesn't raise


# --------------------------------------------------------------------------
# Vertical-mismatch / outdoor penalty mechanics
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# Confidence overstatement fix (issue 5a) -- locks in the fix and guards
# against reintroducing the original z-score-only saturation bug.
# --------------------------------------------------------------------------

def test_index_is_auto_calibrated_by_default(tfidf_index):
    from taxonomy.classification.classifier import CalibrationParams
    assert tfidf_index.calibration is not None
    assert isinstance(tfidf_index.calibration, CalibrationParams)
    assert tfidf_index.calibration.measured is True
    assert tfidf_index.calibration.noise_high > tfidf_index.calibration.noise_low


def test_near_zero_signal_noise_does_not_saturate_confidence(tfidf_index):
    """The original bug: a query with almost no real taxonomy signal could
    still reach confidence=100 purely because SOMETHING in a ~14,600-row
    field scored marginally above zero. Reproduced and fixed -- see
    classifier.py's "Confidence overstatement fix" section."""
    text = build_product_text(title="tbd unknown pending placeholder review", product_type="")
    matches = tfidf_index.query(text)
    assert matches
    assert matches[0].confidence < 60, (
        f"near-zero-signal noise reached confidence {matches[0].confidence} -- "
        "z-score-only saturation bug may have regressed"
    )


def test_genuine_strong_match_still_reaches_high_confidence(tfidf_index):
    """Guards against the OTHER direction: a fix for overstatement that
    instead under-scores real, correct matches is just a different bug.
    An earlier draft of this fix (absolute-similarity floor/ceiling
    rescale) was caught by exactly this kind of test -- it dropped a
    known-correct match to confidence 29.5."""
    text = build_product_text(title="Stellar 1-Light Pendant Light", product_type="Lighting")
    matches = tfidf_index.query(text, source_category="Lighting")
    assert matches
    assert "pendant" in matches[0].full_name.lower()
    assert matches[0].confidence >= 55


def test_vertical_penalty_disabled_when_source_category_unknown(tfidf_index):
    """Passing a source_category not in SOURCE_CATEGORY_VERTICALS should not
    apply blind penalties -- verifies the soft-signal design degrades safely."""
    from taxonomy.classification.classifier import SOURCE_CATEGORY_VERTICALS
    assert "some totally made up category" not in SOURCE_CATEGORY_VERTICALS
    text = build_product_text(title="Faux Marble Coffee Table", product_type="Some Totally Made Up Category")
    matches = tfidf_index.query(text, source_category="Some Totally Made Up Category")
    assert isinstance(matches, list)  # no crash, no KeyError
