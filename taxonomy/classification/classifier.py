"""
Core classification engine.

Pipeline for one product:
    1. Build a normalized "document" from title + description + bullets +
       product_type + brand + materials (`build_product_text`).
    2. Embed it with whatever `BaseEmbedder` the `CategoryIndex` was built
       with, and cosine-match it against every category's embedded text.
    3. Take the top-K matches; convert raw cosine similarities into a
       calibrated 0-100 `confidence` (`score_to_confidence`).
    4. If an image embedding is available, blend it in
       (`combine_text_and_image`) -- see `image_handler.py`.
    5. Extract attribute values for the winning category by regex/keyword
       matching product text against that category's allowed
       `AttributeValue`s (`extract_attributes`).
    6. Decide `NEEDS_REVIEW` vs `CLASSIFIED` from the confidence + score-gap
       between 1st and 2nd place (`decide_review_status`).

Everything here is plain, dependency-injectable Python (no Django imports)
so it is unit-testable in isolation and reusable from both the Celery task
and the standalone prototype script.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import numpy as np

from .embedder import BaseEmbedder

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# Tunables (would normally live in Django settings / env vars)
# --------------------------------------------------------------------------

# Known lexical-matching failure mode: short "X Accessories" / "X Parts" /
# "X Replacement Parts" category names share exact vocabulary with the base
# product ("sofa", "chair") while meaning something different (a component
# *for* that product, not the product itself). A pure bag-of-words matcher
# has no way to know that "accessories" changes the meaning, so it can
# out-score the correct category on raw term overlap. We apply a small,
# transparent penalty to such candidates unless the product text itself
# mentions one of these words -- a documented heuristic, not a black box.
# A semantic embedding backend (see embedder.SentenceTransformerEmbedder)
# largely makes this unnecessary since it captures that distinction directly.
_ACCESSORY_PENALTY_TERMS = (
    "accessories", "accessory", "parts", "replacement parts", "spare parts",
    "cushions & pads", "covers", "legs", "supports", "mats",
)
_ACCESSORY_PENALTY_FACTOR = 0.55

# --------------------------------------------------------------------------
# Vertical-mismatch penalty (generalizes the marble/toys, wall-mount/fans,
# steel/cleaning, and channel/knives collisions into ONE mechanism)
# --------------------------------------------------------------------------
#
# Root cause shared by all four collisions: pure lexical similarity has no
# notion of *domain*. "Marble" scores high against "Marble Track Sets"
# regardless of the fact the product is furniture, not a toy. Rather than
# hardcode "marble" / "wall mount" / "steel" / "channel" as special-cased
# terms (which wouldn't generalize to the next collision), we instead use
# the *source catalogue category* the seller already assigned the product
# to (e.g. "Bar and Dining", "Bathroom", "Office Furniture") as a cheap,
# always-available domain signal, and softly penalize taxonomy candidates
# whose top-level Shopify vertical falls outside what that source category
# plausibly maps to. This is domain-general: it fixes marble/toys,
# wall-mount/fans, steel/cleaning, and channel/knives simultaneously,
# because Toys & Games, Household Appliances, Household Supplies, and
# Kitchen Tools & Utensils are ALL outside the vertical set implied by
# furniture/lighting/bathroom source categories -- and it will also catch
# the *next* unseen collision of the same shape without new hardcoding.
SOURCE_CATEGORY_VERTICALS: dict[str, set[str]] = {
    # NOTE: "Home & Garden" is deliberately OMITTED from the furniture-ish
    # source categories below even though it sounds plausible -- it's the
    # vertical that also contains Household Cleaning Supplies, Household
    # Appliances (fans), and Kitchen Tools & Utensils, i.e. exactly the
    # three wrong categories from the steel/cleaning, wall-mount/fan, and
    # channel/knife collisions. Allowing it back in would silently
    # re-permit all three. It's kept only for "lighting", where Home &
    # Garden > Lighting genuinely is the correct destination.
    "bar and dining": {"Furniture"},
    "bathroom": {"Furniture", "Hardware"},  # Hardware: plumbing fixtures/faucets
    "bedroom": {"Furniture"},
    "lighting": {"Home & Garden"},
    "living room": {"Furniture"},
    "office furniture": {"Furniture", "Office Supplies"},
    "outdoor furniture": {"Furniture"},
}
VERTICAL_MISMATCH_PENALTY_FACTOR = 0.35

# --------------------------------------------------------------------------
# Indoor/outdoor modifier handling
# --------------------------------------------------------------------------
# A second, orthogonal domain signal: whether the product text or its
# source category explicitly says "outdoor"/"patio". Without this, a
# lexically-concentrated "Outdoor Sectional Sofa Units" leaf can outscore
# the correct (but longer, more diluted) indoor "Sectional Sofas" text even
# for a product with zero outdoor signal.
_OUTDOOR_SIGNAL_TERMS = ("outdoor", "patio", "porch", "garden", "backyard")
OUTDOOR_MISMATCH_PENALTY_FACTOR = 0.4
# Symmetric boost: when the product genuinely IS outdoor, nudge outdoor-
# specific leaf categories above their (often shorter, more lexically
# concentrated) indoor counterparts, which otherwise tend to win on raw
# term density alone (e.g. "Sofa Accessories > Sectional Sofa Units" is a
# shorter document than "Outdoor Furniture > Outdoor Seating > Outdoor
# Sofas > Sectional Sofas" and so scores higher under plain TF-IDF even for
# an explicitly outdoor/patio product).
OUTDOOR_MATCH_BOOST_FACTOR = 1.35

# --------------------------------------------------------------------------
# Head-noun weighting
# --------------------------------------------------------------------------
# English noun phrases are right-headed: in "faux marble dining table" the
# head noun is "table", not "marble" or "faux". Repeating the last N tokens
# of the (modifier-stripped) title gives the TF-IDF vectorizer -- and the
# lexical half of the hybrid score -- a structural reason to weight "table"
# over "marble", instead of treating every word as equally salient. This is
# a general linguistic heuristic, not a per-example rule, so it also helps
# unseen cases like "brushed nickel drawer pull" (head: "pull") or
# "mid-century walnut record cabinet" (head: "cabinet").
HEAD_NOUN_WINDOW = 2         # last N tokens of the title treated as the head noun phrase
HEAD_NOUN_REPEATS = 3        # how many extra times to repeat them

TOP_K_ALTERNATIVES = 5
CONFIDENCE_AUTO_ACCEPT = 55.0   # >= this -> CLASSIFIED
CONFIDENCE_REVIEW_FLOOR = 30.0  # < this -> FAILED / "no confident match"
MIN_SCORE_GAP_FOR_AUTO_ACCEPT = 8.0  # 1st vs 2nd place gap, in confidence points
IMAGE_WEIGHT = 0.35  # blend weight given to the image score when available


@dataclass
class CategoryRecord:
    """Lightweight, framework-agnostic mirror of a `taxonomy.models.Category`
    row, used to build the in-memory index."""
    id: int
    name: str
    full_name: str
    search_text: str
    is_leaf: bool
    vertical: str = ""  # top-level Shopify vertical, e.g. "Furniture", "Toys & Games"


@dataclass
class CategoryMatch:
    category_id: int
    full_name: str
    raw_score: float
    confidence: float


@dataclass
class AttributeMatch:
    attribute_name: str
    value_name: str | None
    free_text_value: str
    confidence: float
    source: str  # "TEXT" | "IMAGE"


@dataclass
class ClassificationOutcome:
    best: CategoryMatch | None
    alternatives: list[CategoryMatch]
    status: str  # "CLASSIFIED" | "NEEDS_REVIEW" | "FAILED"
    text_score: float | None
    image_score: float | None = None
    used_image: bool = False
    attributes: list[AttributeMatch] = field(default_factory=list)
    reason: str = ""


# --------------------------------------------------------------------------
# Text normalization
# --------------------------------------------------------------------------

_WHITESPACE_RE = re.compile(r"\s+")
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def build_product_text(
    *, title: str = "", description: str = "", bullets: str = "",
    product_type: str = "", brand: str = "", materials: str = "", color: str = "",
    head_noun_boost: bool = True,
) -> str:
    """Concatenate the available textual fields into one normalized document.
    Title and product_type are repeated to up-weight them relative to the
    (often noisier, marketing-heavy) description -- this matters a lot for
    TF-IDF, where term frequency directly drives the vector.

    `head_noun_boost=False` reproduces the pre-fix text construction exactly
    (title x3 + product_type, no head-noun repetition) -- this flag exists
    so the "OLD baseline" arm of the regression test can call this same
    function instead of hand-duplicating the string-building logic, which
    would otherwise silently drift out of sync whenever this function
    changes.
    """
    # Strip "by <Brand>" from the title (e.g. "Empress Sofa by Modway") --
    # brand names are frequently proper nouns absent from the taxonomy
    # vocabulary and otherwise just dilute the signal that actually
    # identifies the category (the product noun phrase itself).
    clean_title = re.sub(r"\bby\s+\S+.*$", "", title, flags=re.IGNORECASE).strip()

    parts = [clean_title, clean_title, clean_title]
    if head_noun_boost:
        parts.append(_extract_head_noun_phrase(clean_title) * HEAD_NOUN_REPEATS)
    parts += [
        product_type,
        _HTML_TAG_RE.sub(" ", description),
        _HTML_TAG_RE.sub(" ", bullets),
        materials,
        color,
    ]
    text = " ".join(p for p in parts if p)
    text = _WHITESPACE_RE.sub(" ", text).strip().lower()
    return text


_SIZE_TOKEN_RE = re.compile(r'^\d+(\.\d+)?"?$|^\d+(\.\d+)?(cm|mm|in|ft)$', re.IGNORECASE)


def _extract_head_noun_phrase(title: str) -> str:
    """Return the last HEAD_NOUN_WINDOW meaningful tokens of a title, e.g.
    "Lippa 42\" Oval Wood Coffee Table" -> "coffee table". Skips trailing
    dimension/size tokens (42", 71 cm) and Set-of-N counts, which are never
    the head noun. Pure heuristic, no taxonomy-specific vocabulary."""
    tokens = [t for t in re.findall(r"[A-Za-z][A-Za-z'-]*", title.lower())]
    # Drop generic non-nominal trailing words that sometimes survive title cleanup
    tokens = [t for t in tokens if t not in {"set", "of", "piece", "pieces"} and not _SIZE_TOKEN_RE.match(t)]
    if not tokens:
        return ""
    return " ".join(tokens[-HEAD_NOUN_WINDOW:])


def has_usable_text(title: str, description: str, product_type: str) -> bool:
    """Requirement #5/#6: gracefully detect the "title only, nothing else"
    case so callers can decide whether to fall back to image-only or flag
    for review instead of crashing on an empty vector."""
    return bool((title or "").strip() or (description or "").strip() or (product_type or "").strip())


# --------------------------------------------------------------------------
# Category index + matching
# --------------------------------------------------------------------------

class CategoryIndex:
    """In-memory vector index over every taxonomy category's `search_text`.
    Built once (e.g. at Celery worker startup, or once per prototype run)
    and reused for every product -- rebuilding per-product would be O(n_categories)
    work repeated 10,000+ times."""

    def __init__(self, embedder: BaseEmbedder, records: list[CategoryRecord]) -> None:
        self.embedder = embedder
        self.records = records
        self._matrix = None
        self.calibration: "CalibrationParams | None" = None

    def build(self, auto_calibrate: bool = True) -> "CategoryIndex":
        corpus = [r.search_text for r in self.records]
        self.embedder.fit(corpus)
        self._matrix = self.embedder.transform(corpus)
        if auto_calibrate:
            # See "Confidence overstatement fix" above `CalibrationParams`.
            # Measures floor/ceiling/z-cap from THIS embedder against THIS
            # category set, once, at build time -- not a hand-picked
            # constant. Cheap relative to the embedding step itself.
            self.calibration = _auto_calibrate(self.embedder, self.records, self._matrix)
            logger.info(
                "CategoryIndex calibrated (%s): noise_low=%.4f noise_high=%.4f zcap=%.2f "
                "measured=%s (n_neg=%d)",
                type(self.embedder).__name__, self.calibration.noise_low, self.calibration.noise_high,
                self.calibration.zcap, self.calibration.measured, self.calibration.n_negative_probes,
            )
        return self

    def query(
        self, text: str, top_k: int = TOP_K_ALTERNATIVES, source_category: str | None = None,
        calibration: str = "zscore",
    ) -> list[CategoryMatch]:
        """
        Args:
            text: normalized product document (see `build_product_text`).
            top_k: how many ranked candidates to return.
            source_category: the seller's own coarse category for this product
                (e.g. "Bar and Dining", "Bathroom", "Outdoor Furniture"), when
                known. Used purely as a soft domain signal for the vertical-
                mismatch and indoor/outdoor penalties below -- never as a hard
                filter, so a product can still win a category outside its
                "expected" vertical if the lexical/semantic match is strong
                enough. Optional: pass None to disable both penalties.
            calibration: "zscore" (default, recommended) or "raw". See
                `_zscore_confidence` docstring for why this is the default --
                in short, a fixed cosine-similarity-to-confidence curve tuned
                for TF-IDF's score distribution does not transfer to
                sentence-transformer embeddings, which have a much more
                compressed similarity range. "raw" keeps the old
                `score_to_confidence` behavior for comparison/debugging.
        """
        if self._matrix is None:
            raise RuntimeError("CategoryIndex.build() must be called before query().")
        if not text.strip():
            return []
        query_vec = self.embedder.transform([text])
        sims = self.embedder.similarity(query_vec, self._matrix)
        sims = self._apply_accessory_penalty(text, sims)
        sims = self._apply_vertical_mismatch_penalty(text, sims, source_category)
        sims = self._apply_outdoor_mismatch_penalty(text, sims, source_category)
        top_idx = np.argsort(sims)[::-1][:top_k]

        if calibration == "zscore":
            if self.calibration is not None:
                # Fixed calibration (measured, primary + secondary blend).
                # See "Confidence overstatement fix" above.
                confidences = {
                    int(i): _calibrated_confidence(float(sims[i]), _raw_zscore(sims, int(i)), self.calibration)
                    for i in top_idx
                }
            else:
                # build(auto_calibrate=False) was used, or calibration
                # degenerate at build time -- fall back to the legacy,
                # known-to-overstate z-score-only path rather than crash.
                # Not the recommended path; kept for explicit opt-out only.
                cap = getattr(self.embedder, "ZSCORE_CAP", Z_SCORE_CAP)
                confidences = {
                    int(i): round(100 * (max(0.0, min(_zscore_confidence(sims, int(i), cap=cap), cap)) / cap) ** 0.7, 2)
                    for i in top_idx
                }
        else:
            confidences = {int(i): score_to_confidence(float(sims[i])) for i in top_idx}

        return [
            CategoryMatch(
                category_id=self.records[i].id,
                full_name=self.records[i].full_name,
                raw_score=float(sims[i]),
                confidence=confidences[int(i)],
            )
            for i in top_idx
            if sims[i] > 0
        ]

    def _apply_accessory_penalty(self, query_text: str, sims: np.ndarray) -> np.ndarray:
        if any(term in query_text for term in _ACCESSORY_PENALTY_TERMS):
            return sims  # the product genuinely is an accessory/part -- don't penalize
        sims = sims.copy()
        for i, record in enumerate(self.records):
            name_lower = record.name.lower()
            if any(term in name_lower for term in _ACCESSORY_PENALTY_TERMS):
                sims[i] *= _ACCESSORY_PENALTY_FACTOR
        return sims

    def _apply_vertical_mismatch_penalty(
        self, query_text: str, sims: np.ndarray, source_category: str | None,
    ) -> np.ndarray:
        if not source_category:
            return sims
        allowed = SOURCE_CATEGORY_VERTICALS.get(source_category.strip().lower())
        if not allowed:
            return sims  # unknown source category -> no signal, don't penalize blindly
        sims = sims.copy()
        for i, record in enumerate(self.records):
            if record.vertical and record.vertical not in allowed:
                sims[i] *= VERTICAL_MISMATCH_PENALTY_FACTOR
        return sims

    def _apply_outdoor_mismatch_penalty(
        self, query_text: str, sims: np.ndarray, source_category: str | None,
    ) -> np.ndarray:
        text_says_outdoor = any(term in query_text for term in _OUTDOOR_SIGNAL_TERMS)
        source_is_outdoor = (source_category or "").strip().lower() == "outdoor furniture"
        is_outdoor_product = text_says_outdoor or source_is_outdoor
        sims = sims.copy()
        for i, record in enumerate(self.records):
            if "outdoor" in record.full_name.lower():
                sims[i] *= OUTDOOR_MATCH_BOOST_FACTOR if is_outdoor_product else OUTDOOR_MISMATCH_PENALTY_FACTOR
        return sims


def score_to_confidence(raw_cosine: float) -> float:
    """Map a raw cosine similarity (roughly 0-0.6 in practice for TF-IDF on
    short strings; 0-1 for dense embeddings) onto an intuitive 0-100 scale.

    A flat linear rescale is intentionally avoided: cosine similarity on
    sparse TF-IDF vectors is rarely "well calibrated" (a genuinely correct
    match might score 0.35, not 0.9), so we apply a mild power curve that
    pushes mid-range scores up and keeps near-zero scores near zero.

    LIMITATION (measured, not hypothetical): this curve was tuned against
    TF-IDF's score distribution only. A full-catalogue run comparing the
    lexical-only classifier against the hybrid semantic classifier found
    that reusing this same curve for hybrid scores raised NEEDS_REVIEW from
    77.5% to 87.6% -- not because semantic matching got worse, but because
    sentence-transformer cosine similarities are far more compressed
    (correct and incorrect matches often both land in 0.2-0.6) than TF-IDF's
    sparse, spiky distribution (most scores near 0, winners are large
    outliers). A single fixed absolute-similarity curve cannot serve both
    distributions well. `CategoryIndex.query(..., calibration="zscore")`
    (the default) exists specifically to fix this -- see
    `_zscore_confidence`. This function is kept for `calibration="raw"`
    (debugging/comparison) and as the fallback when a query's similarity
    distribution has too little spread to compute a z-score at all.
    """
    clipped = max(0.0, min(raw_cosine, 1.0))
    calibrated = clipped ** 0.6  # gamma < 1 lifts the middle of the range
    return round(calibrated * 100, 2)


# Past this many standard deviations above the noise floor, we stop
# distinguishing "more confident". Kept as a fallback / secondary signal --
# see the "Confidence overstatement" section below for why z-score ALONE
# (the original design) is no longer used as the primary confidence driver.
# TF-IDF:  strong genuine matches land at z=25-50 (sparse, spiky).
# Hybrid:  strong genuine matches land at z=11-14 (dense, compressed) when
#          the semantic backend is actually available; falls back to
#          TF-IDF's own range when it silently degrades to lexical-only.
Z_SCORE_CAP = 25.0
_MIN_NONZERO_FOR_ZSCORE = 3  # below this, there isn't enough of a "field" to compute a meaningful spread


def _zscore_confidence(sims: np.ndarray, index: int, cap: float = Z_SCORE_CAP) -> float:
    """Query-relative confidence: how many standard deviations above the
    noise floor (the mean of all OTHER nonzero candidate scores for this
    same query) is the candidate at `index`, expressed as a 0-100 score
    saturating at `cap` standard deviations.

    LIMITATION (measured, not hypothetical -- see the "Confidence
    overstatement" section below): z-score alone conflates "stands out
    from its own field" with "is actually correct". A controlled
    experiment (real leaf-category text as positive probes vs. genuinely
    off-domain noise text as negative probes, both run through this exact
    function) found negative/noise queries reaching z-scores of up to 114,
    with a 95th percentile of 107 -- HIGHER than the positive (genuine
    match) z-score median of 50. In a ~14,600-category field where almost
    everything scores near zero, even the "least irrelevant" candidate for
    a meaningless query stands out by many standard deviations. z-score is
    kept here only as a secondary/corroborating signal (see
    `_calibrated_confidence` below); it is no longer used alone to produce
    a final confidence number.
    """
    nonzero = sims[sims > 0]
    if len(nonzero) < _MIN_NONZERO_FOR_ZSCORE:
        return score_to_confidence(float(sims[index]))  # not enough spread to compute a meaningful z-score
    mean = float(nonzero.mean())
    std = float(nonzero.std())
    if std < 1e-9:
        return score_to_confidence(float(sims[index]))  # degenerate (near-identical scores) -- fall back
    z = (float(sims[index]) - mean) / std
    return z  # raw z, NOT converted to 0-100 here -- callers combine it with the absolute-similarity signal


def _raw_zscore(sims: np.ndarray, index: int) -> float | None:
    """Same computation as `_zscore_confidence` but returns the raw z (or
    None if there isn't enough spread), for callers that need the number
    itself rather than a pre-baked confidence score."""
    nonzero = sims[sims > 0]
    if len(nonzero) < _MIN_NONZERO_FOR_ZSCORE:
        return None
    mean, std = float(nonzero.mean()), float(nonzero.std())
    if std < 1e-9:
        return None
    return (float(sims[index]) - mean) / std


# --------------------------------------------------------------------------
# Confidence overstatement fix (open issue 5a from HANDOFF.md)
# --------------------------------------------------------------------------
#
# ROOT CAUSE (measured, see prototype/calibrate_confidence.py for the
# reproducible experiment this is based on): the original design used
# z-score as the SOLE confidence signal. Z-score measures relative
# standout ("how much better is this than the rest of the field for this
# query"), which is a fundamentally different thing from absolute match
# quality ("is this actually a good match"). Two concrete, reproduced
# failures from that conflation:
#   1. "Garner Bar Stool" top-matched "Bar Mats" (wrong category) with
#      z=29.8 -> confidence=100.0 under the old formula.
#   2. A deliberately vague, uninformative query ("Modern Home Decor
#      Accent Piece") also reached z=29.6 -> confidence=100.0, despite
#      having no coherent taxonomy match at all.
# A controlled experiment (250 realistic positive probes built from real
# leaf category names, vs. 250 genuinely off-domain negative/noise probes,
# both run through the real 14,606-category TF-IDF index) confirmed this
# is systematic, not anecdotal:
#     raw cosine similarity   z-score
#     positive  p5=0.53          median=50.2  (min=10.1)
#     negative  max=0.41         median=30.5  (max=113.8, p95=107.5)
# Raw absolute similarity separates positives from negatives almost
# perfectly (positive p5 > negative max). Z-score does NOT separate them
# at all -- negative-probe z-scores are frequently as high or higher than
# genuine matches. This means the fix is not "pick a better cap" (the
# original bug); the fix is to stop using z-score as the primary signal.
#
# FIX: z-score keeps doing what it's actually good at (ranking how much a
# candidate stands out for THIS query, using the original per-embedder-cap
# curve), but its output is now DAMPED by a smooth ramp over absolute raw
# similarity, anchored to the measured noise distribution -- NOT rescaled
# between a hand-picked floor and ceiling.
#
# Why a ramp over noise, not a floor/ceiling blend: an earlier version of
# this fix tried rescaling absolute similarity between a measured "noise
# ceiling" and a measured "genuine-match ceiling" built from synthetic
# positive probes (category names, optionally with a style modifier, used
# as fake titles). That was caught by testing against real project data --
# it systematically UNDER-scored real, correct matches (e.g. "Garner Bar
# Stool" -> "Bar Stools" dropped to confidence 29.5, would have been
# wrongly sent to NEEDS_REVIEW) because synthetic probes built from bare
# category names score higher than real, noisy product titles do (real
# titles carry brand words the taxonomy vocabulary doesn't have, and this
# embedder does no stemming, so e.g. "stool" vs. "Stools" doesn't even
# word-match) -- so a ceiling measured from synthetic probes doesn't
# transfer to real queries.
#
# The ramp design sidesteps this: it only needs the well-separated, robust
# part of the earlier experiment -- where genuine noise tops out (median
# and 90th-percentile raw similarity of the negative/off-domain probes) --
# and uses that purely to decide how much to trust a HIGH z-score, not to
# set an upper bound on confidence itself. A candidate scoring below the
# noise band is damped toward zero regardless of z (fixes both reproduced
# failures); a candidate clearly above the noise band keeps its full,
# z-driven confidence exactly as before (fixes the regression the
# ceiling-based version introduced). The transition is a linear ramp, not
# a hard cutoff, so a borderline case degrades gracefully instead of
# flipping discontinuously.
#
# `noise_low`/`noise_high` are DERIVED AT INDEX-BUILD TIME by running the
# same negative-probe experiment against whichever embedder and whichever
# actual category set the index was built with (see `_auto_calibrate`
# below) -- not hand-picked from a handful of examples the way the old
# Z_SCORE_CAP=14.0 was. This is what makes it generalize to the
# semantic/hybrid backend automatically on a machine with real internet
# access, without needing another guessed constant here.

_CALIBRATION_NOISE_WORDS = [
    "quantity", "warehouse", "pallet", "misc", "item", "unit", "sku", "lot",
    "bundle", "package", "carton", "general", "merchandise", "stock", "inventory",
    "various", "assorted", "sample", "placeholder", "update", "pending", "review",
    "new", "arrival", "shipment", "tbd", "unknown", "other",
]

# Fallback values used only when auto-calibration can't run (index too
# small to probe meaningfully, e.g. in fast unit tests against a category
# slice) -- NOT presented as measured, just a safe default that never
# claims more certainty than the old system without calibration data to
# back it up. Deliberately equal (zero-width ramp -> no damping at all)
# so a caller that skips calibration gets the pre-fix z-only behavior
# rather than a silently-invented noise band.
_FALLBACK_NOISE_LOW = 0.0
_FALLBACK_NOISE_HIGH = 0.0
_FALLBACK_ZCAP = 25.0


@dataclass
class CalibrationParams:
    noise_low: float   # raw similarity at/below which we treat the match as pure noise (damp -> 0)
    noise_high: float  # raw similarity at/above which we trust z-score fully (damp -> 1)
    zcap: float
    # diagnostics only, not used in scoring -- kept so this is inspectable
    # / loggable rather than a black box
    n_negative_probes: int = 0
    measured: bool = True  # False when _FALLBACK_* values were used instead


def _auto_calibrate(
    embedder: BaseEmbedder,
    records: list[CategoryRecord],
    matrix,
    n_samples: int = 80,
    seed: int = 13,
) -> CalibrationParams:
    """Probe the just-built index with genuinely off-domain negative
    queries to measure where noise tops out, for THIS embedder against
    THIS category set -- see the module-level docstring above
    ("Confidence overstatement fix") for the full reasoning, including why
    this deliberately does NOT try to measure a positive-match ceiling
    from synthetic probes (tried, and caught by testing to under-score
    real matches -- see that docstring).

    Negative probes: title-shaped text built from words that share no real
    taxonomy vocabulary (warehouse/inventory jargon, not product
    descriptions) -- simulates a garbled row or a product genuinely
    outside the taxonomy's scope. `noise_low`/`noise_high` become the
    linear ramp `_calibrated_confidence` damps z-score-based confidence
    over: at/below `noise_low` (median observed noise), damp to zero;
    at/above `noise_high` (90th percentile observed noise), trust the
    z-score fully.
    """
    import random as _random

    leaves = [r for r in records if r.is_leaf]
    if len(leaves) < 20:
        return CalibrationParams(_FALLBACK_NOISE_LOW, _FALLBACK_NOISE_HIGH, _FALLBACK_ZCAP, measured=False)

    rng = _random.Random(seed)

    def top1(text: str) -> float | None:
        qv = embedder.transform([text])
        sims = embedder.similarity(qv, matrix)
        nonzero = sims[sims > 0]
        if len(nonzero) < _MIN_NONZERO_FOR_ZSCORE:
            return None
        top_idx = int(np.argsort(sims)[::-1][0])
        return float(sims[top_idx])

    neg_raw = []
    for _ in range(n_samples):
        noise_title = " ".join(rng.sample(_CALIBRATION_NOISE_WORDS, 5))
        raw = top1(build_product_text(title=noise_title, product_type=""))
        if raw is not None:
            neg_raw.append(raw)

    if len(neg_raw) < 15:
        return CalibrationParams(_FALLBACK_NOISE_LOW, _FALLBACK_NOISE_HIGH, _FALLBACK_ZCAP, measured=False)

    neg_sorted = sorted(neg_raw)
    # Measured on the real 14,606-category taxonomy: the negative/noise
    # distribution is NOT smoothly spread -- it's bimodal, with most probes
    # near-zero (p10=0.04, p25=0.05) and a distinct upper cluster where
    # occasional incidental vocabulary overlap caps out consistently around
    # the same ceiling (p90=0.405, p95=0.407, p99=0.408, max=0.408 --
    # remarkably stable across the top decile, i.e. a genuine ceiling, not
    # an outlier). We use the WIDE band (p25 to p99) rather than a narrow
    # one around the median: a narrow band left borderline-but-still-noise
    # queries too close to `noise_high` under-damped (caught by testing
    # against the two reproduced failure cases above, which sit at the
    # 85th-88th percentile of this very distribution).
    noise_low = neg_sorted[int(len(neg_sorted) * 0.25)]
    noise_high = neg_sorted[int(len(neg_sorted) * 0.99)]
    if noise_high <= noise_low:
        noise_high = noise_low + 1e-6  # degenerate spread guard, avoids div-by-zero in the ramp

    zcap = getattr(embedder, "ZSCORE_CAP", _FALLBACK_ZCAP)

    return CalibrationParams(
        noise_low=round(float(noise_low), 4),
        noise_high=round(float(noise_high), 4),
        zcap=float(zcap),
        n_negative_probes=len(neg_raw),
        measured=True,
    )


def _calibrated_confidence(raw: float, z: float | None, params: CalibrationParams) -> float:
    """Primary confidence signal (see module-level docstring above,
    "Confidence overstatement fix"). Z-score still drives the shape of the
    curve exactly as it did before (same cap, same 0.7-power curve) --
    what's new is a multiplicative damping ramp over absolute similarity,
    anchored to the measured noise band, so a candidate that only stands
    out because the rest of the field is irrelevant (both reproduced
    failures above) gets suppressed instead of saturating to 100.
    """
    if z is None:
        return score_to_confidence(raw)
    z_clipped = max(0.0, min(z, params.zcap))
    z_conf = 100 * (z_clipped / params.zcap) ** 0.7 if params.zcap > 0 else 0.0

    span = params.noise_high - params.noise_low
    if span <= 0:
        damp = 1.0  # no measured noise band (fallback / degenerate) -- don't damp blindly
    else:
        damp = max(0.0, min(1.0, (raw - params.noise_low) / span))

    return round(z_conf * damp, 2)


def combine_text_and_image(text_conf: float, image_conf: float | None, image_weight: float = IMAGE_WEIGHT) -> float:
    """Weighted blend of text-derived and image-derived confidence. If no
    image score is available this is a no-op (pure text confidence)."""
    if image_conf is None:
        return text_conf
    return round((1 - image_weight) * text_conf + image_weight * image_conf, 2)


def decide_status(matches: list[CategoryMatch]) -> tuple[str, str]:
    """Turn a ranked match list into a (status, reason) pair.

    Requirement #7 ("what happens when the system can't confidently pick a
    single category"): we don't just threshold the top score -- we also
    check the *margin* between 1st and 2nd place. A product that scores 60
    for both "Sofas" and "Sofa Beds" is genuinely ambiguous even though 60
    clears the auto-accept bar, and should go to a human, not be silently
    auto-assigned to whichever happened to rank first.
    """
    if not matches:
        return "FAILED", "No text or image signal available to match against the taxonomy."

    top = matches[0]
    if top.confidence < CONFIDENCE_REVIEW_FLOOR:
        return "NEEDS_REVIEW", f"Best match confidence {top.confidence:.1f} below review floor."

    if len(matches) > 1:
        gap = top.confidence - matches[1].confidence
        if top.confidence >= CONFIDENCE_AUTO_ACCEPT and gap >= MIN_SCORE_GAP_FOR_AUTO_ACCEPT:
            return "CLASSIFIED", "High confidence with clear margin over runner-up."
        if top.confidence >= CONFIDENCE_AUTO_ACCEPT and gap < MIN_SCORE_GAP_FOR_AUTO_ACCEPT:
            return "NEEDS_REVIEW", f"Ambiguous: top two categories within {gap:.1f} confidence points."
        return "NEEDS_REVIEW", f"Confidence {top.confidence:.1f} below auto-accept threshold."

    if top.confidence >= CONFIDENCE_AUTO_ACCEPT:
        return "CLASSIFIED", "High confidence, single candidate."
    return "NEEDS_REVIEW", f"Confidence {top.confidence:.1f} below auto-accept threshold."


# --------------------------------------------------------------------------
# Attribute / attribute-value extraction
# --------------------------------------------------------------------------

def extract_attributes(
    product_text: str,
    color_field: str,
    materials_field: str,
    category_attributes: dict[str, list[str]],
) -> list[AttributeMatch]:
    """Keyword-match the product's free text (plus its structured color/
    materials fields, when present) against the *allowed* attribute values
    for the winning category only -- never the full 8,000-attribute universe,
    which keeps this both fast and precise (Shopify already tells us which
    attributes are valid for "Sofas and Armchairs"; we don't need to guess).

    `category_attributes` maps attribute name -> list of allowed value names,
    e.g. {"Color": ["Red", "Blue", ...], "Material": ["Leather", "Fabric", ...]}.

    This is a transparent, debuggable baseline (production note: swap for
    embedding-similarity-per-value, or an LLM extraction call, when keyword
    matching proves too brittle for a given attribute -- the function
    signature stays the same either way).
    """
    haystack = " ".join([product_text, color_field or "", materials_field or ""]).lower()
    results: list[AttributeMatch] = []

    for attribute_name, allowed_values in category_attributes.items():
        best_value = None
        best_len = 0
        for value_name in allowed_values:
            needle = value_name.lower()
            if needle and needle in haystack and len(needle) > best_len:
                # Prefer the longest matching value string to avoid a short
                # generic value ("Wood") shadowing a more specific one
                # ("Solid Wood") that also appears in the text.
                best_value, best_len = value_name, len(needle)
        if best_value:
            # Confidence heuristic: longer, more specific matched strings
            # are less likely to be coincidental substring hits.
            confidence = min(95.0, 50.0 + best_len * 2)
            results.append(AttributeMatch(
                attribute_name=attribute_name,
                value_name=best_value,
                free_text_value=best_value,
                confidence=round(confidence, 1),
                source="TEXT",
            ))
    return results
