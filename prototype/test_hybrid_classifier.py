"""
Regression test for the vertical-mismatch / outdoor-mismatch / head-noun
fixes, comparing:
    (A) OLD behavior: plain TfidfEmbedder, no source_category signal
    (B) NEW behavior: same TfidfEmbedder, but with head-noun weighting +
        vertical-mismatch + outdoor-mismatch penalties (source_category passed)
    (C) NEW + semantic: HybridEmbedder (TF-IDF + sentence-transformers),
        only runs if sentence-transformers + internet to huggingface.co are
        available -- explicitly reports SKIPPED otherwise rather than failing.

Run:
    cd prototype
    python test_hybrid_classifier.py --categories ../data/categories_trimmed.json --attributes ../data/attributes_trimmed.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prototype.run_prototype import _load_taxonomy  # noqa: E402
from taxonomy.classification.classifier import CategoryIndex, build_product_text  # noqa: E402
from taxonomy.classification.embedder import HybridEmbedder, TfidfEmbedder  # noqa: E402

# (title, product_type/source_category, expect_full_name_substring, expect_NOT_substring)
CASES = [
    ("Lippa Faux Marble Dining Table", "Bar and Dining", "Table", "Marble Track"),
    ("Lippa Round Marble Coffee Table", "Living Room", "Table", "Marble Track"),
    ("Galaxy Marble Track Building Set", "Toys", "Marble Track", None),
    ("Render Wall Mount Office Desk", "Office Furniture", "Desk", "Wall Mount Fan"),
    ("Bryn Wall-Mount Bathroom Vanity", "Bathroom", "Vanit", "Wall Mount Fan"),
    ("Journey Wall Mount Fan", "Lighting", "Fan", None),  # genuinely a fan, should NOT be penalized
    ("Kingsley Stainless Steel Bathroom Chair", "Bathroom", "Chair", "Cleaner"),
    ("Tapestry Stainless Steel Cleaner Spray", "Home & Garden", "Clean", None),
    ("Commix Indoor Sectional Sofa", "Living Room", "Sofa", "Outdoor Sectional"),
    ("Convene Outdoor Patio Sectional Sofa", "Outdoor Furniture", "Outdoor", None),
    ("Conjure Channel Tufted Armchair", "Living Room", "Armchair", "Channel Knives"),
    ("Zwilling Channel Knife Set", "Bar and Dining", "Knives", None),
]


def _run(embedder_name: str, embedder, records, use_source_category: bool) -> list[dict]:
    index = CategoryIndex(embedder=embedder, records=records).build()
    rows = []
    for title, source_cat, expect_in, expect_not_in in CASES:
        text = build_product_text(title=title, product_type=source_cat)
        matches = index.query(text, top_k=3, source_category=source_cat if use_source_category else None)
        top = matches[0] if matches else None
        top_name = top.full_name if top else "(no match)"
        top_conf = top.confidence if top else 0.0
        ok_positive = (expect_in.lower() in top_name.lower()) if expect_in else True
        ok_negative = (expect_not_in.lower() not in top_name.lower()) if expect_not_in else True
        rows.append({
            "engine": embedder_name,
            "title": title,
            "source_category": source_cat,
            "predicted": top_name,
            "confidence": top_conf,
            "pass": ok_positive and ok_negative,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--categories", required=True)
    parser.add_argument("--attributes", required=True)
    args = parser.parse_args()

    records, _ = _load_taxonomy(args.categories, args.attributes)

    print(f"Loaded {len(records)} taxonomy categories.\n")

    print("=" * 100)
    print("RUN A: OLD baseline (plain TF-IDF, no source_category signal, no head-noun weighting)")
    print("=" * 100)
    # Simulate "old" behavior by disabling the new penalties via use_source_category=False
    # AND by not using the head-noun-boosted build_product_text (approximate old behavior
    # by re-joining without the boost -- see note below).
    old_records = records
    rows_a = _run_old_baseline(old_records)
    _print_rows(rows_a)

    print("\n" + "=" * 100)
    print("RUN B: NEW lexical fixes (head-noun weighting + vertical/outdoor penalties, TF-IDF only)")
    print("=" * 100)
    rows_b = _run("tfidf+fixes", TfidfEmbedder(), records, use_source_category=True)
    _print_rows(rows_b)

    print("\n" + "=" * 100)
    print("RUN C: NEW hybrid (semantic + lexical) -- requires sentence-transformers + internet")
    print("=" * 100)
    try:
        embedder = HybridEmbedder()
        rows_c = _run("hybrid", embedder, records, use_source_category=True)
        if all(r["confidence"] == rows_b[i]["confidence"] for i, r in enumerate(rows_c)):
            print("NOTE: semantic backend unavailable in this environment; hybrid == lexical-only fallback.")
        _print_rows(rows_c)
    except Exception as exc:  # noqa: BLE001
        print(f"SKIPPED (semantic backend not usable here): {exc}")

    print("\n" + "=" * 100)
    print("SUMMARY")
    print("=" * 100)
    print(f"OLD baseline:      {sum(r['pass'] for r in rows_a)}/{len(rows_a)} cases pass")
    print(f"NEW lexical fixes: {sum(r['pass'] for r in rows_b)}/{len(rows_b)} cases pass")


def _run_old_baseline(records) -> list[dict]:
    """Reproduce the pre-fix behavior exactly via `build_product_text(...,
    head_noun_boost=False)` -- NOT a hand-copied string template. Using the
    real function with a flag (instead of duplicating its logic here) means
    this "old" simulation can never silently drift out of sync with the
    actual text-building code."""
    index = CategoryIndex(embedder=TfidfEmbedder(), records=records).build()
    rows = []
    for title, source_cat, expect_in, expect_not_in in CASES:
        old_text = build_product_text(title=title, product_type=source_cat, head_noun_boost=False)
        matches = index.query(old_text, top_k=3, source_category=None)
        top = matches[0] if matches else None
        top_name = top.full_name if top else "(no match)"
        top_conf = top.confidence if top else 0.0
        ok_positive = (expect_in.lower() in top_name.lower()) if expect_in else True
        ok_negative = (expect_not_in.lower() not in top_name.lower()) if expect_not_in else True
        rows.append({
            "engine": "tfidf-old",
            "title": title,
            "source_category": source_cat,
            "predicted": top_name,
            "confidence": top_conf,
            "pass": ok_positive and ok_negative,
        })
    return rows


def _print_rows(rows: list[dict]) -> None:
    for r in rows:
        mark = "PASS" if r["pass"] else "FAIL"
        print(f"[{mark}] {r['title'][:45]:<45} -> {r['predicted'][:60]:<60} ({r['confidence']:.1f})")


if __name__ == "__main__":
    main()
