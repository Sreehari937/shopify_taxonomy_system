"""
Full ~5,000-product evaluation: Approach A (original TF-IDF, no penalties,
no head-noun boost) vs Approach B (improved lexical: head-noun weighting +
vertical/outdoor penalties). Both run in this environment because neither
needs internet access.

Approach C (hybrid semantic) is NOT run here -- this sandbox has no route to
huggingface.co (confirmed by the "Semantic embedding backend unavailable"
fallback message every run produces). Approach C must be run on an
internet-connected machine using the identical harness in
`run_full_evaluation_semantic.py` (companion script, same structure, only
the embedder differs) -- see evaluation/README.md for exact commands.

No ground-truth Shopify-taxonomy labels exist in the source data (verified:
the only category-like columns are `Product Category` / `Product Sub
Category`, which are the SELLER's own coarse merchandising categories, not
Shopify taxonomy IDs). Accuracy is therefore explicitly reported as NOT
MEASURABLE, not estimated or fabricated.

Output: evaluation/baseline_results.csv, evaluation/metrics.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prototype.run_prototype import load_products, _load_taxonomy  # noqa: E402
from taxonomy.classification.classifier import (  # noqa: E402
    CategoryIndex,
    build_product_text,
    decide_status,
    has_usable_text,
)
from taxonomy.classification.embedder import TfidfEmbedder  # noqa: E402

PRODUCTS_PATH = sys.argv[1] if len(sys.argv) > 1 else None
CATEGORIES_PATH = "../data/categories_trimmed.json"
ATTRIBUTES_PATH = "../data/attributes_trimmed.json"
OUT_DIR = Path(__file__).resolve().parent


def classify_one(index: CategoryIndex, row: dict, *, use_fixes: bool) -> dict:
    title = row.get("title") or ""
    description = row.get("description") or ""
    product_type = row.get("product_type") or ""

    if not has_usable_text(title, description, product_type):
        return {"predicted": "", "confidence": 0.0, "status": "NEEDS_REVIEW", "reason": "no usable text"}

    text = build_product_text(
        title=title, description=description, bullets=row.get("bullets") or "",
        product_type=product_type, materials=row.get("materials") or "", color=row.get("color") or "",
        head_noun_boost=use_fixes,
    )
    matches = index.query(text, top_k=3, source_category=product_type if use_fixes else None)
    status, reason = decide_status(matches)
    top = matches[0] if matches else None
    return {
        "predicted": top.full_name if top else "",
        "confidence": top.confidence if top else 0.0,
        "status": status,
        "reason": reason,
    }


def main() -> None:
    if not PRODUCTS_PATH:
        print("Usage: python run_full_baseline_comparison.py <path-to-Product_List.xlsx>")
        sys.exit(1)

    print(f"Loading products from {PRODUCTS_PATH} ...")
    rows = load_products(PRODUCTS_PATH, limit=None)
    print(f"Loaded {len(rows)} product rows (raw, including size/color variants).")

    print("Loading taxonomy and building TF-IDF index (once) ...")
    t_index_start = time.time()
    records, _ = _load_taxonomy(CATEGORIES_PATH, ATTRIBUTES_PATH)
    index = CategoryIndex(embedder=TfidfEmbedder(), records=records).build()
    index_build_time = time.time() - t_index_start
    print(f"Index built in {index_build_time:.2f}s over {len(records)} categories.")

    results = []
    t0 = time.time()
    for i, row in enumerate(rows):
        a = classify_one(index, row, use_fixes=False)
        b = classify_one(index, row, use_fixes=True)
        results.append({
            "sku": row.get("sku", ""),
            "title": row.get("title", ""),
            "source_category": row.get("product_type", ""),
            "baseline_category": a["predicted"],
            "baseline_confidence": a["confidence"],
            "baseline_needs_review": a["status"] != "CLASSIFIED",
            "improved_lexical_category": b["predicted"],
            "improved_lexical_confidence": b["confidence"],
            "improved_lexical_needs_review": b["status"] != "CLASSIFIED",
            "predictions_differ": a["predicted"] != b["predicted"],
        })
        if (i + 1) % 500 == 0:
            print(f"  processed {i + 1}/{len(rows)}")
    classification_time = time.time() - t0

    df = pd.DataFrame(results)
    out_csv = OUT_DIR / "baseline_results.csv"
    df.to_csv(out_csv, index=False)

    metrics = {
        "products_evaluated": len(df),
        "accuracy": "NOT MEASURABLE - no ground-truth Shopify taxonomy labels in source data",
        "index_build_time_sec": round(index_build_time, 2),
        "classification_time_sec": round(classification_time, 2),
        "products_per_sec": round(len(df) / classification_time, 2) if classification_time else None,
        "approach_a_original_tfidf": {
            "needs_review_count": int(df["baseline_needs_review"].sum()),
            "needs_review_pct": round(100 * df["baseline_needs_review"].mean(), 2),
            "auto_classified_count": int((~df["baseline_needs_review"]).sum()),
            "mean_confidence_all": round(df["baseline_confidence"].mean(), 2),
            "mean_confidence_auto_classified": round(
                df.loc[~df["baseline_needs_review"], "baseline_confidence"].mean(), 2
            ) if (~df["baseline_needs_review"]).any() else None,
        },
        "approach_b_improved_lexical": {
            "needs_review_count": int(df["improved_lexical_needs_review"].sum()),
            "needs_review_pct": round(100 * df["improved_lexical_needs_review"].mean(), 2),
            "auto_classified_count": int((~df["improved_lexical_needs_review"]).sum()),
            "mean_confidence_all": round(df["improved_lexical_confidence"].mean(), 2),
            "mean_confidence_auto_classified": round(
                df.loc[~df["improved_lexical_needs_review"], "improved_lexical_confidence"].mean(), 2
            ) if (~df["improved_lexical_needs_review"]).any() else None,
        },
        "predictions_that_differ_between_a_and_b": int(df["predictions_differ"].sum()),
        "predictions_that_differ_pct": round(100 * df["predictions_differ"].mean(), 2),
        "approach_c_hybrid_semantic": "NOT RUN - requires huggingface.co access unavailable in this sandbox; "
                                       "run run_full_evaluation_semantic.py on an internet-connected machine",
    }

    with open(OUT_DIR / "metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)

    print("\n" + "=" * 70)
    print("METRICS (measured, not estimated)")
    print("=" * 70)
    print(json.dumps(metrics, indent=2))
    print(f"\nWrote {out_csv} and {OUT_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
