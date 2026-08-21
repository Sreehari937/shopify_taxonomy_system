"""
Companion to run_full_baseline_comparison.py -- run this on an internet-
connected machine (this sandbox cannot reach huggingface.co, confirmed by
every HybridEmbedder run falling back to lexical-only). Requires:

    pip install sentence-transformers

First run downloads sentence-transformers/all-MiniLM-L6-v2 (~90MB) and
caches it under your user profile (~/.cache/huggingface on Linux/Mac,
%USERPROFILE%\\.cache\\huggingface on Windows). Category embeddings are
additionally cached to disk under taxonomy/classification/.embedding_cache/
(see embedder._EmbeddingDiskCache) so re-running this script, or the Django
app, never re-embeds the ~14,600-category corpus twice.

Usage:
    python run_full_evaluation_semantic.py <path-to-Product_List.xlsx> [--sweep]

Without --sweep: runs once at the default 0.6 semantic / 0.4 lexical weight.
With --sweep: additionally evaluates weights 0.3/0.7 through 0.8/0.2 on a
1,000-product SAMPLE (not the full catalogue -- a full-catalogue sweep at
6 weights would take 6x as long as the single run below for marginal
signal, and weight selection doesn't need the full corpus to be reliable).
Reports which weight yields the fewest NEEDS_REVIEW at equal-or-higher mean
confidence, but does NOT auto-select a "best" weight without ground truth
to validate against -- see the printed caveat.

Output: evaluation/hybrid_results.csv, evaluation/weight_sweep.csv (if --sweep),
        evaluation/metrics_semantic.json
"""
from __future__ import annotations

import argparse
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
from taxonomy.classification.embedder import HybridEmbedder  # noqa: E402

CATEGORIES_PATH = "../data/categories_trimmed.json"
ATTRIBUTES_PATH = "../data/attributes_trimmed.json"
OUT_DIR = Path(__file__).resolve().parent.parent / "evaluation"
SWEEP_WEIGHTS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
SWEEP_SAMPLE_SIZE = 1000


def classify_one(index: CategoryIndex, row: dict) -> dict:
    title = row.get("title") or ""
    description = row.get("description") or ""
    product_type = row.get("product_type") or ""
    if not has_usable_text(title, description, product_type):
        return {"predicted": "", "confidence": 0.0, "status": "NEEDS_REVIEW", "reason": "no usable text"}
    text = build_product_text(
        title=title, description=description, bullets=row.get("bullets") or "",
        product_type=product_type, materials=row.get("materials") or "", color=row.get("color") or "",
    )
    matches = index.query(text, top_k=3, source_category=product_type)
    status, reason = decide_status(matches)
    top = matches[0] if matches else None
    return {"predicted": top.full_name if top else "", "confidence": top.confidence if top else 0.0,
            "status": status, "reason": reason}


def run_full(rows: list[dict], records) -> tuple[pd.DataFrame, dict]:
    print("Building HybridEmbedder index over full taxonomy (downloads model on first run) ...")
    t0 = time.time()
    embedder = HybridEmbedder(semantic_weight=0.6)
    index = CategoryIndex(embedder=embedder, records=records).build()
    index_time = time.time() - t0
    semantic_ok = embedder._semantic_ok()
    print(f"Index built in {index_time:.1f}s. Semantic backend available: {semantic_ok}")
    if not semantic_ok:
        print("WARNING: semantic backend unavailable even on this machine -- check internet access to "
              "huggingface.co, or run `pip install sentence-transformers` if not yet installed. "
              "Results below are lexical-only, same as run_full_baseline_comparison.py Approach B.")

    results = []
    t0 = time.time()
    for i, row in enumerate(rows):
        r = classify_one(index, row)
        results.append({
            "sku": row.get("sku", ""), "title": row.get("title", ""),
            "source_category": row.get("product_type", ""),
            "predicted_category": r["predicted"], "confidence": r["confidence"],
            "status": r["status"], "reason": r["reason"],
        })
        if (i + 1) % 500 == 0:
            print(f"  processed {i + 1}/{len(rows)}")
    classify_time = time.time() - t0

    df = pd.DataFrame(results)
    metrics = {
        "semantic_backend_available": semantic_ok,
        "products_evaluated": len(df),
        "index_build_time_sec": round(index_time, 2),
        "classification_time_sec": round(classify_time, 2),
        "products_per_sec": round(len(df) / classify_time, 2) if classify_time else None,
        "needs_review_count": int((df.status == "NEEDS_REVIEW").sum()),
        "needs_review_pct": round(100 * (df.status == "NEEDS_REVIEW").mean(), 2),
        "auto_classified_count": int((df.status == "CLASSIFIED").sum()),
        "mean_confidence_classified": round(df.loc[df.status == "CLASSIFIED", "confidence"].mean(), 2)
        if (df.status == "CLASSIFIED").any() else None,
    }
    return df, metrics


def run_sweep(rows: list[dict], records) -> pd.DataFrame:
    sample = rows[:SWEEP_SAMPLE_SIZE]
    print(f"\nRunning weight sweep on a {len(sample)}-product sample (not full catalogue -- see docstring) ...")
    rows_out = []
    for w in SWEEP_WEIGHTS:
        embedder = HybridEmbedder(semantic_weight=w)
        index = CategoryIndex(embedder=embedder, records=records).build()
        n_review, n_classified, conf_sum = 0, 0, 0.0
        for row in sample:
            r = classify_one(index, row)
            if r["status"] == "CLASSIFIED":
                n_classified += 1
                conf_sum += r["confidence"]
            else:
                n_review += 1
        rows_out.append({
            "semantic_weight": w, "lexical_weight": round(1 - w, 2),
            "needs_review_count": n_review, "needs_review_pct": round(100 * n_review / len(sample), 2),
            "auto_classified_count": n_classified,
            "mean_confidence_classified": round(conf_sum / n_classified, 2) if n_classified else None,
        })
        print(f"  weight={w}: needs_review={n_review}/{len(sample)}, "
              f"mean_conf={rows_out[-1]['mean_confidence_classified']}")
    return pd.DataFrame(rows_out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("products_path")
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(exist_ok=True)
    print(f"Loading products from {args.products_path} ...")
    rows = load_products(args.products_path, limit=None)
    records, _ = _load_taxonomy(CATEGORIES_PATH, ATTRIBUTES_PATH)
    print(f"Loaded {len(rows)} products, {len(records)} categories.\n")

    df, metrics = run_full(rows, records)
    df.to_csv(OUT_DIR / "hybrid_results.csv", index=False)
    with open(OUT_DIR / "metrics_semantic.json", "w") as fh:
        json.dump(metrics, fh, indent=2)
    print("\n" + "=" * 70)
    print("FULL-CATALOGUE SEMANTIC METRICS")
    print("=" * 70)
    print(json.dumps(metrics, indent=2))

    if args.sweep:
        sweep_df = run_sweep(rows, records)
        sweep_df.to_csv(OUT_DIR / "weight_sweep.csv", index=False)
        print("\n" + "=" * 70)
        print("WEIGHT SWEEP (on sample, NOT full catalogue)")
        print("=" * 70)
        print(sweep_df.to_string(index=False))
        print(
            "\nCAVEAT: this sweep picks a weight by NEEDS_REVIEW rate and mean confidence alone -- "
            "there is no ground-truth label in this dataset to validate actual accuracy against. "
            "A lower NEEDS_REVIEW rate is not proof of a better weight; it could mean the model is "
            "more confidently wrong. Do not treat the argmax of this table as a validated optimum -- "
            "treat it as a starting point for manual spot-checking a review sample."
        )

    print(f"\nWrote results to {OUT_DIR}/")


if __name__ == "__main__":
    main()
