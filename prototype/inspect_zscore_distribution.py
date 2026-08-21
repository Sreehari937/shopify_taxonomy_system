"""
Run this on an internet-connected machine to measure the REAL z-score
distribution under HybridEmbedder, so Z_SCORE_CAP in classifier.py can be
calibrated from actual data instead of a guess.

This sandbox cannot run sentence-transformers (no route to huggingface.co),
so Z_SCORE_CAP was calibrated from TF-IDF's measured distribution only
(z=15-30 for genuine winners) and explicitly NOT validated for the hybrid
path. This script closes that gap.

Usage:
    python inspect_zscore_distribution.py

Prints the z-score of the top-5 candidates for a spread of real product
titles, under both TfidfEmbedder and HybridEmbedder, side by side. If the
hybrid z-scores are consistently much smaller than TF-IDF's (e.g. z=2-5
instead of z=15-30), Z_SCORE_CAP is set too high for hybrid mode and every
hybrid confidence will read low/NEEDS_REVIEW-biased -- which is exactly the
symptom the full-catalogue semantic run showed (87.6% NEEDS_REVIEW vs
77.5% for lexical-only). If so, either:
  (a) lower Z_SCORE_CAP to match the hybrid distribution (will then be too
      permissive for pure-TF-IDF usage), or
  (b) give CategoryIndex.query() an embedder-aware cap (e.g. a
      `zscore_cap` param threaded from HybridEmbedder vs TfidfEmbedder),
      which is the more correct fix and is NOT yet implemented -- this
      script's job is only to produce the numbers needed to implement it
      correctly, not to guess at the fix again.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prototype.run_prototype import _load_taxonomy  # noqa: E402
from taxonomy.classification.classifier import CategoryIndex, build_product_text  # noqa: E402
from taxonomy.classification.embedder import HybridEmbedder, TfidfEmbedder  # noqa: E402

SAMPLE_PRODUCTS = [
    ("Lippa Round Marble Coffee Table", "Living Room"),
    ("Garner Bar Stool", "Bar and Dining"),
    ("Render Wall Mount Office Desk", "Office Furniture"),
    ("Stellar 1-Light Pendant Light", "Lighting"),
    ("Quantum 36 Bathroom Vanity Cabinet", "Bathroom"),
    ("Conjure Channel Tufted Armchair", "Living Room"),
]


def inspect(index: CategoryIndex, records, label: str) -> None:
    print(f"\n{'=' * 70}\n{label}\n{'=' * 70}")
    for title, ptype in SAMPLE_PRODUCTS:
        text = build_product_text(title=title, product_type=ptype)
        query_vec = index.embedder.transform([text])
        sims = index.embedder.similarity(query_vec, index._matrix)
        nonzero = sims[sims > 0]
        if len(nonzero) < 3:
            print(f"{title}: too few nonzero scores to compute z-scores")
            continue
        mean, std = float(nonzero.mean()), float(nonzero.std())
        top_idx = np.argsort(sims)[::-1][:5]
        print(f"\n{title}  (nonzero={len(nonzero)}, mean={mean:.4f}, std={std:.4f})")
        for i in top_idx:
            z = (float(sims[i]) - mean) / std if std > 1e-9 else 0.0
            print(f"  z={z:7.2f}  raw={sims[i]:.4f}  {records[i].full_name[:65]}")


def main() -> None:
    records, _ = _load_taxonomy("../data/categories_trimmed.json", "../data/attributes_trimmed.json")

    tfidf_index = CategoryIndex(embedder=TfidfEmbedder(), records=records).build()
    inspect(tfidf_index, records, "TF-IDF z-score distribution")

    hybrid_embedder = HybridEmbedder()
    hybrid_index = CategoryIndex(embedder=hybrid_embedder, records=records).build()
    if not hybrid_embedder._semantic_ok():
        print(
            "\nSemantic backend unavailable on this machine too -- check "
            "`pip install sentence-transformers` and internet access to huggingface.co. "
            "Cannot measure hybrid z-scores without it."
        )
        return
    inspect(hybrid_index, records, "HYBRID (semantic+lexical) z-score distribution")

    print(
        "\n\nCompare the z-score magnitudes between the two sections above. "
        "If hybrid z-scores are systematically smaller than TF-IDF's, "
        "Z_SCORE_CAP=25.0 in classifier.py is too high for hybrid mode -- "
        "see this script's docstring for the two correct ways to fix that."
    )


if __name__ == "__main__":
    main()
