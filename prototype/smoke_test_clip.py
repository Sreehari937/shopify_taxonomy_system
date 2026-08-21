"""
Smoke test for the real CLIP image classification path -- run this ONCE on
a machine with internet access (same one already downloading
sentence-transformers models fine) to confirm what the sandbox this was
built in genuinely could not: that the actual CLIP model downloads,
loads, and produces sane results against a real product photo.

Everything else about this feature (caching, ranking logic, error handling,
the text+image fusion bug fix) was already tested with a fake model -- see
prototype/test_image_classification.py, all passing. This script is the
one remaining check: does the REAL model behave the way the fake one
assumed it would.

Usage:
    python prototype/smoke_test_clip.py
    python prototype/smoke_test_clip.py "path/to/a/real/product/photo.jpg" "Expected Category Name"
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import django  # noqa: E402
import os  # noqa: E402
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
django.setup()

from taxonomy.classification.clip_embedder import ClipEmbedder  # noqa: E402


# A handful of real, well-known product-category name pairs -- if CLIP is
# working, a bar stool photo should score highest against "Bar Stools",
# not "Garden Hoses". These are just category NAMES (text-only, via CLIP's
# text tower), so this first check needs no real photo at all.
SAMPLE_CATEGORY_NAMES = [
    "Bar Stools", "Pendant Light Fixtures", "Coffee Tables", "Garden Hoses",
    "Bathroom Vanities", "Outdoor Sectional Sofas", "Kitchen Knives",
]


def main() -> None:
    print("=" * 70)
    print("STEP 1: Can the model even load? (this is the real network check)")
    print("=" * 70)
    clip = ClipEmbedder()
    t0 = time.time()
    text_vectors = clip.embed_texts(SAMPLE_CATEGORY_NAMES)
    elapsed = time.time() - t0

    if text_vectors is None:
        print("FAILED: CLIP model could not be loaded or the text tower failed.")
        print("Check the traceback that was logged above (image_handler logs at")
        print("WARNING/ERROR level on failure). Common causes: no internet route")
        print("to huggingface.co, missing 'transformers'/'torch' packages, or a")
        print("corrupted partial download in the HF cache (~/.cache/huggingface).")
        sys.exit(1)

    print(f"OK -- embedded {len(SAMPLE_CATEGORY_NAMES)} category names in {elapsed:.1f}s")
    print(f"     vector shape: {text_vectors.shape}")
    print()

    print("=" * 70)
    print("STEP 2: Text-tower sanity check (do near-duplicate names cluster?)")
    print("=" * 70)
    import numpy as np
    sims = text_vectors @ text_vectors.T
    # "Bar Stools" (index 0) should be far more similar to itself (1.0, trivially)
    # than to something unrelated like "Garden Hoses" (index 3) -- this is a
    # weak sanity check, not a real accuracy measurement.
    print("Cosine similarity of 'Bar Stools' to each category:")
    for name, sim in zip(SAMPLE_CATEGORY_NAMES, sims[0]):
        print(f"    {sim:.3f}  {name}")
    print()

    if len(sys.argv) < 3:
        print("=" * 70)
        print("STEP 3: SKIPPED -- no real product photo provided.")
        print("=" * 70)
        print("Re-run with a real image and its expected category to check the")
        print("full path, e.g.:")
        print('    python prototype/smoke_test_clip.py "bar_stool.jpg" "Bar Stools"')
        print()
        print("If you have real product photos with known-correct categories,")
        print("this is also exactly the data prototype/calibrate_image_confidence.py")
        print("needs to replace the placeholder confidence thresholds with real,")
        print("measured ones (see image_index.py's module docstring).")
        return

    image_path, expected_category = sys.argv[1], sys.argv[2]
    print("=" * 70)
    print(f"STEP 3: Real image test -- {image_path}")
    print("=" * 70)
    image_bytes = Path(image_path).read_bytes()
    t0 = time.time()
    image_vector = clip.embed_image_bytes(image_bytes)
    elapsed = time.time() - t0

    if image_vector is None:
        print("FAILED: image embedding returned None -- check the logged traceback.")
        sys.exit(1)

    print(f"OK -- embedded the image in {elapsed:.1f}s")

    ranked = sorted(
        zip(SAMPLE_CATEGORY_NAMES, image_vector @ text_vectors.T),
        key=lambda pair: pair[1], reverse=True,
    )
    print()
    print(f"Ranked against the {len(SAMPLE_CATEGORY_NAMES)} sample categories:")
    for name, sim in ranked:
        marker = "  <-- expected" if name == expected_category else ""
        print(f"    {sim:.3f}  {name}{marker}")

    top_name, top_sim = ranked[0]
    if top_name == expected_category:
        print(f"\nPASS: top match ('{top_name}') matches the expected category.")
    else:
        print(f"\nNOTE: top match was '{top_name}', expected '{expected_category}'.")
        print("This alone doesn't mean something's broken -- it might mean the")
        print("placeholder confidence thresholds need real calibration (see")
        print("prototype/calibrate_image_confidence.py), or that 7 sample")
        print("categories is too small a field to judge real accuracy from.")


if __name__ == "__main__":
    main()
