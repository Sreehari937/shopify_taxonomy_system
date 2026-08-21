"""
Real calibration for the image-confidence mapping in image_index.py.

CONTEXT: `_DEFAULT_SIM_FLOOR`/`_DEFAULT_SIM_CEILING` in image_index.py are
explicitly labelled placeholders sourced from commonly-reported CLIP
similarity ranges, NOT measured on this project's own data -- because this
was built in a sandbox with no route to real product photos or
huggingface.co. This script is how to replace them with real numbers,
using the exact same "positive probes vs. negative probes" methodology
already used (and validated) for the text-confidence fix earlier this
project -- see classifier.py's "Confidence overstatement fix" section for
the full reasoning; this is that same idea applied to the image modality.

USAGE:
    Prepare a small CSV of real, human-verified (image_path, correct_category_name)
    pairs -- ideally 30-50+, pulled from products you're confident are
    correctly categorized already. Then:

        python prototype/calibrate_image_confidence.py labeled_images.csv

    CSV format (header row required):
        image_path,category_name
        C:\photos\bar_stool_1.jpg,Bar Stools
        C:\photos\pendant_light_1.jpg,Pendant Light Fixtures
        ...

    This measures:
      - POSITIVE: cosine similarity between each image and its OWN correct
        category's CLIP text embedding (real photo, real correct answer)
      - NEGATIVE: cosine similarity between each image and a few OTHER,
        clearly-wrong categories' embeddings (real photo, deliberately
        wrong answer)
    ...then reports where the two distributions actually separate, and
    prints the exact _DEFAULT_SIM_FLOOR/_DEFAULT_SIM_CEILING values to
    paste into image_index.py.
"""
from __future__ import annotations

import csv
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
import django  # noqa: E402
django.setup()

import numpy as np  # noqa: E402

from taxonomy.classification.clip_embedder import ClipEmbedder  # noqa: E402


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    csv_path = Path(sys.argv[1])
    rows = list(csv.DictReader(csv_path.open(newline="", encoding="utf-8-sig")))
    if len(rows) < 15:
        print(f"Only {len(rows)} labeled examples -- same lesson as the text-confidence fix:")
        print("too few examples produces another guessed constant, not a measured one.")
        print("Aim for 30+ before trusting the output of this script.")

    clip = ClipEmbedder()
    unique_categories = sorted({r["category_name"] for r in rows})
    print(f"Embedding {len(unique_categories)} unique category names with CLIP's text tower...")
    category_vectors = clip.embed_texts(unique_categories)
    if category_vectors is None:
        print("FAILED: CLIP model unavailable. Run prototype/smoke_test_clip.py first.")
        sys.exit(1)
    name_to_vec = dict(zip(unique_categories, category_vectors))

    positive_sims: list[float] = []
    negative_sims: list[float] = []
    rng = random.Random(13)

    for i, row in enumerate(rows):
        image_path, correct_name = row["image_path"], row["category_name"]
        try:
            image_bytes = Path(image_path).read_bytes()
        except OSError as exc:
            print(f"  [{i+1}/{len(rows)}] SKIP (couldn't read {image_path}): {exc}")
            continue

        image_vec = clip.embed_image_bytes(image_bytes)
        if image_vec is None:
            print(f"  [{i+1}/{len(rows)}] SKIP (embedding failed): {image_path}")
            continue

        positive_sims.append(float(image_vec @ name_to_vec[correct_name]))

        wrong_choices = [n for n in unique_categories if n != correct_name]
        for wrong_name in rng.sample(wrong_choices, min(3, len(wrong_choices))):
            negative_sims.append(float(image_vec @ name_to_vec[wrong_name]))

        print(f"  [{i+1}/{len(rows)}] {Path(image_path).name} -> {correct_name}: sim={positive_sims[-1]:.3f}")

    if len(positive_sims) < 10 or len(negative_sims) < 10:
        print("\nNot enough successfully-embedded examples to calibrate from. Fix the")
        print("skipped rows above (bad paths or embedding failures) and re-run.")
        sys.exit(1)

    pos_sorted, neg_sorted = sorted(positive_sims), sorted(negative_sims)
    print("\n" + "=" * 60)
    print(f"POSITIVE (real photo vs. its own correct category), n={len(pos_sorted)}")
    print(f"  min={pos_sorted[0]:.3f}  p10={pos_sorted[len(pos_sorted)//10]:.3f}  "
          f"median={pos_sorted[len(pos_sorted)//2]:.3f}  max={pos_sorted[-1]:.3f}")
    print(f"NEGATIVE (real photo vs. a deliberately wrong category), n={len(neg_sorted)}")
    print(f"  min={neg_sorted[0]:.3f}  median={neg_sorted[len(neg_sorted)//2]:.3f}  "
          f"p90={neg_sorted[int(len(neg_sorted)*0.9)]:.3f}  max={neg_sorted[-1]:.3f}")

    floor = neg_sorted[int(len(neg_sorted) * 0.90)]
    ceiling = pos_sorted[int(len(pos_sorted) * 0.25)]
    print("=" * 60)
    if ceiling <= floor:
        print("\nWARNING: positive and negative distributions did NOT separate cleanly")
        print("(ceiling <= floor). Do not trust the numbers below as-is -- this usually")
        print("means either too few examples, or CLIP genuinely struggles on this")
        print("catalogue's photos (heavily stylized/staged shots, inconsistent framing,")
        print("etc). Consider a larger sample before drawing conclusions.")
    else:
        print(f"\nMeasured values -- paste these into image_index.py:")
        print(f"    _DEFAULT_SIM_FLOOR = {floor:.4f}")
        print(f"    _DEFAULT_SIM_CEILING = {ceiling:.4f}")
        print("\n(same methodology as the text-confidence fix: floor = just above where")
        print("wrong-category noise tops out, ceiling = a conservative percentile of")
        print("genuine correct matches, not the max.)")


if __name__ == "__main__":
    main()
