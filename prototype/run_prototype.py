"""
Standalone prototype (deliverable #15): demonstrates the full classification
pipeline end-to-end on the real supplied product list and the real Shopify
Product Taxonomy, WITHOUT needing Django, MariaDB, Celery, or Redis running.

This intentionally reuses the exact same `taxonomy/classification/*` modules
that the Django/Celery app uses (see ../taxonomy/classification/classifier.py) --
it is not a separate reimplementation. That's the point: the pure-Python
classification core is framework-agnostic, so it can be exercised here with
plain multiprocessing standing in for Celery, and a CSV/DataFrame standing in
for the DB, and then dropped into the real app unchanged.

Usage:
    python run_prototype.py \
        --products ../data/Product_List.xlsx \
        --categories ../data/categories_trimmed.json \
        --attributes ../data/attributes_trimmed.json \
        --limit 500 \
        --workers 8 \
        --out results.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # let us import taxonomy.classification.*

from taxonomy.classification.classifier import (  # noqa: E402
    CategoryIndex,
    CategoryRecord,
    build_product_text,
    decide_status,
    extract_attributes,
    has_usable_text,
)
from taxonomy.classification.embedder import (  # noqa: E402
    DEFAULT_SEMANTIC_MODEL,
    HybridEmbedder,
    TfidfEmbedder,
)

# --------------------------------------------------------------------------
# Global, per-process state (each worker process builds its own index once --
# mirrors how each Celery worker process builds `_category_index` once in
# taxonomy/tasks.py rather than per task).
# --------------------------------------------------------------------------
_INDEX: CategoryIndex | None = None
_CATEGORY_ATTRS: dict[int, dict[str, list[str]]] = {}


def _init_worker(categories_path: str, attributes_path: str, use_semantic: bool = False) -> None:
    global _INDEX, _CATEGORY_ATTRS
    records, attr_map = _load_taxonomy(categories_path, attributes_path)
    embedder = HybridEmbedder() if use_semantic else TfidfEmbedder()
    _INDEX = CategoryIndex(embedder=embedder, records=records).build()
    _CATEGORY_ATTRS = attr_map


def _load_taxonomy(categories_path: str, attributes_path: str):
    with open(categories_path, encoding="utf-8") as fh:
        raw_categories = json.load(fh)
    with open(attributes_path, encoding="utf-8") as fh:
        raw_attributes = json.load(fh)

    attr_by_gid = {a["id"]: a for a in raw_attributes}

    records: list[CategoryRecord] = []
    is_parent = {c["parent_id"] for c in raw_categories if c.get("parent_id")}
    category_attrs: dict[int, dict[str, list[str]]] = {}

    for idx, c in enumerate(raw_categories):
        # NOTE: Shopify's own taxonomy guidance is to assign the *most specific
        # applicable* category, but a non-leaf node is a perfectly valid target
        # when no child fits better (e.g. a plain sofa that isn't specifically a
        # sofa bed, sectional, or loveseat should land on "Furniture > Sofas",
        # not be forced into the wrong child). So every node -- leaf or not --
        # is matchable; specificity is handled by the ranking itself, since a
        # correctly-matching child will out-score its own parent in practice.
        is_leaf = c["id"] not in is_parent
        search_text = f"{c['name']} {c['full_name'].replace('>', ' ')}".lower()
        records.append(CategoryRecord(
            id=idx, name=c["name"], full_name=c["full_name"], search_text=search_text, is_leaf=True,
            vertical=c.get("vertical", c["full_name"].split(">")[0].strip()),
        ))
        attrs_for_cat = {}
        for attr_id in c.get("attribute_ids", []):
            attr = attr_by_gid.get(attr_id)
            if attr:
                attrs_for_cat[attr["name"]] = [v["name"] for v in attr.get("values", [])]
        category_attrs[idx] = attrs_for_cat

    return records, category_attrs


# --------------------------------------------------------------------------
# Per-product classification (runs in a worker process, mirrors classify_one_product)
# --------------------------------------------------------------------------

def _classify_row(row: dict, use_fixes: bool = True) -> dict:
    """Pure function: dict in, dict out. This is deliberately the same shape
    as `taxonomy.tasks._run_classification`, minus the Django ORM reads/writes,
    so error isolation logic (try/except per row) mirrors production."""
    try:
        title = row.get("title") or ""
        description = row.get("description") or ""
        bullets = row.get("bullets") or ""
        product_type = row.get("product_type") or ""
        brand = row.get("brand") or ""
        materials = row.get("materials") or ""
        color = row.get("color") or ""
        has_image = bool(row.get("has_image"))

        if not has_usable_text(title, description, product_type):
            if not has_image:
                return {
                    **_base_result(row), "status": "NEEDS_REVIEW",
                    "reason": "No usable title/description/product_type and no image available.",
                }
            # In production this path calls image_handler.fetch_image/embed_image.
            # This offline prototype has no network-reachable vision model
            # (see image_handler.py docstring), so it is flagged for review
            # rather than silently guessing -- the *correct* resilience
            # behavior, not a shortcut.
            return {
                **_base_result(row), "status": "NEEDS_REVIEW",
                "reason": "Text-sparse product; would route to image-based classification in production.",
            }

        text = build_product_text(
            title=title, description=description, bullets=bullets,
            product_type=product_type, brand=brand, materials=materials, color=color,
            head_noun_boost=use_fixes,
        )
        matches = _INDEX.query(text, top_k=5, source_category=product_type if use_fixes else None)
        status, reason = decide_status(matches)
        best = matches[0] if matches else None

        attributes = []
        if best is not None:
            category_attrs = _CATEGORY_ATTRS.get(best.category_id, {})
            attributes = extract_attributes(text, color, materials, category_attrs)

        return {
            **_base_result(row),
            "predicted_category": best.full_name if best else "",
            "confidence": best.confidence if best else 0.0,
            "status": status,
            "reason": reason,
            "alternatives": "; ".join(f"{m.full_name} ({m.confidence:.1f})" for m in matches[1:4]),
            "detected_attributes": "; ".join(
                f"{a.attribute_name}={a.value_name} ({a.confidence:.0f}%)" for a in attributes
            ),
        }
    except Exception as exc:  # noqa: BLE001 - a single bad row must never kill the batch
        return {**_base_result(row), "status": "FAILED", "reason": f"Unhandled error: {exc}"}


def _base_result(row: dict) -> dict:
    return {
        "sku": row.get("sku", ""),
        "title": row.get("title", ""),
        "source_category": row.get("product_type", ""),
        "predicted_category": "",
        "confidence": 0.0,
        "status": "",
        "reason": "",
        "alternatives": "",
        "detected_attributes": "",
    }


# --------------------------------------------------------------------------
# Ingestion (requirement #1 + #5: tolerate missing columns/values)
# --------------------------------------------------------------------------

COLUMN_MAP = {
    "sku": ["Product Number", "SKU", "Model Number"],
    "title": ["Product Name", "Title"],
    "description": ["Product Description", "Description"],
    "bullets": ["Bullets"],
    "product_type": ["Product Category"],
    "sub_type": ["Product Sub Category"],
    "brand": ["Collection Name", "Brand"],
    "materials": ["Materials"],
    "color": ["Product Color", "Color"],
}


def load_products(path: str, limit: int | None, offset: int = 0) -> list[dict]:
    if path.endswith(".xlsx"):
        df = pd.read_excel(path, engine="openpyxl")
    else:
        df = pd.read_csv(path)
    df = df.where(pd.notnull(df), None)
    if offset:
        df = df.iloc[offset:]
    if limit:
        df = df.head(limit)

    image_cols = [c for c in df.columns if str(c).startswith("Image ")]

    rows = []
    for _, r in df.iterrows():
        row = {}
        for field, candidates in COLUMN_MAP.items():
            for c in candidates:
                if c in df.columns and r.get(c):
                    row[field] = str(r[c]).strip()
                    break
            row.setdefault(field, "")
        row["has_image"] = any(r.get(c) for c in image_cols)
        rows.append(row)
    return rows


# --------------------------------------------------------------------------
# Batch orchestration (multiprocessing stands in for Celery's worker pool)
# --------------------------------------------------------------------------

def run(products_path: str, categories_path: str, attributes_path: str,
        limit: int | None, workers: int, out_path: str, use_semantic: bool = False,
        use_fixes: bool = True, offset: int = 0) -> None:
    print(f"Loading products from {products_path} ...")
    rows = load_products(products_path, limit, offset)
    print(f"Loaded {len(rows)} products.")

    if use_semantic:
        print(f"Semantic mode: first index build will download '{DEFAULT_SEMANTIC_MODEL}' "
              "from huggingface.co if not already cached locally (~90MB, one-time).")

    print("Building category index from Shopify taxonomy (this happens once, not per product) ...")
    t0 = time.time()
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(categories_path, attributes_path, use_semantic),
    ) as pool:
        print(f"Index build warmed across {workers} worker processes in {time.time() - t0:.1f}s.")
        futures = [pool.submit(_classify_row, row, use_fixes) for row in rows]
        results = []
        completed = 0
        for fut in as_completed(futures):
            results.append(fut.result())
            completed += 1
            if completed % 200 == 0 or completed == len(rows):
                print(f"  processed {completed}/{len(rows)}")

    elapsed = time.time() - t0
    out_df = pd.DataFrame(results)
    out_df.to_csv(out_path, index=False)

    status_counts = out_df["status"].value_counts().to_dict()
    print("\n--- Summary ---")
    print(f"Processed {len(rows)} products in {elapsed:.1f}s ({len(rows) / elapsed:.1f} products/sec)")
    print(f"Status breakdown: {status_counts}")
    print(f"Mean confidence (classified only): "
          f"{out_df.loc[out_df.status == 'CLASSIFIED', 'confidence'].mean():.1f}")
    print(f"Results written to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--products", required=True)
    parser.add_argument("--categories", required=True)
    parser.add_argument("--attributes", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--offset", type=int, default=0, help="Skip the first N rows (for chunked full-catalogue runs).")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", default="results.csv")
    parser.add_argument(
        "--semantic", action="store_true",
        help="Use the hybrid semantic+lexical embedder (HybridEmbedder) instead of pure TF-IDF. "
             "Requires: pip install sentence-transformers, and internet access to huggingface.co "
             "on first run (downloads ~90MB, cached afterward).",
    )
    parser.add_argument(
        "--no-fixes", action="store_true",
        help="Disable head-noun weighting + vertical/outdoor penalties, reproducing the "
             "original TF-IDF baseline exactly (for A/B evaluation).",
    )
    args = parser.parse_args()

    run(args.products, args.categories, args.attributes, args.limit, args.workers, args.out,
        args.semantic, use_fixes=not args.no_fixes, offset=args.offset)
