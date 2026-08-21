"""
Load the Shopify Product Taxonomy into the DB from the flat, trimmed JSON
files shipped in `data/` (categories_trimmed.json / attributes_trimmed.json).

IMPORTANT -- format note (fixed after a real bug was caught by actually
running this command against a live DB): this command previously expected
Shopify's raw nested JSON shape ({"verticals": [{"categories": [...]}]},
{"attributes": [...]}) directly from github.com/Shopify/product-taxonomy.
The files actually shipped in this repo's `data/` folder are pre-flattened
lists (id/name/full_name/parent_id/level/vertical/attribute_ids per row) --
the same format `prototype/run_prototype.py` already parses. Those two
formats are NOT interchangeable, and the mismatch was never caught until
this command was run for the first time against a real database. Rather
than maintain two separate parsers for two formats, this command now reads
the same flat format the prototype uses, so there is exactly one taxonomy
data format for the whole project.

Usage:
    python manage.py load_taxonomy \
        --categories data/categories_trimmed.json \
        --attributes data/attributes_trimmed.json

Idempotent: uses `update_or_create` keyed on `shopify_gid`, so re-running
after refreshing the data files just upserts the diff.
"""
from __future__ import annotations

import json
from typing import Any

from django.core.management.base import BaseCommand, CommandParser
from django.db import transaction

from taxonomy.models import Attribute, AttributeValue, Category, CategoryAttribute


def _gid_suffix(gid: str) -> str:
    """gid://shopify/TaxonomyCategory/ap-2-1-1 -> ap-2-1-1"""
    return gid.rsplit("/", 1)[-1]


class Command(BaseCommand):
    help = "Import the Shopify Product Taxonomy category and attribute reference data (flat/trimmed format)."

    def add_arguments(self, parser: CommandParser) -> None:
        parser.add_argument("--categories", required=True, help="Path to categories_trimmed.json")
        parser.add_argument("--attributes", required=True, help="Path to attributes_trimmed.json")

    def handle(self, *args: Any, **options: Any) -> None:
        self._load_attributes(options["attributes"])
        self._load_categories(options["categories"])
        self.stdout.write(self.style.SUCCESS("Taxonomy import complete."))

    @transaction.atomic
    def _load_attributes(self, path: str) -> None:
        with open(path, encoding="utf-8") as fh:
            attrs = json.load(fh)  # flat list: [{"id","name","handle","values":[...]}, ...]

        self.stdout.write(f"Importing {len(attrs)} attributes...")
        for a in attrs:
            attribute, _ = Attribute.objects.update_or_create(
                shopify_gid=a["id"],
                defaults={"name": a["name"], "handle": a["handle"]},
            )
            for v in a.get("values", []):
                AttributeValue.objects.update_or_create(
                    shopify_gid=v["id"],
                    defaults={"attribute": attribute, "name": v["name"], "handle": v["handle"]},
                )

    @transaction.atomic
    def _load_categories(self, path: str) -> None:
        with open(path, encoding="utf-8") as fh:
            flat = json.load(fh)  # flat list, already sorted by nothing in particular

        # Parents must exist before children -- sort by level (root=0 first).
        flat = sorted(flat, key=lambda c: c["level"])

        self.stdout.write(f"Importing {len(flat)} categories...")
        attr_cache = {a.shopify_gid: a for a in Attribute.objects.all()}
        gid_to_category: dict[str, Category] = {}
        is_parent: set[str] = {c["parent_id"] for c in flat if c.get("parent_id")}

        for c in flat:
            parent = gid_to_category.get(c.get("parent_id")) if c.get("parent_id") else None
            parent_path = parent.path if parent else ""
            suffix = _gid_suffix(c["id"])
            path_value = f"{parent_path}/{suffix}" if parent_path else suffix

            category, _ = Category.objects.update_or_create(
                shopify_gid=c["id"],
                defaults={
                    "name": c["name"],
                    "full_name": c["full_name"],
                    "parent": parent,
                    "path": path_value,
                    "level": c["level"],
                    "vertical": c.get("vertical", c["full_name"].split(">")[0].strip()),
                    "is_leaf": c["id"] not in is_parent,
                    "search_text": self._build_search_text(c),
                },
            )
            gid_to_category[c["id"]] = category

            for attr_gid in c.get("attribute_ids", []):
                attribute = attr_cache.get(attr_gid)
                if attribute is None:
                    continue  # attribute not present in attributes_trimmed.json (shouldn't normally happen)
                CategoryAttribute.objects.update_or_create(category=category, attribute=attribute)

    @staticmethod
    def _build_search_text(c: dict) -> str:
        """Lower-cased blob used to build the text-matching index (TF-IDF /
        embeddings). Includes ancestor breadcrumb terms so a query for
        'sofa' still surfaces 'Living Room > Sofas & Armchairs > ...'."""
        return f"{c['name']} {c['full_name'].replace('>', ' ')}".lower()
