"""
Database schema for the Shopify Taxonomy Classifier.

Design notes
------------
* `Category` uses a **materialized path** (`path`) in addition to a plain
  `parent` FK. The FK gives us cheap "children of X" queries and referential
  integrity; the path (e.g. ``"ap/ap-2/ap-2-1/ap-2-1-1"``) gives us cheap
  "all descendants of X" / "all ancestors of X" queries with a single
  `LIKE 'ap/ap-2%'` instead of recursive CTEs, which MariaDB does not
  support natively pre-10.2 and which are awkward in the ORM either way.
* `Category.level` mirrors Shopify's own 0-based depth so we never have to
  recompute it by walking `parent` chains.
* Attributes and values are taxonomy-global (Shopify re-uses e.g. "Color"
  across hundreds of categories), so they are modelled as their own tables
  and linked to categories via `CategoryAttribute` (a through-table, because
  we also want to record whether Shopify marks the attribute as required
  for that category).
* `ClassificationResult` is 1:1 with `Product` and holds the *current*
  accepted state (category + confidence + review flag). `ClassificationAlternative`
  holds the ranked runner-up categories so the UI can offer "did you mean".
  `ClassificationAttributeValue` holds the individual detected
  attribute/value pairs for the accepted category so they can be edited
  independently of the category itself.
* `BatchJob` / `BatchItem` implement checkpoint/resume: every product that
  enters a batch gets a `BatchItem` row *before* processing starts, with a
  status that is updated as work happens. A crashed worker can be restarted
  and will simply pick up rows still in `PENDING`/`PROCESSING` (see
  `taxonomy/tasks.py`), instead of the whole batch needing to be re-run.
"""
from __future__ import annotations

from django.conf import settings
from django.db import models
from django.utils import timezone


# --------------------------------------------------------------------------
# Taxonomy reference data (imported once from Shopify's product-taxonomy repo)
# --------------------------------------------------------------------------

class Category(models.Model):
    """A single node in the Shopify Product Taxonomy tree."""

    shopify_gid = models.CharField(
        max_length=128, unique=True, db_index=True,
        help_text="Shopify global id, e.g. gid://shopify/TaxonomyCategory/ap-2-1-1",
    )
    name = models.CharField(max_length=255)
    full_name = models.CharField(
        max_length=1024,
        help_text="Shopify's fully qualified breadcrumb, e.g. "
                   "'Animals & Pet Supplies > Pet Supplies > Bird Supplies > Bird Cage Accessories'",
    )
    parent = models.ForeignKey(
        "self", null=True, blank=True, related_name="children",
        on_delete=models.CASCADE,
    )
    path = models.CharField(
        max_length=512, db_index=True,
        help_text="Materialized path of shopify_gid suffixes, e.g. 'ap/ap-2/ap-2-1/ap-2-1-1'. "
                   "Enables descendant/ancestor lookups without recursive queries.",
    )
    level = models.PositiveSmallIntegerField(default=0, db_index=True)
    vertical = models.CharField(max_length=255, db_index=True, help_text="Top-level Shopify vertical name.")
    is_leaf = models.BooleanField(default=True, db_index=True)

    # Denormalized, precomputed at import time for fast retrieval scoring:
    search_text = models.TextField(
        blank=True,
        help_text="Lower-cased concatenation of name + full_name + attribute names, "
                   "used to build the TF-IDF / embedding index.",
    )

    class Meta:
        indexes = [
            models.Index(fields=["path"]),
            models.Index(fields=["vertical", "level"]),
        ]
        ordering = ["path"]

    def __str__(self) -> str:  # pragma: no cover - convenience only
        return self.full_name

    def ancestors(self) -> "models.QuerySet[Category]":
        """All ancestor categories, root-first, using the materialized path."""
        parts = self.path.split("/")[:-1]
        ancestor_paths = ["/".join(parts[: i + 1]) for i in range(len(parts))]
        return Category.objects.filter(path__in=ancestor_paths).order_by("level")

    def descendants(self) -> "models.QuerySet[Category]":
        return Category.objects.filter(path__startswith=f"{self.path}/")


class Attribute(models.Model):
    """A taxonomy attribute, e.g. 'Color', 'Material'. Shared across categories."""

    shopify_gid = models.CharField(max_length=128, unique=True, db_index=True)
    name = models.CharField(max_length=255, db_index=True)
    handle = models.SlugField(max_length=255, unique=True)

    def __str__(self) -> str:  # pragma: no cover
        return self.name


class AttributeValue(models.Model):
    """An allowed value for an `Attribute`, e.g. Color -> 'Red'."""

    shopify_gid = models.CharField(max_length=128, unique=True, db_index=True)
    attribute = models.ForeignKey(Attribute, related_name="values", on_delete=models.CASCADE)
    name = models.CharField(max_length=255, db_index=True)
    handle = models.SlugField(max_length=255, unique=True)

    class Meta:
        unique_together = ("attribute", "name")

    def __str__(self) -> str:  # pragma: no cover
        return f"{self.attribute.name}: {self.name}"


class CategoryAttribute(models.Model):
    """Which attributes are applicable to which category (Shopify's own mapping)."""

    category = models.ForeignKey(Category, related_name="category_attributes", on_delete=models.CASCADE)
    attribute = models.ForeignKey(Attribute, related_name="category_attributes", on_delete=models.CASCADE)
    is_required = models.BooleanField(default=False)

    class Meta:
        unique_together = ("category", "attribute")


# --------------------------------------------------------------------------
# Product catalogue (the customer's data)
# --------------------------------------------------------------------------

class UploadBatch(models.Model):
    """One CSV/XLSX upload. Parent of `BatchJob` (the Celery-side processing run)."""

    file_name = models.CharField(max_length=512)
    uploaded_by = models.ForeignKey(
        settings.AUTH_USER_MODEL, null=True, blank=True, on_delete=models.SET_NULL,
    )
    uploaded_at = models.DateTimeField(auto_now_add=True)
    row_count = models.PositiveIntegerField(default=0)

    def __str__(self) -> str:  # pragma: no cover
        return f"{self.file_name} ({self.row_count} rows)"


class Product(models.Model):
    """A single catalogue row, deliberately schema-loose: most fields are optional
    because real-world feeds are missing data constantly (requirement #5/#6)."""

    upload_batch = models.ForeignKey(UploadBatch, related_name="products", on_delete=models.CASCADE)

    # A caller-provided natural key (SKU / Product Number) lets re-uploads and
    # retries be idempotent: `Product.objects.update_or_create(sku=..., defaults=...)`.
    sku = models.CharField(max_length=128, db_index=True)

    title = models.CharField(max_length=512, blank=True, default="")
    description = models.TextField(blank=True, default="")
    bullets = models.TextField(blank=True, default="")
    product_type = models.CharField(max_length=255, blank=True, default="")
    sub_type = models.CharField(max_length=255, blank=True, default="")
    brand = models.CharField(max_length=255, blank=True, default="")
    materials = models.CharField(max_length=512, blank=True, default="")
    color = models.CharField(max_length=255, blank=True, default="")

    raw_attributes = models.JSONField(
        default=dict, blank=True,
        help_text="Anything else from the source row we didn't map to a named field "
                   "(dimensions, weight, country of origin, ...) kept for later attribute mining.",
    )

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        indexes = [models.Index(fields=["upload_batch", "sku"])]
        constraints = [
            models.UniqueConstraint(fields=["upload_batch", "sku"], name="uniq_product_per_batch"),
        ]

    def __str__(self) -> str:  # pragma: no cover
        return self.title or self.sku

    @property
    def has_text_content(self) -> bool:
        return bool(self.title or self.description or self.bullets)


class ProductImage(models.Model):
    """One image URL for a product. Fetch/validation state is tracked per-image
    so a single broken URL never blocks the others or the product's text-only fallback."""

    class FetchStatus(models.TextChoices):
        PENDING = "PENDING", "Pending"
        OK = "OK", "Fetched"
        UNREACHABLE = "UNREACHABLE", "Unreachable / 4xx / 5xx"
        INVALID = "INVALID", "Not a decodable image"
        SKIPPED = "SKIPPED", "Skipped (over per-product image cap)"

    product = models.ForeignKey(Product, related_name="images", on_delete=models.CASCADE)
    url = models.URLField(max_length=1024)
    position = models.PositiveSmallIntegerField(default=0)
    fetch_status = models.CharField(max_length=16, choices=FetchStatus.choices, default=FetchStatus.PENDING)
    fetch_error = models.CharField(max_length=512, blank=True, default="")
    embedding_computed = models.BooleanField(default=False)

    class Meta:
        ordering = ["position"]


# --------------------------------------------------------------------------
# Classification results
# --------------------------------------------------------------------------

class ClassificationResult(models.Model):
    """The current, "live" classification for a product. One row per product."""

    class Status(models.TextChoices):
        PENDING = "PENDING", "Not yet processed"
        CLASSIFIED = "CLASSIFIED", "Classified (high confidence)"
        NEEDS_REVIEW = "NEEDS_REVIEW", "Needs manual review (low confidence)"
        APPROVED = "APPROVED", "Manually approved"
        REJECTED = "REJECTED", "Manually rejected / reclassified"
        FAILED = "FAILED", "Classification failed after retries"

    product = models.OneToOneField(Product, related_name="classification", on_delete=models.CASCADE)

    category = models.ForeignKey(
        Category, null=True, blank=True, related_name="+", on_delete=models.SET_NULL,
    )
    confidence = models.FloatField(
        default=0.0, help_text="Normalized 0-100 confidence score for `category`.",
    )
    status = models.CharField(max_length=16, choices=Status.choices, default=Status.PENDING, db_index=True)

    text_score = models.FloatField(null=True, blank=True, help_text="Raw text-similarity component.")
    image_score = models.FloatField(null=True, blank=True, help_text="Raw image-similarity component, if used.")
    used_image = models.BooleanField(default=False)

    reviewed_by = models.ForeignKey(
        settings.AUTH_USER_MODEL, null=True, blank=True, on_delete=models.SET_NULL, related_name="+",
    )
    reviewed_at = models.DateTimeField(null=True, blank=True)
    review_notes = models.TextField(blank=True, default="")

    classifier_version = models.CharField(
        max_length=64, default="unset",
        help_text="Model/algorithm version tag, so results can be audited or bulk-reclassified "
                   "when the classifier changes.",
    )
    error_message = models.TextField(blank=True, default="")
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        indexes = [models.Index(fields=["status", "confidence"])]

    def mark_reviewed(self, *, user, approve: bool, notes: str = "") -> None:
        self.status = self.Status.APPROVED if approve else self.Status.REJECTED
        self.reviewed_by = user
        self.reviewed_at = timezone.now()
        self.review_notes = notes
        self.save(update_fields=["status", "reviewed_by", "reviewed_at", "review_notes", "updated_at"])


class ClassificationAlternative(models.Model):
    """Runner-up category suggestions, ranked, for low-confidence / ambiguous products."""

    result = models.ForeignKey(ClassificationResult, related_name="alternatives", on_delete=models.CASCADE)
    category = models.ForeignKey(Category, on_delete=models.CASCADE, related_name="+")
    confidence = models.FloatField()
    rank = models.PositiveSmallIntegerField()

    class Meta:
        ordering = ["rank"]
        unique_together = ("result", "rank")


class ClassificationAttributeValue(models.Model):
    """A single detected attribute -> value pair for the accepted category."""

    result = models.ForeignKey(ClassificationResult, related_name="attribute_values", on_delete=models.CASCADE)
    attribute = models.ForeignKey(Attribute, on_delete=models.CASCADE, related_name="+")
    value = models.ForeignKey(AttributeValue, null=True, blank=True, on_delete=models.SET_NULL, related_name="+")
    free_text_value = models.CharField(
        max_length=255, blank=True, default="",
        help_text="Used when the detected value doesn't map cleanly to a taxonomy AttributeValue.",
    )
    confidence = models.FloatField(default=0.0)
    source = models.CharField(
        max_length=16,
        choices=[("TEXT", "Text"), ("IMAGE", "Image"), ("MANUAL", "Manual")],
        default="TEXT",
    )

    class Meta:
        unique_together = ("result", "attribute")


# --------------------------------------------------------------------------
# Batch / checkpoint tracking for the Celery pipeline
# --------------------------------------------------------------------------

class BatchJob(models.Model):
    """One background processing run over an `UploadBatch` (or a slice of it).
    Enables idempotent resume: re-running `process_batch(batch_job_id)` after a
    crash simply continues from whichever `BatchItem`s are not yet DONE."""

    class Status(models.TextChoices):
        QUEUED = "QUEUED", "Queued"
        RUNNING = "RUNNING", "Running"
        PAUSED = "PAUSED", "Paused"
        COMPLETED = "COMPLETED", "Completed"
        FAILED = "FAILED", "Failed"

    upload_batch = models.ForeignKey(UploadBatch, related_name="jobs", on_delete=models.CASCADE)
    status = models.CharField(max_length=16, choices=Status.choices, default=Status.QUEUED)
    classifier_version = models.CharField(max_length=64)
    total_items = models.PositiveIntegerField(default=0)
    processed_items = models.PositiveIntegerField(default=0)
    failed_items = models.PositiveIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    @property
    def progress_pct(self) -> float:
        return round(100 * self.processed_items / self.total_items, 2) if self.total_items else 0.0


class BatchItem(models.Model):
    """Per-product checkpoint row for a `BatchJob`. Created for every product
    *before* any Celery task fires, so resume logic only has to query this table."""

    class Status(models.TextChoices):
        PENDING = "PENDING", "Pending"
        PROCESSING = "PROCESSING", "Processing"
        DONE = "DONE", "Done"
        FAILED = "FAILED", "Failed (exhausted retries)"

    batch_job = models.ForeignKey(BatchJob, related_name="items", on_delete=models.CASCADE)
    product = models.ForeignKey(Product, related_name="batch_items", on_delete=models.CASCADE)
    status = models.CharField(max_length=16, choices=Status.choices, default=Status.PENDING, db_index=True)
    attempts = models.PositiveSmallIntegerField(default=0)
    last_error = models.TextField(blank=True, default="")
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        indexes = [models.Index(fields=["batch_job", "status"])]
        unique_together = ("batch_job", "product")
