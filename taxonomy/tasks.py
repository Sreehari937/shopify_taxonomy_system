"""
Celery task graph for the classification pipeline.

    dispatch_batch(upload_batch_id)          <- entry point, called from the upload API view
        creates a BatchJob + one BatchItem per Product (status=PENDING)
        chunks PENDING items and fans out classify_chunk.delay(...) per chunk

    classify_chunk(batch_job_id, product_ids)  <- runs in a worker
        loops products one at a time; a single product's exception is caught
        and recorded on its BatchItem/ClassificationResult, never re-raised,
        so one bad row cannot kill the chunk or the batch (requirement #11)

    classify_one_product(product_id)          <- also independently callable
        (e.g. from the "reclassify" API action on a single product)

Resilience / idempotency (requirement #2, #11; candidate Q11):
    * BatchItem rows are the source of truth for "what's left to do". If the
      process crashes mid-batch, `resume_batch(batch_job_id)` re-queries for
      items still in PENDING/PROCESSING and re-dispatches only those --
      it never re-processes DONE items and never restarts from zero.
    * classify_one_product uses `update_or_create` on ClassificationResult,
      so re-running it for the same product is a no-op / overwrite, not a
      duplicate insert -- safe to retry or re-run manually.
    * Chunking (default 25 products/task) bounds the blast radius of a
      worker crash to one chunk, and lets Celery's `acks_late` + broker
      redelivery re-run just that chunk rather than the whole batch.
"""
from __future__ import annotations

import logging
from typing import Iterable

import numpy as np
from celery import shared_task
from django.db import transaction
from django.db.models import F
from django.utils import timezone

from taxonomy.classification.classifier import (
    CategoryIndex,
    CategoryMatch,
    CategoryRecord,
    build_product_text,
    combine_text_and_image,
    decide_status,
    extract_attributes,
    has_usable_text,
)
from taxonomy.classification.embedder import get_hybrid_embedder
from taxonomy.classification.image_handler import embed_image, fetch_image
from taxonomy.classification.image_index import ImageCategoryIndex, ImageCategoryMatch
from taxonomy.models import (
    Attribute,
    AttributeValue,
    BatchItem,
    BatchJob,
    Category,
    CategoryAttribute,
    ClassificationAlternative,
    ClassificationAttributeValue,
    ClassificationResult,
    Product,
    ProductImage,
    UploadBatch,
)

logger = logging.getLogger(__name__)

CLASSIFIER_VERSION = "hybrid-v2"
CHUNK_SIZE = 25
MAX_RETRIES_PER_ITEM = 3

# Process-local cache: rebuilt at most once per worker process (~14k
# categories embeds in a couple of seconds with TF-IDF), not once per task.
_category_index: CategoryIndex | None = None
_image_category_index: ImageCategoryIndex | None = None


def get_category_index() -> CategoryIndex:
    global _category_index
    if _category_index is None:
        # Every category (leaf or not) is a matchable target -- see the note
        # in prototype/run_prototype.py::_load_taxonomy for why non-leaf nodes
        # must stay eligible (a product that doesn't fit any specific child
        # should land on the parent, not be forced into the wrong child).
        records = [
            CategoryRecord(
                id=c.id, name=c.name, full_name=c.full_name, search_text=c.search_text,
                is_leaf=c.is_leaf, vertical=c.vertical,
            )
            for c in Category.objects.only("id", "name", "full_name", "search_text", "is_leaf", "vertical")
        ]
        # HybridEmbedder degrades to pure TF-IDF automatically if the semantic
        # backend's model weights can't be downloaded, so it's always safe
        # to use as the default -- see embedder.HybridEmbedder docstring.
        _category_index = CategoryIndex(embedder=get_hybrid_embedder(), records=records).build()
        logger.info("Category index built with %d categories.", len(records))
    return _category_index


def get_image_category_index() -> ImageCategoryIndex:
    """Analogous to `get_category_index()`, for the CLIP-based image path
    (see image_index.py). Built lazily and cached per worker process --
    building it eagerly at import time would slow down every worker
    startup even for batches with no images, and would force a
    huggingface.co round-trip before the worker can process any task."""
    global _image_category_index
    if _image_category_index is None:
        records = [
            CategoryRecord(
                id=c.id, name=c.name, full_name=c.full_name, search_text=c.search_text,
                is_leaf=c.is_leaf, vertical=c.vertical,
            )
            for c in Category.objects.only("id", "name", "full_name", "search_text", "is_leaf", "vertical")
        ]
        _image_category_index = ImageCategoryIndex(records=records).build()
    return _image_category_index


# --------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------

@shared_task(name="taxonomy.dispatch_batch")
def dispatch_batch(upload_batch_id: int) -> int:
    """Create a BatchJob + checkpoint rows for every product in the upload,
    then fan out chunked classification tasks. Returns the new BatchJob id."""
    upload_batch = UploadBatch.objects.get(id=upload_batch_id)
    product_ids = list(upload_batch.products.values_list("id", flat=True))

    with transaction.atomic():
        job = BatchJob.objects.create(
            upload_batch=upload_batch,
            status=BatchJob.Status.RUNNING,
            classifier_version=CLASSIFIER_VERSION,
            total_items=len(product_ids),
            started_at=timezone.now(),
        )
        BatchItem.objects.bulk_create(
            [BatchItem(batch_job=job, product_id=pid) for pid in product_ids],
            batch_size=1000,
        )

    _dispatch_pending_chunks(job.id, product_ids)
    return job.id


@shared_task(name="taxonomy.resume_batch")
def resume_batch(batch_job_id: int) -> None:
    """Idempotent resume: re-dispatch only items that are not yet DONE.
    Safe to call repeatedly (e.g. from a periodic health-check task) --
    fully-completed batches are a no-op."""
    job = BatchJob.objects.get(id=batch_job_id)
    remaining_ids = list(
        BatchItem.objects.filter(
            batch_job=job, status__in=[BatchItem.Status.PENDING, BatchItem.Status.PROCESSING],
        ).values_list("product_id", flat=True)
    )
    if not remaining_ids:
        job.status = BatchJob.Status.COMPLETED
        job.finished_at = timezone.now()
        job.save(update_fields=["status", "finished_at"])
        return

    job.status = BatchJob.Status.RUNNING
    job.save(update_fields=["status"])
    logger.info("Resuming batch %s: %d items remaining.", batch_job_id, len(remaining_ids))
    _dispatch_pending_chunks(batch_job_id, remaining_ids)


def _dispatch_pending_chunks(batch_job_id: int, product_ids: list[int]) -> None:
    for chunk in _chunked(product_ids, CHUNK_SIZE):
        classify_chunk.delay(batch_job_id, chunk)


def _chunked(seq: list[int], size: int) -> Iterable[list[int]]:
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


# --------------------------------------------------------------------------
# Chunk / single-product processing
# --------------------------------------------------------------------------

@shared_task(
    name="taxonomy.classify_chunk",
    bind=True,
    acks_late=True,          # redeliver the chunk if the worker dies mid-task
    max_retries=MAX_RETRIES_PER_ITEM,
    default_retry_delay=10,
)
def classify_chunk(self, batch_job_id: int, product_ids: list[int]) -> None:
    """Process a chunk of products. Each product is fully isolated: an
    exception in one is caught, logged, and recorded -- it never stops the
    loop or propagates out of the task (requirement #2 / #11)."""
    for product_id in product_ids:
        try:
            _classify_and_checkpoint(batch_job_id, product_id)
        except Exception:  # noqa: BLE001 - intentionally broad, see module docstring
            logger.exception("Unhandled error classifying product %s", product_id)
            _mark_item_failed(batch_job_id, product_id, "Unhandled exception; see server logs.")

    _maybe_complete_batch(batch_job_id)


@shared_task(name="taxonomy.classify_one_product")
def classify_one_product(product_id: int) -> None:
    """Standalone entry point for reclassifying a single product on demand
    (e.g. after a manual edit), outside of any batch."""
    _classify_and_checkpoint(batch_job_id=None, product_id=product_id)


def _classify_and_checkpoint(batch_job_id: int | None, product_id: int) -> None:
    """
    NOTE on the `transaction.atomic()` here (bug found + fixed when switching
    from SQLite to MariaDB): `select_for_update()` requires an active
    transaction. SQLite's backend doesn't enforce real row-level locking, so
    it silently let this call through with no wrapping transaction -- this
    bug existed the whole time but was invisible on SQLite. MySQL/MariaDB
    enforce it correctly and raised `TransactionManagementError` on every
    single item the first time this ran against a real MySQL-family backend.
    The atomic block is scoped tightly around just the locked
    check-and-flip-to-PROCESSING step (not the whole classify+persist flow),
    so a slow classification call never holds the row lock longer than
    necessary -- important once more than one worker process is involved.
    """
    item = None
    if batch_job_id is not None:
        with transaction.atomic():
            item = BatchItem.objects.select_for_update().get(batch_job_id=batch_job_id, product_id=product_id)
            if item.status == BatchItem.Status.DONE:
                return  # already processed -- resume-safe no-op
            item.status = BatchItem.Status.PROCESSING
            item.attempts += 1
            item.save(update_fields=["status", "attempts", "updated_at"])

    try:
        outcome = _run_classification(product_id)
        _persist_outcome(product_id, outcome)
        if item:
            item.status = BatchItem.Status.DONE
            item.save(update_fields=["status", "updated_at"])
    except Exception as exc:  # noqa: BLE001
        if item:
            if item.attempts >= MAX_RETRIES_PER_ITEM:
                _mark_item_failed(batch_job_id, product_id, str(exc)[:1000])
            else:
                item.status = BatchItem.Status.PENDING  # eligible for the next resume_batch pass
                item.save(update_fields=["status", "updated_at"])
        raise


def _mark_item_failed(batch_job_id: int | None, product_id: int, message: str) -> None:
    if batch_job_id is not None:
        BatchItem.objects.filter(batch_job_id=batch_job_id, product_id=product_id).update(
            status=BatchItem.Status.FAILED, last_error=message,
        )
        BatchJob.objects.filter(id=batch_job_id).update(failed_items=F("failed_items") + 1)
    ClassificationResult.objects.update_or_create(
        product_id=product_id,
        defaults={"status": ClassificationResult.Status.FAILED, "error_message": message,
                  "classifier_version": CLASSIFIER_VERSION},
    )


def _maybe_complete_batch(batch_job_id: int) -> None:
    job = BatchJob.objects.get(id=batch_job_id)
    done_count = BatchItem.objects.filter(
        batch_job=job, status__in=[BatchItem.Status.DONE, BatchItem.Status.FAILED],
    ).count()
    job.processed_items = done_count
    if done_count >= job.total_items:
        job.status = BatchJob.Status.COMPLETED
        job.finished_at = timezone.now()
        job.save(update_fields=["processed_items", "status", "finished_at"])
    else:
        job.save(update_fields=["processed_items"])


# --------------------------------------------------------------------------
# The actual classification logic for one product
# --------------------------------------------------------------------------

def _run_classification(product_id: int):
    from taxonomy.classification.classifier import ClassificationOutcome

    product = Product.objects.get(id=product_id)
    index = get_category_index()

    text = build_product_text(
        title=product.title, description=product.description, bullets=product.bullets,
        product_type=product.product_type, brand=product.brand,
        materials=product.materials, color=product.color,
    )

    image_matches: list[ImageCategoryMatch] = []
    if not has_usable_text(product.title, product.description, product.product_type):
        # Requirement: title-but-nothing-else, or fully empty text. Try images
        # before giving up (see written answer to Q2/Q3).
        image_matches = _try_image_signal(product)
        if not image_matches and not text.strip():
            return ClassificationOutcome(
                best=None, alternatives=[], status="NEEDS_REVIEW",
                text_score=None, reason="No usable title, description, or image.",
            )
    else:
        image_matches = _try_image_signal(product)

    matches = index.query(text, source_category=product.product_type) if text.strip() else []
    used_image = bool(image_matches)

    if used_image:
        matches = _fuse_text_and_image_matches(matches, image_matches)

    status, reason = decide_status(matches)
    best = matches[0] if matches else None

    attributes = []
    if best is not None:
        category = Category.objects.get(id=best.category_id)
        category_attrs = {
            ca.attribute.name: list(ca.attribute.values.values_list("name", flat=True))
            for ca in CategoryAttribute.objects.filter(category=category).select_related("attribute")
        }
        attributes = extract_attributes(text, product.color, product.materials, category_attrs)

    return ClassificationOutcome(
        best=best,
        alternatives=matches[1:],
        status=status,
        text_score=best.raw_score if best else None,
        image_score=image_matches[0].confidence if image_matches else None,
        used_image=used_image,
        attributes=attributes,
        reason=reason,
    )


def _fuse_text_and_image_matches(text_matches: list, image_matches: list[ImageCategoryMatch]) -> list:
    """Real per-category fusion (replaces the old bug where a single flat
    image confidence was applied uniformly to every text match, regardless
    of which category the image actually supported).

    For a category present in both lists, blend the two confidences via
    `combine_text_and_image` -- the image genuinely corroborates or
    disputes that specific text match. For a category only the image
    suggests (not in the text candidate list at all), add it as a
    text-free candidate at its own image confidence, since an image can
    surface a real answer text missed entirely (e.g. a product whose title
    is generic but whose photo is unambiguous) -- capped to a handful so a
    noisy image can't flood the alternatives list.
    """
    image_by_id = {m.category_id: m for m in image_matches}
    fused = []
    seen_ids = set()

    for m in text_matches:
        img = image_by_id.get(m.category_id)
        if img is not None:
            m.confidence = combine_text_and_image(m.confidence, img.confidence)
        fused.append(m)
        seen_ids.add(m.category_id)

    for img in image_matches:
        if img.category_id in seen_ids:
            continue
        fused.append(CategoryMatch(
            category_id=img.category_id, full_name=img.full_name,
            raw_score=img.raw_score, confidence=img.confidence,
        ))
        seen_ids.add(img.category_id)
        if len(fused) - len(text_matches) >= 3:  # cap image-only additions
            break

    fused.sort(key=lambda m: m.confidence, reverse=True)
    return fused


def _try_image_signal(product: Product) -> list[ImageCategoryMatch]:
    """Attempt to derive real, per-category image-based matches, tolerating
    every failure mode per requirement #11. Only the first
    `MAX_IMAGES_PER_PRODUCT` images are attempted; the rest are marked
    SKIPPED for cost control. Returns [] (not None) when no signal is
    available, so callers can treat "no images" and "empty match list"
    identically without a None check."""
    from taxonomy.classification.image_handler import MAX_IMAGES_PER_PRODUCT

    images = list(product.images.order_by("position")[: MAX_IMAGES_PER_PRODUCT * 3])
    for idx, image in enumerate(images):
        if idx >= MAX_IMAGES_PER_PRODUCT:
            ProductImage.objects.filter(id=image.id).update(fetch_status=ProductImage.FetchStatus.SKIPPED)
            continue

        result = fetch_image(image.url)
        ProductImage.objects.filter(id=image.id).update(
            fetch_status=result.status, fetch_error=result.error,
        )
        if not result.ok:
            continue  # try the next image; a broken one never aborts the product

        vector = embed_image(result.image_bytes)
        if vector is None:
            continue  # CLIP unavailable or this specific image failed to embed -- try the next image

        image_index = get_image_category_index()
        if not image_index.available:
            return []  # CLIP itself is down for this process -- no point trying further images
        matches = image_index.query(np.array(vector), top_k=5)
        if matches:
            ProductImage.objects.filter(id=image.id).update(embedding_computed=True)
            return matches
    return []


# --------------------------------------------------------------------------
# Persist results
# --------------------------------------------------------------------------

@transaction.atomic
def _persist_outcome(product_id: int, outcome) -> None:
    result, _ = ClassificationResult.objects.update_or_create(
        product_id=product_id,
        defaults={
            "category_id": outcome.best.category_id if outcome.best else None,
            "confidence": outcome.best.confidence if outcome.best else 0.0,
            "status": outcome.status,
            "text_score": outcome.text_score,
            "image_score": outcome.image_score,
            "used_image": outcome.used_image,
            "classifier_version": CLASSIFIER_VERSION,
            "error_message": "" if outcome.best or outcome.status == "NEEDS_REVIEW" else outcome.reason,
        },
    )

    result.alternatives.all().delete()
    ClassificationAlternative.objects.bulk_create([
        ClassificationAlternative(
            result=result, category_id=alt.category_id, confidence=alt.confidence, rank=rank,
        )
        for rank, alt in enumerate(outcome.alternatives[:5], start=1)
    ])

    result.attribute_values.all().delete()
    attribute_objs = []
    for attr_match in outcome.attributes:
        attribute = Attribute.objects.filter(name=attr_match.attribute_name).first()
        if attribute is None:
            continue
        value = AttributeValue.objects.filter(attribute=attribute, name=attr_match.value_name).first()
        attribute_objs.append(ClassificationAttributeValue(
            result=result, attribute=attribute, value=value,
            free_text_value=attr_match.free_text_value,
            confidence=attr_match.confidence, source=attr_match.source,
        ))
    ClassificationAttributeValue.objects.bulk_create(attribute_objs)
