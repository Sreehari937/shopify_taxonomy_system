"""
API surface (requirement #12 / candidate Q9):

    POST   /api/uploads/                    upload a CSV/XLSX catalogue -> creates UploadBatch,
                                             parses rows into Product, kicks off dispatch_batch
    GET    /api/uploads/{id}/job/           latest BatchJob progress for an upload
    POST   /api/uploads/{id}/resume/        re-dispatch any unfinished items (crash recovery)

    GET    /api/products/                   paginated list, filterable by ?status=NEEDS_REVIEW,
                                             ?min_confidence=, ?category=, ?q= (search)
    GET    /api/products/{id}/              full detail incl. images + classification + alternatives
    POST   /api/products/{id}/review/       approve / reject / override a classification
    POST   /api/products/{id}/reclassify/   re-run classification for one product on demand
"""
from __future__ import annotations

import csv
import io

from django.db import transaction
from django.utils import timezone
from django_filters.rest_framework import DjangoFilterBackend
from rest_framework import filters, generics, status
from rest_framework.response import Response
from rest_framework.views import APIView

from . import tasks
from .models import (
    BatchJob,
    ClassificationResult,
    Product,
    ProductImage,
    UploadBatch,
)
from .serializers import (
    BatchJobSerializer,
    CatalogueUploadSerializer,
    ProductDetailSerializer,
    ProductListSerializer,
    ReviewActionSerializer,
    UploadBatchSerializer,
)

# Columns we know how to map from a typical catalogue export. Anything else
# in the source row is preserved verbatim in `Product.raw_attributes` rather
# than dropped, so nothing is silently lost (requirement #5).
COLUMN_MAP = {
    "sku": ["Product Number", "SKU", "Model Number"],
    "title": ["Product Name", "Title"],
    "description": ["Product Description", "Description"],
    "bullets": ["Bullets", "Bullet Points"],
    "product_type": ["Product Category", "Product Type"],
    "sub_type": ["Product Sub Category"],
    "brand": ["Brand", "Collection Name"],
    "materials": ["Materials"],
    "color": ["Product Color", "Color"],
}
IMAGE_COLUMN_PREFIX = "Image "


class CatalogueUploadView(APIView):
    """POST a CSV file -> creates Product rows + kicks off async classification."""

    def post(self, request, *args, **kwargs) -> Response:
        serializer = CatalogueUploadSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        uploaded_file = serializer.validated_data["file"]

        text_stream = io.TextIOWrapper(uploaded_file.file, encoding="utf-8-sig")
        reader = csv.DictReader(text_stream)

        with transaction.atomic():
            upload_batch = UploadBatch.objects.create(
                file_name=uploaded_file.name,
                uploaded_by=request.user if request.user.is_authenticated else None,
            )
            row_count = self._ingest_rows(upload_batch, reader)
            upload_batch.row_count = row_count
            upload_batch.save(update_fields=["row_count"])

        job_id = tasks.dispatch_batch.delay(upload_batch.id)

        return Response(
            {
                "upload_batch": UploadBatchSerializer(upload_batch).data,
                "batch_job_task_id": str(job_id),
            },
            status=status.HTTP_201_CREATED,
        )

    @staticmethod
    def _ingest_rows(upload_batch: UploadBatch, reader: csv.DictReader) -> int:
        count = 0
        for row in reader:
            mapped = {}
            for field, candidates in COLUMN_MAP.items():
                for candidate in candidates:
                    if row.get(candidate):
                        mapped[field] = row[candidate].strip()
                        break

            if not mapped.get("sku"):
                continue  # can't dedupe/idempotently upsert a row with no natural key -> skip, don't crash

            known_columns = {c for cands in COLUMN_MAP.values() for c in cands}
            known_columns |= {k for k in row if k.startswith(IMAGE_COLUMN_PREFIX)}
            raw_extra = {k: v for k, v in row.items() if k not in known_columns and v}

            product, _ = Product.objects.update_or_create(
                upload_batch=upload_batch, sku=mapped["sku"],
                defaults={
                    "title": mapped.get("title", ""),
                    "description": mapped.get("description", ""),
                    "bullets": mapped.get("bullets", ""),
                    "product_type": mapped.get("product_type", ""),
                    "sub_type": mapped.get("sub_type", ""),
                    "brand": mapped.get("brand", ""),
                    "materials": mapped.get("materials", ""),
                    "color": mapped.get("color", ""),
                    "raw_attributes": raw_extra,
                },
            )
            count += 1

            image_urls = [
                v for k, v in sorted(row.items())
                if k.startswith(IMAGE_COLUMN_PREFIX) and v and v.strip()
            ]
            product.images.all().delete()
            ProductImage.objects.bulk_create([
                ProductImage(product=product, url=url.strip(), position=i)
                for i, url in enumerate(image_urls)
            ])
        return count


class UploadJobStatusView(APIView):
    def get(self, request, upload_id: int) -> Response:
        job = BatchJob.objects.filter(upload_batch_id=upload_id).order_by("-created_at").first()
        if job is None:
            return Response({"detail": "No processing job found for this upload."}, status=404)
        return Response(BatchJobSerializer(job).data)


class UploadResumeView(APIView):
    """Manually trigger crash-recovery resume for a stuck/failed batch (requirement #2, Q11)."""

    def post(self, request, upload_id: int) -> Response:
        job = BatchJob.objects.filter(upload_batch_id=upload_id).order_by("-created_at").first()
        if job is None:
            return Response({"detail": "No processing job found for this upload."}, status=404)
        tasks.resume_batch.delay(job.id)
        return Response({"detail": f"Resume dispatched for batch job {job.id}."})


class ProductListView(generics.ListAPIView):
    """Paginated, filterable product + classification list."""
    serializer_class = ProductListSerializer
    filter_backends = [DjangoFilterBackend, filters.SearchFilter]
    search_fields = ["title", "sku", "brand"]

    def get_queryset(self):
        qs = Product.objects.select_related("classification", "classification__category")

        upload_batch = self.request.query_params.get("upload_batch")
        if upload_batch:
            qs = qs.filter(upload_batch_id=upload_batch)

        result_status = self.request.query_params.get("status")
        if result_status:
            qs = qs.filter(classification__status=result_status)

        min_confidence = self.request.query_params.get("min_confidence")
        if min_confidence:
            qs = qs.filter(classification__confidence__gte=float(min_confidence))

        max_confidence = self.request.query_params.get("max_confidence")
        if max_confidence:
            qs = qs.filter(classification__confidence__lte=float(max_confidence))

        category_id = self.request.query_params.get("category")
        if category_id:
            qs = qs.filter(classification__category_id=category_id)

        return qs.order_by("classification__confidence", "id")


class ProductDetailView(generics.RetrieveAPIView):
    queryset = Product.objects.select_related("classification").prefetch_related(
        "images", "classification__alternatives__category", "classification__attribute_values__attribute",
    )
    serializer_class = ProductDetailSerializer


class ProductReviewView(APIView):
    """Approve, reject, or override a classification (requirement #12)."""

    def post(self, request, product_id: int) -> Response:
        serializer = ReviewActionSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data

        result = ClassificationResult.objects.filter(product_id=product_id).first()
        if result is None:
            return Response({"detail": "No classification found for this product."}, status=404)

        if "category_id" in data:
            result.category_id = data["category_id"]
            result.confidence = 100.0  # human-set -> full confidence
        result.mark_reviewed(
            user=request.user if request.user.is_authenticated else None,
            approve=data["approve"],
            notes=data.get("notes", ""),
        )
        return Response(ProductDetailSerializer(result.product).data)


class ProductReclassifyView(APIView):
    """Re-run the classifier for a single product (e.g. after editing its text)."""

    def post(self, request, product_id: int) -> Response:
        tasks.classify_one_product.delay(product_id)
        return Response({"detail": "Reclassification queued."}, status=202)
