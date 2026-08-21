from __future__ import annotations

from rest_framework import serializers

from .models import (
    BatchJob,
    Category,
    ClassificationAlternative,
    ClassificationAttributeValue,
    ClassificationResult,
    Product,
    ProductImage,
    UploadBatch,
)


class CategorySlimSerializer(serializers.ModelSerializer):
    class Meta:
        model = Category
        fields = ["id", "name", "full_name", "level"]


class ClassificationAlternativeSerializer(serializers.ModelSerializer):
    category = CategorySlimSerializer(read_only=True)

    class Meta:
        model = ClassificationAlternative
        fields = ["category", "confidence", "rank"]


class ClassificationAttributeValueSerializer(serializers.ModelSerializer):
    attribute_name = serializers.CharField(source="attribute.name", read_only=True)
    value_name = serializers.SerializerMethodField()

    class Meta:
        model = ClassificationAttributeValue
        fields = ["attribute_name", "value_name", "free_text_value", "confidence", "source"]

    def get_value_name(self, obj: ClassificationAttributeValue) -> str | None:
        return obj.value.name if obj.value else None


class ProductImageSerializer(serializers.ModelSerializer):
    class Meta:
        model = ProductImage
        fields = ["url", "position", "fetch_status", "fetch_error"]


class ClassificationResultSerializer(serializers.ModelSerializer):
    category = CategorySlimSerializer(read_only=True)
    alternatives = ClassificationAlternativeSerializer(many=True, read_only=True)
    attribute_values = ClassificationAttributeValueSerializer(many=True, read_only=True)

    class Meta:
        model = ClassificationResult
        fields = [
            "id", "category", "confidence", "status", "text_score", "image_score",
            "used_image", "classifier_version", "error_message", "alternatives",
            "attribute_values", "reviewed_by", "reviewed_at", "review_notes", "updated_at",
        ]
        read_only_fields = fields


class ProductListSerializer(serializers.ModelSerializer):
    """Lightweight serializer for the paginated results list."""
    classification_status = serializers.CharField(source="classification.status", default=None, read_only=True)
    classification_confidence = serializers.FloatField(source="classification.confidence", default=None, read_only=True)
    category_name = serializers.CharField(source="classification.category.full_name", default=None, read_only=True)

    class Meta:
        model = Product
        fields = [
            "id", "sku", "title", "brand", "product_type",
            "classification_status", "classification_confidence", "category_name",
        ]


class ProductDetailSerializer(serializers.ModelSerializer):
    images = ProductImageSerializer(many=True, read_only=True)
    classification = ClassificationResultSerializer(read_only=True)

    class Meta:
        model = Product
        fields = [
            "id", "sku", "title", "description", "bullets", "product_type", "sub_type",
            "brand", "materials", "color", "raw_attributes", "images", "classification",
        ]


class ReviewActionSerializer(serializers.Serializer):
    """Body for POST /products/{id}/review/"""
    approve = serializers.BooleanField()
    category_id = serializers.IntegerField(
        required=False, help_text="Override category id; used when rejecting the suggestion in favor of another.",
    )
    notes = serializers.CharField(required=False, allow_blank=True, default="")


class UploadBatchSerializer(serializers.ModelSerializer):
    class Meta:
        model = UploadBatch
        fields = ["id", "file_name", "uploaded_at", "row_count"]
        read_only_fields = fields


class BatchJobSerializer(serializers.ModelSerializer):
    progress_pct = serializers.FloatField(read_only=True)

    class Meta:
        model = BatchJob
        fields = [
            "id", "upload_batch", "status", "classifier_version", "total_items",
            "processed_items", "failed_items", "progress_pct", "created_at",
            "started_at", "finished_at",
        ]
        read_only_fields = fields


class CatalogueUploadSerializer(serializers.Serializer):
    """Body for POST /uploads/ (multipart file upload)."""
    file = serializers.FileField()
