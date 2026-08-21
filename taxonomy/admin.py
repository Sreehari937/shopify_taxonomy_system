from django.contrib import admin
from django.db.models import QuerySet
from django.http import HttpRequest
from django.utils.html import format_html

from .models import (
    BatchItem,
    BatchJob,
    Category,
    ClassificationAlternative,
    ClassificationAttributeValue,
    ClassificationResult,
    Product,
    UploadBatch,
)


@admin.register(Category)
class CategoryAdmin(admin.ModelAdmin):
    list_display = ("full_name", "level", "vertical", "is_leaf")
    search_fields = ("name", "full_name")
    list_filter = ("vertical", "level", "is_leaf")


@admin.register(Product)
class ProductAdmin(admin.ModelAdmin):
    list_display = ("sku", "title", "brand", "upload_batch", "classification_status_badge")
    search_fields = ("sku", "title", "brand")
    list_select_related = ("classification",)

    @admin.display(description="Status")
    def classification_status_badge(self, obj: Product) -> str:
        result = getattr(obj, "classification", None)
        if result is None:
            return "-"
        return _status_badge(result.status)


class ClassificationAlternativeInline(admin.TabularInline):
    """Shows the ranked runner-up categories directly on the review screen,
    so a reviewer picking a correction isn't starting from a blank 14,606-
    category search -- exactly the point of storing alternatives at all."""
    model = ClassificationAlternative
    extra = 0
    fields = ("rank", "category", "confidence")
    readonly_fields = ("rank", "category", "confidence")
    can_delete = False
    ordering = ("rank",)

    def has_add_permission(self, request: HttpRequest, obj=None) -> bool:
        return False


class ClassificationAttributeValueInline(admin.TabularInline):
    model = ClassificationAttributeValue
    extra = 0
    fields = ("attribute", "value", "free_text_value", "confidence", "source")
    readonly_fields = ("attribute", "value", "free_text_value", "confidence", "source")
    can_delete = False

    def has_add_permission(self, request: HttpRequest, obj=None) -> bool:
        return False


def _status_badge(status: str) -> str:
    colors = {
        "CLASSIFIED": "#2e7d32",
        "NEEDS_REVIEW": "#e65100",
        "APPROVED": "#1565c0",
        "REJECTED": "#c62828",
        "FAILED": "#6a1b9a",
        "PENDING": "#757575",
    }
    color = colors.get(status, "#757575")
    return format_html(
        '<span style="background:{}; color:white; padding:2px 8px; '
        'border-radius:10px; font-size:11px; font-weight:600;">{}</span>',
        color, status,
    )


@admin.register(ClassificationResult)
class ClassificationResultAdmin(admin.ModelAdmin):
    """The actual review/approve interface (requirement #12). Default sort
    is confidence ascending so the items most likely to need a human are
    the first thing a reviewer sees -- not an arbitrary DB order."""

    list_display = ("product_title", "category", "confidence", "status_badge", "used_image", "updated_at")
    list_filter = ("status", "used_image", "classifier_version")
    search_fields = ("product__sku", "product__title", "category__full_name")
    autocomplete_fields = ("category",)  # avoids a 14,606-row <select> -- uses CategoryAdmin's search_fields
    readonly_fields = (
        "product", "text_score", "image_score", "classifier_version",
        "error_message", "updated_at", "reviewed_by", "reviewed_at",
    )
    ordering = ("confidence",)
    inlines = [ClassificationAlternativeInline, ClassificationAttributeValueInline]
    actions = ["approve_selected", "reject_selected"]
    list_select_related = ("product", "category")

    fieldsets = (
        ("Product", {"fields": ("product",)}),
        ("Classification", {"fields": ("category", "confidence", "status", "used_image")}),
        ("Scoring detail", {"fields": ("text_score", "image_score", "classifier_version"), "classes": ("collapse",)}),
        ("Review", {"fields": ("review_notes", "reviewed_by", "reviewed_at")}),
        ("Errors", {"fields": ("error_message",), "classes": ("collapse",)}),
    )

    @admin.display(description="Product")
    def product_title(self, obj: ClassificationResult) -> str:
        return obj.product.title or obj.product.sku

    @admin.display(description="Status")
    def status_badge(self, obj: ClassificationResult) -> str:
        return _status_badge(obj.status)

    @admin.action(description="Approve selected classifications")
    def approve_selected(self, request: HttpRequest, queryset: QuerySet) -> None:
        count = 0
        for result in queryset:
            result.mark_reviewed(user=request.user, approve=True)
            count += 1
        self.message_user(request, f"Approved {count} classification(s).")

    @admin.action(description="Reject selected classifications")
    def reject_selected(self, request: HttpRequest, queryset: QuerySet) -> None:
        count = 0
        for result in queryset:
            result.mark_reviewed(user=request.user, approve=False)
            count += 1
        self.message_user(request, f"Rejected {count} classification(s) -- re-assign a category on each to correct it.")

    def get_queryset(self, request: HttpRequest) -> QuerySet:
        # Default landing view highlights the actual work queue: NEEDS_REVIEW
        # items, lowest confidence first. Use the "status" filter in the
        # sidebar to see everything else.
        qs = super().get_queryset(request)
        return qs


@admin.register(UploadBatch)
class UploadBatchAdmin(admin.ModelAdmin):
    list_display = ("file_name", "uploaded_at", "row_count")


@admin.register(BatchJob)
class BatchJobAdmin(admin.ModelAdmin):
    list_display = ("id", "upload_batch", "status", "processed_items", "total_items", "failed_items", "progress_display")

    @admin.display(description="Progress")
    def progress_display(self, obj: BatchJob) -> str:
        return f"{obj.progress_pct}%"


admin.site.register(BatchItem)
