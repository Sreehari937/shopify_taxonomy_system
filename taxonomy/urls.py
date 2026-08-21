from __future__ import annotations

from django.urls import path

from . import views

urlpatterns = [
    path("uploads/", views.CatalogueUploadView.as_view(), name="catalogue-upload"),
    path("uploads/<int:upload_id>/job/", views.UploadJobStatusView.as_view(), name="upload-job-status"),
    path("uploads/<int:upload_id>/resume/", views.UploadResumeView.as_view(), name="upload-resume"),

    path("products/", views.ProductListView.as_view(), name="product-list"),
    path("products/<int:pk>/", views.ProductDetailView.as_view(), name="product-detail"),
    path("products/<int:product_id>/review/", views.ProductReviewView.as_view(), name="product-review"),
    path("products/<int:product_id>/reclassify/", views.ProductReclassifyView.as_view(), name="product-reclassify"),
]
