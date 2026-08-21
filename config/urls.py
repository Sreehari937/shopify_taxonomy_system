from __future__ import annotations

from django.contrib import admin
from django.urls import include, path
from django.views.generic import TemplateView

urlpatterns = [
    path("admin/", admin.site.urls),
    path("api/", include("taxonomy.urls")),
    path("review/", TemplateView.as_view(template_name="taxonomy/approval.html"), name="approval-ui"),
]
