"""Root URL configuration for the House Price Prediction Platform."""
from django.contrib import admin
from django.urls import include, path
from drf_spectacular.views import (
    SpectacularAPIView,
    SpectacularSwaggerView,
)

urlpatterns = [
    path("admin/", admin.site.urls),
    # API schema & docs
    path("api/schema/", SpectacularAPIView.as_view(), name="schema"),
    path(
        "api/docs/",
        SpectacularSwaggerView.as_view(url_name="schema"),
        name="swagger-ui",
    ),
    # App API routes (added in later milestones)
    path("api/", include("apps.prediction.urls")),
    path("api/", include("apps.training.urls")),
    path("api/", include("apps.analytics.urls")),
]
