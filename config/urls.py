"""Root URL configuration for the House Price Prediction Platform."""
from django.contrib import admin
from django.urls import include, path
from drf_spectacular.views import (
    SpectacularAPIView,
    SpectacularSwaggerView,
)

from apps.analytics.pages import (
    AboutView,
    DashboardView,
    EdaPageView,
    FeatureImportancePageView,
    ModelComparisonPageView,
)
from apps.prediction.pages import ComparePageView, PredictPageView
from apps.training.pages import TrainingPageView

urlpatterns = [
    path("admin/", admin.site.urls),
    # HTML pages
    path("", DashboardView.as_view(), name="dashboard"),
    path("predict/", PredictPageView.as_view(), name="predict-page"),
    path("compare/", ComparePageView.as_view(), name="compare-page"),
    path("models/", ModelComparisonPageView.as_view(), name="model-comparison-page"),
    path("feature-importance/", FeatureImportancePageView.as_view(), name="feature-importance-page"),
    path("eda/", EdaPageView.as_view(), name="eda-page"),
    path("training/", TrainingPageView.as_view(), name="training-page"),
    path("about/", AboutView.as_view(), name="about-page"),
    # API schema & docs
    path("api/schema/", SpectacularAPIView.as_view(), name="schema"),
    path("api/docs/", SpectacularSwaggerView.as_view(url_name="schema"), name="swagger-ui"),
    # API routes
    path("api/", include("apps.prediction.urls")),
    path("api/", include("apps.training.urls")),
    path("api/", include("apps.analytics.urls")),
]
