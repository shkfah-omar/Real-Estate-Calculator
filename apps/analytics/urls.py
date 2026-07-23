from django.urls import path

from .views import (
    EdaView,
    FeatureImportanceView,
    ModelComparisonView,
    StatisticsView,
)

app_name = "analytics"

urlpatterns = [
    path("model-comparison/", ModelComparisonView.as_view(), name="model-comparison"),
    path("feature-importance/", FeatureImportanceView.as_view(), name="feature-importance"),
    path("statistics/", StatisticsView.as_view(), name="statistics"),
    path("eda/", EdaView.as_view(), name="eda"),
]
