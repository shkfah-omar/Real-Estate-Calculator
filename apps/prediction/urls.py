from django.urls import path

from .views import PredictView

app_name = "prediction"

urlpatterns = [
    path("predict/", PredictView.as_view(), name="predict"),
]
