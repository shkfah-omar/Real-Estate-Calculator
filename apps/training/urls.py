from django.urls import path

from .views import ModelsView, TrainView

app_name = "training"

urlpatterns = [
    path("models/", ModelsView.as_view(), name="models"),
    path("train/", TrainView.as_view(), name="train"),
]
