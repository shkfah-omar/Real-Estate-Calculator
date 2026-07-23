from rest_framework import serializers

from .models import ModelResult, TrainingRun


class ModelResultSerializer(serializers.ModelSerializer):
    class Meta:
        model = ModelResult
        fields = ["name", "mae", "mse", "rmse", "r2", "training_time", "is_best"]


class TrainingRunSerializer(serializers.ModelSerializer):
    results = ModelResultSerializer(many=True, read_only=True)

    class Meta:
        model = TrainingRun
        fields = [
            "id",
            "trained_at",
            "best_model",
            "n_rows",
            "n_features",
            "n_train",
            "n_test",
            "test_size",
            "results",
        ]
