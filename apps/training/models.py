from django.db import models


class TrainingRun(models.Model):
    """A single execution of the training pipeline.

    Stores dataset statistics, the winning model, per-feature importance, and
    the metadata needed by the web layer (category options, feature ranges) so
    read endpoints never have to re-run the ML pipeline.
    """

    trained_at = models.DateTimeField()
    best_model = models.CharField(max_length=100)

    n_rows = models.PositiveIntegerField()
    n_features = models.PositiveIntegerField()
    n_train = models.PositiveIntegerField()
    n_test = models.PositiveIntegerField()
    test_size = models.FloatField()

    features = models.JSONField(default=list)
    feature_importance = models.JSONField(default=list)
    categories = models.JSONField(default=dict)
    feature_stats = models.JSONField(default=dict)

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [models.Index(fields=["-created_at"])]

    def __str__(self) -> str:
        return f"Run {self.pk} · {self.best_model} · {self.trained_at:%Y-%m-%d %H:%M}"


class ModelResult(models.Model):
    """Evaluation metrics for one candidate model within a training run."""

    run = models.ForeignKey(
        TrainingRun, related_name="results", on_delete=models.CASCADE
    )
    name = models.CharField(max_length=100)

    mae = models.FloatField()
    mse = models.FloatField()
    rmse = models.FloatField()
    r2 = models.FloatField()
    training_time = models.FloatField()
    is_best = models.BooleanField(default=False)

    class Meta:
        ordering = ["-r2"]

    def __str__(self) -> str:
        return f"{self.name} (R²={self.r2:.4f})"
