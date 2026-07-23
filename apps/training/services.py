"""
Training service layer.

Bridges the standalone ``ml`` package and the Django ORM: runs the training
pipeline, imports its metadata into the database, and exposes the active run
to the rest of the application. Views stay thin by delegating here.
"""
from __future__ import annotations

from typing import Optional

from django.db import transaction
from django.utils.dateparse import parse_datetime

from .models import ModelResult, TrainingRun


def latest_run() -> Optional[TrainingRun]:
    """Return the most recently imported training run, or ``None``."""
    return TrainingRun.objects.first()


@transaction.atomic
def import_run(metadata: dict) -> TrainingRun:
    """Create a ``TrainingRun`` (and its ``ModelResult`` rows) from metadata."""
    dataset = metadata["dataset"]
    run = TrainingRun.objects.create(
        trained_at=parse_datetime(metadata["trained_at"]),
        best_model=metadata["best_model"],
        n_rows=dataset["n_rows"],
        n_features=dataset["n_features"],
        n_train=dataset["n_train"],
        n_test=dataset["n_test"],
        test_size=dataset["test_size"],
        features=metadata.get("features", []),
        feature_importance=metadata.get("feature_importance", []),
        categories=metadata.get("categories", {}),
        feature_stats=metadata.get("feature_stats", {}),
    )

    best_name = metadata["best_model"]
    ModelResult.objects.bulk_create(
        [
            ModelResult(
                run=run,
                name=result["name"],
                mae=result["mae"],
                mse=result["mse"],
                rmse=result["rmse"],
                r2=result["r2"],
                training_time=result["training_time"],
                is_best=(result["name"] == best_name),
            )
            for result in metadata["results"]
        ]
    )
    return run


def train_and_import(refresh: bool = False) -> TrainingRun:
    """Run the full training pipeline and import the results into the database."""
    from ml.trainer import run_training

    metadata = run_training(refresh=refresh)
    run = import_run(metadata)

    # A newly trained model invalidates the cached predictor.
    from apps.prediction.services import reset_predictor

    reset_predictor()
    return run
