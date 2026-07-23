"""
Inference.

Loads the persisted best-model pipeline and produces price predictions for a
single house described by the curated feature set. Preprocessing travels with
the pipeline, so raw feature values can be passed straight through.

Standalone: no Django dependency.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import joblib
import pandas as pd

from ml.preprocessing import FEATURES

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"


class ModelNotTrained(Exception):
    """Raised when no persisted model/metadata is available yet."""


@dataclass
class PredictionResult:
    predicted_price: float
    model_name: str
    rmse: float
    r2: float


class Predictor:
    """Wraps a fitted pipeline together with its headline test metrics."""

    def __init__(self, pipeline, model_name: str, rmse: float, r2: float):
        self.pipeline = pipeline
        self.model_name = model_name
        self.rmse = rmse
        self.r2 = r2

    @classmethod
    def load(cls, model_path: Path = MODEL_PATH, metadata_path: Path = METADATA_PATH) -> "Predictor":
        model_path, metadata_path = Path(model_path), Path(metadata_path)
        if not model_path.exists() or not metadata_path.exists():
            raise ModelNotTrained(
                "No trained model found. Run training first "
                "(python manage.py train_model)."
            )
        pipeline = joblib.load(model_path)
        metadata = json.loads(metadata_path.read_text())

        best_name = metadata["best_model"]
        best = next(
            (r for r in metadata["results"] if r["name"] == best_name),
            {"rmse": float("nan"), "r2": float("nan")},
        )
        return cls(pipeline, best_name, float(best["rmse"]), float(best["r2"]))

    def predict(self, features: Dict[str, object]) -> PredictionResult:
        """Predict the sale price for one house given the curated features."""
        row = pd.DataFrame([{name: features[name] for name in FEATURES}])
        price = float(self.pipeline.predict(row)[0])
        return PredictionResult(price, self.model_name, self.rmse, self.r2)
