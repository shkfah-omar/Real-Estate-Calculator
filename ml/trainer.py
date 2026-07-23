"""
Model training, selection, and persistence.

Trains the six candidate regression models, each wrapped together with the
preprocessing transformer in a single scikit-learn ``Pipeline`` so that
preprocessing is fit on training data only and reproduced automatically at
inference. Every model is timed and evaluated on the held-out test set; the
best performer (by R²) is persisted with joblib alongside a JSON metadata file
consumed by the Django layer.

Standalone: no Django dependency. Run with ``python -m ml.trainer``.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from ml.data_loader import load_ames
from ml.evaluator import EvaluationResult, evaluate
from ml.preprocessing import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TEST_SIZE,
    build_feature_frame,
    build_preprocessor,
    split_data,
)

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"


@dataclass
class ModelResult:
    name: str
    metrics: EvaluationResult
    training_time: float
    pipeline: Pipeline = field(repr=False)


def build_models(random_state: int = RANDOM_STATE) -> Dict[str, RegressorMixin]:
    """Return the candidate estimators keyed by display name."""
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(random_state=random_state),
        "Lasso Regression": Lasso(random_state=random_state, max_iter=10000),
        "Decision Tree": DecisionTreeRegressor(random_state=random_state),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, random_state=random_state, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(random_state=random_state),
    }


def train_models(
    frame: pd.DataFrame, random_state: int = RANDOM_STATE
) -> Tuple[List[ModelResult], int, int]:
    """Train and evaluate every candidate model on the given feature frame.

    Returns the per-model results plus the train/test row counts.
    """
    X_train, X_test, y_train, y_test = split_data(frame, random_state=random_state)

    results: List[ModelResult] = []
    for name, estimator in build_models(random_state).items():
        pipeline = Pipeline(
            steps=[
                ("preprocess", build_preprocessor()),
                ("model", estimator),
            ]
        )
        start = time.perf_counter()
        pipeline.fit(X_train, y_train)
        elapsed = time.perf_counter() - start

        metrics = evaluate(y_test, pipeline.predict(X_test))
        results.append(ModelResult(name, metrics, elapsed, pipeline))

    return results, len(X_train), len(X_test)


def select_best(results: List[ModelResult]) -> ModelResult:
    """Select the best model by highest R²."""
    return max(results, key=lambda r: r.metrics.r2)


def extract_feature_importance(pipeline: Pipeline) -> List[dict]:
    """Rank the original features by importance for a fitted pipeline.

    Tree-based models expose ``feature_importances_``; linear models expose
    ``coef_`` (absolute value used). One-hot encoded columns are aggregated
    back to their original categorical feature, and the result is normalised
    to sum to 1.
    """
    model = pipeline.named_steps["model"]
    preprocessor = pipeline.named_steps["preprocess"]
    encoded_names = preprocessor.get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        raw = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        raw = np.abs(np.asarray(model.coef_, dtype=float)).ravel()
    else:
        return []

    aggregated = {feature: 0.0 for feature in FEATURES}
    for name, importance in zip(encoded_names, raw):
        aggregated[_base_feature(name)] += float(importance)

    total = sum(aggregated.values()) or 1.0
    ranked = [
        {"feature": feature, "importance": value / total}
        for feature, value in aggregated.items()
    ]
    ranked.sort(key=lambda item: item["importance"], reverse=True)
    return ranked


def _base_feature(encoded_name: str) -> str:
    """Map an encoded column name back to its original feature."""
    stripped = encoded_name.split("__", 1)[-1]
    if stripped in NUMERIC_FEATURES:
        return stripped
    for categorical in CATEGORICAL_FEATURES:
        if stripped.startswith(f"{categorical}_"):
            return categorical
    return stripped


def build_metadata(
    results: List[ModelResult],
    best: ModelResult,
    frame: pd.DataFrame,
    n_train: int,
    n_test: int,
) -> dict:
    """Assemble the JSON metadata describing a training run.

    Includes category options and numeric feature ranges so the web layer can
    build the prediction form (dropdowns, sensible defaults) without touching
    the dataset at request time.
    """
    return {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "best_model": best.name,
        "features": FEATURES,
        "dataset": {
            "n_rows": int(len(frame)),
            "n_features": len(FEATURES),
            "n_train": int(n_train),
            "n_test": int(n_test),
            "test_size": TEST_SIZE,
        },
        "results": [
            {
                "name": result.name,
                "mae": result.metrics.mae,
                "mse": result.metrics.mse,
                "rmse": result.metrics.rmse,
                "r2": result.metrics.r2,
                "training_time": result.training_time,
            }
            for result in results
        ],
        "feature_importance": extract_feature_importance(best.pipeline),
        "categories": _category_options(frame),
        "feature_stats": _numeric_feature_stats(frame),
    }


def _category_options(frame: pd.DataFrame) -> Dict[str, List[str]]:
    """Sorted distinct values for each categorical feature (for form dropdowns)."""
    return {
        column: sorted(frame[column].dropna().astype(str).unique().tolist())
        for column in CATEGORICAL_FEATURES
    }


def _numeric_feature_stats(frame: pd.DataFrame) -> Dict[str, dict]:
    """Min/max/median for each numeric feature (for form defaults and ranges)."""
    stats: Dict[str, dict] = {}
    for column in NUMERIC_FEATURES:
        values = pd.to_numeric(frame[column], errors="coerce")
        stats[column] = {
            "min": float(values.min()),
            "max": float(values.max()),
            "median": float(values.median()),
        }
    return stats


def run_training(refresh: bool = False) -> dict:
    """Full pipeline: load data, train all models, persist the best + metadata."""
    frame = build_feature_frame(load_ames(refresh=refresh))
    results, n_train, n_test = train_models(frame)
    best = select_best(results)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best.pipeline, MODEL_PATH)

    metadata = build_metadata(results, best, frame, n_train, n_test)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))
    return metadata


if __name__ == "__main__":
    meta = run_training()
    print(f"Trained on {meta['dataset']['n_rows']} rows "
          f"({meta['dataset']['n_train']} train / {meta['dataset']['n_test']} test)\n")
    print(f"{'Model':<20} {'MAE':>10} {'RMSE':>10} {'R2':>8} {'Time(s)':>9}")
    print("-" * 60)
    for row in sorted(meta["results"], key=lambda r: r["r2"], reverse=True):
        print(f"{row['name']:<20} {row['mae']:>10,.0f} {row['rmse']:>10,.0f} "
              f"{row['r2']:>8.4f} {row['training_time']:>9.2f}")
    print("-" * 60)
    print(f"Best model: {meta['best_model']}  ->  {MODEL_PATH.name}")
