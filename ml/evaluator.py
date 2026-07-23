"""
Model evaluation metrics.

Computes the standard regression metrics (MAE, MSE, RMSE, R²) used to compare
the candidate models and to select the best performer. Standalone: no Django
dependency.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


@dataclass
class EvaluationResult:
    """Regression metrics for a single model on a held-out test set."""

    mae: float
    mse: float
    rmse: float
    r2: float

    def as_dict(self) -> dict:
        return asdict(self)


def evaluate(y_true, y_pred) -> EvaluationResult:
    """Compute MAE, MSE, RMSE, and R² for predictions against ground truth."""
    mse = float(mean_squared_error(y_true, y_pred))
    return EvaluationResult(
        mae=float(mean_absolute_error(y_true, y_pred)),
        mse=mse,
        rmse=float(np.sqrt(mse)),
        r2=float(r2_score(y_true, y_pred)),
    )
