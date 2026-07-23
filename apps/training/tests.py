import numpy as np
import pandas as pd
from django.test import SimpleTestCase

from ml.data_loader import TARGET
from ml.evaluator import evaluate
from ml.preprocessing import FEATURES
from ml.trainer import (
    build_models,
    extract_feature_importance,
    select_best,
    train_models,
)


def _feature_frame(n: int = 80) -> pd.DataFrame:
    """A synthetic curated feature frame with a learnable price signal."""
    rng = np.random.default_rng(2)
    quality = rng.integers(1, 11, n)
    area = rng.integers(600, 3000, n)
    price = quality * 15000 + area * 40 + rng.normal(0, 10000, n)
    return pd.DataFrame(
        {
            "OverallQual": quality,
            "GrLivArea": area,
            "TotalBath": rng.integers(1, 4, n).astype(float),
            "BedroomAbvGr": rng.integers(1, 6, n),
            "GarageCars": rng.integers(0, 4, n),
            "LotArea": rng.integers(2000, 15000, n),
            "YearBuilt": rng.integers(1900, 2010, n),
            "Neighborhood": rng.choice(["NAmes", "CollgCr", "OldTown"], n),
            "HouseStyle": rng.choice(["1Story", "2Story"], n),
            TARGET: price,
        }
    )


class EvaluatorTests(SimpleTestCase):
    def test_perfect_predictions_score_ideally(self):
        y = np.array([100.0, 200.0, 300.0, 400.0])
        result = evaluate(y, y)
        self.assertAlmostEqual(result.mae, 0.0)
        self.assertAlmostEqual(result.mse, 0.0)
        self.assertAlmostEqual(result.rmse, 0.0)
        self.assertAlmostEqual(result.r2, 1.0)

    def test_rmse_is_sqrt_of_mse(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.5, 2.5, 2.0])
        result = evaluate(y_true, y_pred)
        self.assertAlmostEqual(result.rmse, result.mse ** 0.5)


class TrainerTests(SimpleTestCase):
    def test_build_models_returns_all_six(self):
        models = build_models()
        self.assertEqual(len(models), 6)
        for name in [
            "Linear Regression",
            "Ridge Regression",
            "Lasso Regression",
            "Decision Tree",
            "Random Forest",
            "Gradient Boosting",
        ]:
            self.assertIn(name, models)

    def test_train_models_evaluates_all_and_predicts(self):
        frame = _feature_frame()
        results, n_train, n_test = train_models(frame)

        self.assertEqual(len(results), 6)
        self.assertEqual(n_train + n_test, len(frame))

        best = select_best(results)
        self.assertEqual(best.metrics.r2, max(r.metrics.r2 for r in results))

        predictions = best.pipeline.predict(frame[FEATURES].head())
        self.assertEqual(len(predictions), 5)

    def test_feature_importance_covers_features_and_normalises(self):
        results, _, _ = train_models(_feature_frame())
        importance = extract_feature_importance(select_best(results).pipeline)

        self.assertEqual({item["feature"] for item in importance}, set(FEATURES))
        self.assertAlmostEqual(
            sum(item["importance"] for item in importance), 1.0, places=5
        )
