import numpy as np
import pandas as pd
from django.test import SimpleTestCase, TestCase
from django.urls import reverse

from apps.training.models import ModelResult, TrainingRun
from apps.training.services import import_run, latest_run
from ml.data_loader import TARGET
from ml.evaluator import evaluate
from ml.preprocessing import FEATURES, NUMERIC_FEATURES
from ml.trainer import (
    build_models,
    extract_feature_importance,
    select_best,
    train_models,
)


def fake_metadata() -> dict:
    """A representative metadata payload for exercising the import + API layer."""
    results = [
        {"name": "Gradient Boosting", "mae": 18000, "mse": 7.5e8, "rmse": 27350, "r2": 0.9025, "training_time": 0.28},
        {"name": "Random Forest", "mae": 18600, "mse": 8.2e8, "rmse": 28600, "r2": 0.8933, "training_time": 0.24},
        {"name": "Linear Regression", "mae": 22000, "mse": 1.3e9, "rmse": 36024, "r2": 0.8308, "training_time": 0.11},
        {"name": "Lasso Regression", "mae": 22000, "mse": 1.3e9, "rmse": 36025, "r2": 0.8308, "training_time": 0.03},
        {"name": "Ridge Regression", "mae": 22000, "mse": 1.3e9, "rmse": 36064, "r2": 0.8304, "training_time": 0.01},
        {"name": "Decision Tree", "mae": 27800, "mse": 1.6e9, "rmse": 39854, "r2": 0.7929, "training_time": 0.01},
    ]
    return {
        "trained_at": "2026-07-23T12:00:00+00:00",
        "best_model": "Gradient Boosting",
        "features": FEATURES,
        "dataset": {"n_rows": 1460, "n_features": 9, "n_train": 1168, "n_test": 292, "test_size": 0.2},
        "results": results,
        "feature_importance": [{"feature": f, "importance": 1 / len(FEATURES)} for f in FEATURES],
        "categories": {"Neighborhood": ["CollgCr", "NAmes", "OldTown"], "HouseStyle": ["1Story", "2Story"]},
        "feature_stats": {f: {"min": 0.0, "max": 1.0, "median": 0.5} for f in NUMERIC_FEATURES},
    }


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


class ImportRunTests(TestCase):
    def test_import_creates_run_and_flags_best_model(self):
        run = import_run(fake_metadata())

        self.assertEqual(run.n_rows, 1460)
        self.assertEqual(run.results.count(), 6)
        self.assertEqual(latest_run(), run)

        best = ModelResult.objects.get(run=run, is_best=True)
        self.assertEqual(best.name, "Gradient Boosting")
        self.assertEqual(ModelResult.objects.filter(run=run, is_best=True).count(), 1)


class ModelsApiTests(TestCase):
    def test_returns_404_without_a_run(self):
        response = self.client.get(reverse("training:models"))
        self.assertEqual(response.status_code, 404)

    def test_lists_models_of_latest_run(self):
        import_run(fake_metadata())
        response = self.client.get(reverse("training:models"))
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["best_model"], "Gradient Boosting")
        self.assertEqual(len(body["results"]), 6)
