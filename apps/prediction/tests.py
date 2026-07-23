import json
from unittest import mock

import numpy as np
import pandas as pd
from django.test import SimpleTestCase, TestCase
from django.urls import reverse

from ml import preprocessing
from ml.data_loader import TARGET


class ProjectSmokeTests(TestCase):
    """Sanity checks that the project is wired up correctly."""

    def test_openapi_schema_is_served(self):
        response = self.client.get(reverse("schema"))
        self.assertEqual(response.status_code, 200)

    def test_swagger_docs_page_loads(self):
        response = self.client.get(reverse("swagger-ui"))
        self.assertEqual(response.status_code, 200)


def _raw_like(n: int = 60) -> pd.DataFrame:
    """A small raw-Ames-like frame (no network) for pipeline tests."""
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        {
            "OverallQual": rng.integers(1, 11, n),
            "GrLivArea": rng.integers(600, 3000, n),
            "FullBath": rng.integers(1, 4, n),
            "HalfBath": rng.integers(0, 2, n),
            "BsmtFullBath": rng.integers(0, 2, n),
            "BsmtHalfBath": rng.integers(0, 2, n),
            "BedroomAbvGr": rng.integers(1, 6, n),
            "GarageCars": rng.integers(0, 4, n),
            "LotArea": rng.integers(2000, 15000, n),
            "YearBuilt": rng.integers(1900, 2010, n),
            "Neighborhood": rng.choice(["NAmes", "CollgCr", "OldTown"], n),
            "HouseStyle": rng.choice(["1Story", "2Story"], n),
            TARGET: rng.integers(80000, 400000, n).astype(float),
        }
    )


class PreprocessingTests(SimpleTestCase):
    def test_feature_frame_has_expected_columns(self):
        frame = preprocessing.build_feature_frame(_raw_like())
        self.assertEqual(
            list(frame.columns), preprocessing.FEATURES + [TARGET]
        )

    def test_total_bath_is_engineered_correctly(self):
        raw = _raw_like(5)
        frame = preprocessing.build_feature_frame(raw)
        expected = (
            raw["FullBath"]
            + 0.5 * raw["HalfBath"]
            + raw["BsmtFullBath"]
            + 0.5 * raw["BsmtHalfBath"]
        )
        pd.testing.assert_series_equal(
            frame["TotalBath"], expected, check_names=False
        )

    def test_split_preserves_row_count_and_feature_count(self):
        frame = preprocessing.build_feature_frame(_raw_like(50))
        X_train, X_test, y_train, y_test = preprocessing.split_data(frame)
        self.assertEqual(len(X_train) + len(X_test), 50)
        self.assertEqual(X_train.shape[1], len(preprocessing.FEATURES))

    def test_preprocessor_produces_dense_matrix_without_nans(self):
        frame = preprocessing.build_feature_frame(_raw_like())
        X_train, X_test, _, _ = preprocessing.split_data(frame)
        preprocessor = preprocessing.build_preprocessor()

        train_matrix = preprocessor.fit_transform(X_train)
        test_matrix = preprocessor.transform(X_test)

        self.assertFalse(np.isnan(train_matrix).any())
        self.assertEqual(train_matrix.shape[1], test_matrix.shape[1])


VALID_PAYLOAD = {
    "overall_quality": 7,
    "living_area": 1800,
    "bedrooms": 3,
    "bathrooms": 2.5,
    "lot_size": 9000,
    "garage_spaces": 2,
    "year_built": 2005,
    "neighborhood": "CollgCr",
    "house_style": "2Story",
}


def _fitted_predictor(name="Test Model"):
    """Build a small fitted predictor without touching persisted artifacts."""
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import Pipeline

    from ml.data_loader import TARGET
    from ml.predictor import Predictor

    frame = preprocessing.build_feature_frame(_raw_like(80))
    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessing.build_preprocessor()),
            ("model", LinearRegression()),
        ]
    ).fit(frame[preprocessing.FEATURES], frame[TARGET])
    return Predictor(pipeline, name, rmse=25000.0, r2=0.85)


class PredictApiTests(SimpleTestCase):
    def setUp(self):
        import apps.prediction.services as services

        self.services = services
        services._predictor = _fitted_predictor()

    def tearDown(self):
        self.services.reset_predictor()

    def _post(self, payload):
        return self.client.post(
            reverse("prediction:predict"),
            data=json.dumps(payload),
            content_type="application/json",
        )

    def test_valid_request_returns_prediction(self):
        response = self._post(VALID_PAYLOAD)
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["model_used"], "Test Model")
        self.assertGreater(body["predicted_price"], 0)
        self.assertIn("message", body["confidence"])

    def test_out_of_range_quality_is_rejected(self):
        payload = {**VALID_PAYLOAD, "overall_quality": 99}
        response = self._post(payload)
        self.assertEqual(response.status_code, 400)
        self.assertIn("overall_quality", response.json())

    def test_missing_field_is_rejected(self):
        payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "living_area"}
        response = self._post(payload)
        self.assertEqual(response.status_code, 400)
        self.assertIn("living_area", response.json())

    def test_returns_503_when_model_not_trained(self):
        from ml.predictor import ModelNotTrained

        self.services.reset_predictor()
        with mock.patch.object(
            self.services.Predictor, "load", side_effect=ModelNotTrained("no model")
        ):
            response = self._post(VALID_PAYLOAD)
        self.assertEqual(response.status_code, 503)
