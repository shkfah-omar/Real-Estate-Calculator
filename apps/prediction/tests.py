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
