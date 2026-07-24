import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from django.test import SimpleTestCase, TestCase
from django.urls import reverse

from apps.training.services import import_run
from apps.training.tests import fake_metadata
from ml import eda


def _synthetic_frame(n: int = 60) -> pd.DataFrame:
    """A small Ames-like frame for exercising the EDA figure generation."""
    rng = np.random.default_rng(0)
    quality = rng.integers(1, 11, size=n)
    frame = pd.DataFrame(
        {
            "OverallQual": quality,
            "GrLivArea": rng.integers(600, 3000, size=n),
            "TotalBsmtSF": rng.integers(0, 2000, size=n),
            "GarageArea": rng.integers(0, 900, size=n),
            "HouseStyle": rng.choice(["1Story", "2Story", "SLvl"], size=n),
            "SalePrice": quality * 20000 + rng.integers(0, 50000, size=n),
        }
    )
    # Introduce missing values so the missing-value figure has content.
    frame.loc[frame.index[:5], "GarageArea"] = np.nan
    return frame


class EdaGenerationTests(SimpleTestCase):
    def test_generate_all_writes_every_figure(self):
        df = _synthetic_frame()
        with tempfile.TemporaryDirectory() as tmp:
            paths = eda.generate_all(df=df, output_dir=Path(tmp))
            self.assertEqual(len(paths), 6)
            for path in paths:
                self.assertTrue(path.exists(), f"missing figure: {path}")
                self.assertGreater(path.stat().st_size, 0)


class AnalyticsApiTests(TestCase):
    def test_endpoints_return_404_without_a_run(self):
        for name in ["model-comparison", "feature-importance", "statistics"]:
            response = self.client.get(reverse(f"analytics:{name}"))
            self.assertEqual(response.status_code, 404, name)

    def test_model_comparison_returns_metrics_and_chart(self):
        import_run(fake_metadata())
        response = self.client.get(reverse("analytics:model-comparison"))
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["best_model"], "Gradient Boosting")
        self.assertEqual(len(body["models"]), 6)
        self.assertEqual(len(body["chart"]["labels"]), 6)

    def test_feature_importance_returns_ranked_features(self):
        import_run(fake_metadata())
        response = self.client.get(reverse("analytics:feature-importance"))
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["model"], "Gradient Boosting")
        self.assertEqual(len(body["features"]), len(fake_metadata()["features"]))

    def test_statistics_exposes_dashboard_fields(self):
        import_run(fake_metadata())
        response = self.client.get(reverse("analytics:statistics"))
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["best_model"], "Gradient Boosting")
        self.assertEqual(body["n_rows"], 1460)
        self.assertIn("Neighborhood", body["categories"])

    def test_eda_lists_figures_without_a_run(self):
        response = self.client.get(reverse("analytics:eda"))
        self.assertEqual(response.status_code, 200)
        figures = response.json()["figures"]
        self.assertEqual(len(figures), 6)
        self.assertTrue(figures[0]["url"].endswith(".png"))


class PageRenderTests(TestCase):
    PAGES = [
        "dashboard", "predict-page", "compare-page", "model-comparison-page",
        "feature-importance-page", "eda-page", "training-page", "about-page",
    ]

    def test_all_pages_render_without_a_run(self):
        for name in self.PAGES:
            response = self.client.get(reverse(name))
            self.assertEqual(response.status_code, 200, name)

    def test_dashboard_shows_stats_with_a_run(self):
        import_run(fake_metadata())
        response = self.client.get(reverse("dashboard"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Gradient Boosting")
        self.assertContains(response, "1,460")
