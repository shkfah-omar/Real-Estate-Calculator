import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from django.test import SimpleTestCase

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
