"""
Dataset acquisition and caching for the Ames Housing data.

The Ames Housing dataset is fetched once from OpenML and cached locally as a
CSV so subsequent runs (EDA, training, tests) do not require network access.
This module is standalone: it has no Django dependency.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
CACHE_FILE = DATA_DIR / "ames.csv"

TARGET = "SalePrice"

# OpenML dataset id for the Ames Housing "house_prices" dataset.
_OPENML_DATA_ID = 42165


def load_ames(refresh: bool = False) -> pd.DataFrame:
    """Return the Ames Housing dataset as a DataFrame.

    Uses a local CSV cache when available. Pass ``refresh=True`` to force a
    fresh download from OpenML.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if CACHE_FILE.exists() and not refresh:
        return pd.read_csv(CACHE_FILE)

    df = _download_ames()
    df.to_csv(CACHE_FILE, index=False)
    return df


def _download_ames() -> pd.DataFrame:
    """Download the Ames Housing dataset from OpenML."""
    from sklearn.datasets import fetch_openml

    bunch = fetch_openml(
        data_id=_OPENML_DATA_ID,
        as_frame=True,
        parser="auto",
    )
    df = bunch.frame.copy()

    # Drop the OpenML row identifier if present; it carries no signal.
    if "Id" in df.columns:
        df = df.drop(columns=["Id"])

    # Ensure the target is numeric (OpenML occasionally types it as object).
    if TARGET in df.columns:
        df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

    return df


if __name__ == "__main__":
    frame = load_ames()
    print(f"Loaded Ames Housing dataset: {frame.shape[0]} rows, {frame.shape[1]} columns")
    print(f"Cached at: {CACHE_FILE}")
