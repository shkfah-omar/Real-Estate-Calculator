"""
Data preprocessing and feature engineering for the Ames Housing data.

The raw dataset has 79 features, but the application collects a focused set of
inputs from the user. To keep training and inference perfectly aligned, this
module maps the raw data onto a curated feature set that matches the
prediction form exactly, then builds a leakage-free scikit-learn
preprocessing pipeline.

Design
------
* ``build_feature_frame``  : raw Ames -> curated model features (+ target).
* ``build_preprocessor``   : ColumnTransformer (impute + scale / one-hot).
* ``split_data``           : deterministic train/test split.

The ``ColumnTransformer`` is fit only on the training split and is later
combined with each estimator inside a single ``Pipeline`` (see ``trainer``),
so the same transformations are reproduced automatically at inference time.

This module has no Django dependency.
"""
from __future__ import annotations

from typing import List, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.data_loader import TARGET, load_ames

# Curated feature set. These names are the model's public schema: the
# prediction form and the API request payload use exactly these fields.
NUMERIC_FEATURES: List[str] = [
    "OverallQual",    # overall material/finish quality (1-10)
    "GrLivArea",      # above-grade living area (sq ft)
    "TotalBath",      # engineered: full + half + basement bathrooms
    "BedroomAbvGr",   # bedrooms above grade
    "GarageCars",     # garage capacity (cars)
    "LotArea",        # lot size (sq ft)
    "YearBuilt",      # original construction year
]
CATEGORICAL_FEATURES: List[str] = [
    "Neighborhood",
    "HouseStyle",
]
FEATURES: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

RANDOM_STATE = 42
TEST_SIZE = 0.2


def build_feature_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Map raw Ames columns onto the curated modelling feature set.

    Returns a frame containing exactly ``FEATURES`` plus ``TARGET`` (when the
    target is present in ``raw``).
    """
    frame = pd.DataFrame(index=raw.index)
    frame["OverallQual"] = raw["OverallQual"]
    frame["GrLivArea"] = raw["GrLivArea"]
    frame["TotalBath"] = _engineer_total_bath(raw)
    frame["BedroomAbvGr"] = raw["BedroomAbvGr"]
    frame["GarageCars"] = raw["GarageCars"]
    frame["LotArea"] = raw["LotArea"]
    frame["YearBuilt"] = raw["YearBuilt"]
    frame["Neighborhood"] = raw["Neighborhood"]
    frame["HouseStyle"] = raw["HouseStyle"]

    if TARGET in raw.columns:
        frame[TARGET] = pd.to_numeric(raw[TARGET], errors="coerce")

    return frame


def _engineer_total_bath(raw: pd.DataFrame) -> pd.Series:
    """Combine full/half bathrooms (including basement) into one count.

    Half baths count as 0.5. Missing values are treated as zero, matching the
    dataset convention (e.g. no basement means no basement bathrooms).
    """
    def col(name: str) -> pd.Series:
        if name in raw.columns:
            return pd.to_numeric(raw[name], errors="coerce").fillna(0)
        return pd.Series(0.0, index=raw.index)

    return (
        col("FullBath")
        + 0.5 * col("HalfBath")
        + col("BsmtFullBath")
        + 0.5 * col("BsmtHalfBath")
    )


def build_preprocessor() -> ColumnTransformer:
    """Return the (unfitted) preprocessing transformer for the feature set.

    Numeric features are median-imputed and standardised; categorical features
    are mode-imputed and one-hot encoded. ``handle_unknown='ignore'`` keeps
    inference robust to categories not seen during training.
    """
    numeric = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ]
    )


def split_data(
    frame: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split a feature frame into train/test X and y.

    Rows with a missing target are dropped first.
    """
    frame = frame.dropna(subset=[TARGET])
    X = frame[FEATURES]
    y = frame[TARGET]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def load_features(refresh: bool = False) -> pd.DataFrame:
    """Convenience: load the raw dataset and return the curated feature frame."""
    return build_feature_frame(load_ames(refresh=refresh))


if __name__ == "__main__":
    features = load_features()
    X_train, X_test, y_train, y_test = split_data(features)
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(X_train)
    print(f"Feature frame: {features.shape[0]} rows, {len(FEATURES)} features")
    print(f"Train/test split: {X_train.shape[0]} / {X_test.shape[0]}")
    print(f"Transformed training matrix: {transformed.shape}")
