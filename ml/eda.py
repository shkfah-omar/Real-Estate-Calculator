"""
Exploratory data analysis for the Ames Housing dataset.

Generates the standard set of EDA figures and writes them to disk as PNGs so
they can be served by the Django ``analytics`` app. Runnable standalone:

    python -m ml.eda

This module has no Django dependency.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import matplotlib

matplotlib.use("Agg")  # headless backend: render to files, never to a window.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml.data_loader import TARGET, load_ames

# Default output location: served as static files by the analytics app.
DEFAULT_FIGURE_DIR = (
    Path(__file__).resolve().parents[1]
    / "apps"
    / "analytics"
    / "static"
    / "analytics"
    / "eda"
)

# Palette (kept consistent with the web UI accent colours).
_BLUE = "#378ADD"
_TEAL = "#1D9E75"
_CORAL = "#D85A30"


def generate_all(
    df: Optional[pd.DataFrame] = None,
    output_dir: Optional[Path] = None,
) -> List[Path]:
    """Generate every EDA figure and return the list of written file paths."""
    if df is None:
        df = load_ames()
    out_dir = Path(output_dir) if output_dir else DEFAULT_FIGURE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    figures = [
        _price_distribution,
        _missing_values,
        _correlation_heatmap,
        _scatter_plots,
        _box_plots,
        _feature_correlations,
    ]
    return [fn(df, out_dir) for fn in figures]


def _numeric_prices(df: pd.DataFrame) -> pd.Series:
    return pd.to_numeric(df[TARGET], errors="coerce")


def _price_distribution(df: pd.DataFrame, out_dir: Path) -> Path:
    prices = _numeric_prices(df).dropna()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(prices, bins=40, color=_BLUE, edgecolor="white")
    ax.set_title("Sale price distribution")
    ax.set_xlabel("Sale price ($)")
    ax.set_ylabel("Number of houses")
    ax.ticklabel_format(style="plain", axis="x")
    ax.axvline(prices.median(), color=_CORAL, linestyle="--", linewidth=1.5,
               label=f"Median ${prices.median():,.0f}")
    ax.legend()
    return _save(fig, out_dir / "price_distribution.png")


def _missing_values(df: pd.DataFrame, out_dir: Path) -> Path:
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values()
    fig, ax = plt.subplots(figsize=(8, max(4, len(missing) * 0.30)))
    if missing.empty:
        ax.text(0.5, 0.5, "No missing values", ha="center", va="center")
        ax.axis("off")
    else:
        ax.barh(missing.index, missing.values, color=_CORAL)
        ax.set_xlabel("Missing count")
        for i, v in enumerate(missing.values):
            ax.text(v, i, f" {v}", va="center", fontsize=8)
    ax.set_title("Missing values by feature")
    return _save(fig, out_dir / "missing_values.png")


def _correlation_heatmap(df: pd.DataFrame, out_dir: Path) -> Path:
    numeric = df.select_dtypes(include=[np.number])
    corr = numeric.corr()
    top = corr[TARGET].abs().sort_values(ascending=False).head(12).index
    matrix = numeric[top].corr()

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(matrix, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(top)))
    ax.set_xticklabels(top, rotation=90)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top)
    for i in range(len(top)):
        for j in range(len(top)):
            ax.text(j, i, f"{matrix.iloc[i, j]:.2f}", ha="center", va="center",
                    fontsize=7, color="black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Correlation heatmap (top features vs. sale price)")
    return _save(fig, out_dir / "correlation_heatmap.png")


def _scatter_plots(df: pd.DataFrame, out_dir: Path) -> Path:
    prices = _numeric_prices(df)
    candidates = ["GrLivArea", "OverallQual", "TotalBsmtSF", "GarageArea"]
    features = [c for c in candidates if c in df.columns][:4]

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, feature in zip(axes.ravel(), features):
        ax.scatter(pd.to_numeric(df[feature], errors="coerce"), prices,
                   s=12, alpha=0.4, color=_TEAL)
        ax.set_xlabel(feature)
        ax.set_ylabel("Sale price ($)")
        ax.set_title(f"{feature} vs. sale price")
    for ax in axes.ravel()[len(features):]:
        ax.axis("off")
    fig.suptitle("Feature relationships with sale price", fontsize=13)
    return _save(fig, out_dir / "scatter_plots.png")


def _box_plots(df: pd.DataFrame, out_dir: Path) -> Path:
    prices = _numeric_prices(df)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Sale price by overall quality (ordinal numeric).
    if "OverallQual" in df.columns:
        quality = pd.to_numeric(df["OverallQual"], errors="coerce")
        levels = sorted(quality.dropna().unique())
        groups = [prices[quality == q].dropna() for q in levels]
        axes[0].boxplot(groups, tick_labels=[int(q) for q in levels])
        axes[0].set_xlabel("Overall quality")
        axes[0].set_ylabel("Sale price ($)")
        axes[0].set_title("Sale price by overall quality")

    # Sale price by house style (categorical).
    style_col = "HouseStyle" if "HouseStyle" in df.columns else None
    if style_col:
        styles = df[style_col].astype("object").fillna("NA")
        order = styles.value_counts().index.tolist()
        groups = [prices[styles == s].dropna() for s in order]
        axes[1].boxplot(groups, tick_labels=order)
        axes[1].set_xlabel("House style")
        axes[1].set_ylabel("Sale price ($)")
        axes[1].set_title("Sale price by house style")
        axes[1].tick_params(axis="x", rotation=45)

    return _save(fig, out_dir / "box_plots.png")


def _feature_correlations(df: pd.DataFrame, out_dir: Path) -> Path:
    numeric = df.select_dtypes(include=[np.number])
    corr = numeric.corr()[TARGET].drop(TARGET).abs().sort_values().tail(12)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(corr.index, corr.values, color=_BLUE)
    ax.set_xlabel("Absolute correlation with sale price")
    ax.set_title("Top features correlated with sale price")
    for i, v in enumerate(corr.values):
        ax.text(v, i, f" {v:.2f}", va="center", fontsize=8)
    return _save(fig, out_dir / "feature_correlations.png")


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


if __name__ == "__main__":
    written = generate_all()
    print(f"Wrote {len(written)} EDA figures:")
    for p in written:
        print(f"  - {p}")
