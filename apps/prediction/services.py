"""
Prediction service layer.

Maps the API's user-friendly request fields onto the model's feature schema,
runs inference through a cached predictor, and builds the response (predicted
price, confidence band, and the model used).
"""
from __future__ import annotations

from typing import Optional

from ml.predictor import ModelNotTrained, Predictor

# API request field  ->  model feature name.
FIELD_MAP = {
    "overall_quality": "OverallQual",
    "living_area": "GrLivArea",
    "bathrooms": "TotalBath",
    "bedrooms": "BedroomAbvGr",
    "garage_spaces": "GarageCars",
    "lot_size": "LotArea",
    "year_built": "YearBuilt",
    "neighborhood": "Neighborhood",
    "house_style": "HouseStyle",
}

_predictor: Optional[Predictor] = None


def get_predictor() -> Predictor:
    """Return the cached predictor, loading it from disk on first use."""
    global _predictor
    if _predictor is None:
        _predictor = Predictor.load()
    return _predictor


def reset_predictor() -> None:
    """Drop the cached predictor so the next call reloads the latest model."""
    global _predictor
    _predictor = None


def predict_price(payload: dict) -> dict:
    """Run inference for one house and shape the API response."""
    features = {feature: payload[field] for field, feature in FIELD_MAP.items()}
    result = get_predictor().predict(features)

    lower = max(0.0, result.predicted_price - result.rmse)
    upper = result.predicted_price + result.rmse
    return {
        "predicted_price": round(result.predicted_price, 2),
        "model_used": result.model_name,
        "confidence": {
            "rmse": round(result.rmse, 2),
            "r2": round(result.r2, 4),
            "lower": round(lower, 2),
            "upper": round(upper, 2),
            "message": _confidence_message(result),
        },
    }


def _confidence_message(result) -> str:
    return (
        f"Estimated within ±${result.rmse:,.0f} of this value "
        f"(model RMSE). {result.model_name} explains "
        f"{result.r2 * 100:.0f}% of price variation on unseen data."
    )


__all__ = [
    "FIELD_MAP",
    "ModelNotTrained",
    "get_predictor",
    "reset_predictor",
    "predict_price",
]
