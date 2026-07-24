"""HTML page views for prediction and house comparison."""
from django.views.generic import TemplateView

from apps.analytics.services import statistics


def _form_context() -> dict:
    """Build the prediction form descriptors (fields, options, defaults).

    Numeric bounds and defaults come from the dataset's feature statistics so
    the form is pre-filled with sensible, in-distribution values.
    """
    stats = statistics()
    if stats is None:
        return {"has_model": False}

    fs = stats.get("feature_stats", {})

    def spec(feature, default):
        info = fs.get(feature, {})
        return {
            "min": info.get("min", default),
            "max": info.get("max", default),
            "median": info.get("median", default),
        }

    numeric_fields = [
        {"id": "overall_quality", "label": "Overall quality (1-10)", "min": 1, "max": 10, "step": 1,
         "value": int(spec("OverallQual", 6)["median"])},
        {"id": "living_area", "label": "Living area (sq ft)", "step": 1,
         "min": int(spec("GrLivArea", 500)["min"]), "max": int(spec("GrLivArea", 6000)["max"]),
         "value": int(spec("GrLivArea", 1500)["median"])},
        {"id": "bedrooms", "label": "Bedrooms", "min": 0, "max": 10, "step": 1,
         "value": int(spec("BedroomAbvGr", 3)["median"])},
        {"id": "bathrooms", "label": "Bathrooms", "min": 0, "max": 8, "step": 0.5,
         "value": spec("TotalBath", 2)["median"]},
        {"id": "lot_size", "label": "Lot size (sq ft)", "step": 1,
         "min": int(spec("LotArea", 1000)["min"]), "max": int(spec("LotArea", 100000)["max"]),
         "value": int(spec("LotArea", 9000)["median"])},
        {"id": "garage_spaces", "label": "Garage spaces", "min": 0, "max": 5, "step": 1,
         "value": int(spec("GarageCars", 2)["median"])},
        {"id": "year_built", "label": "Year built", "step": 1,
         "min": int(spec("YearBuilt", 1870)["min"]), "max": int(spec("YearBuilt", 2010)["max"]),
         "value": int(spec("YearBuilt", 1975)["median"])},
    ]
    categorical_fields = [
        {"id": "neighborhood", "label": "Neighborhood",
         "options": stats.get("categories", {}).get("Neighborhood", [])},
        {"id": "house_style", "label": "House style",
         "options": stats.get("categories", {}).get("HouseStyle", [])},
    ]
    return {
        "has_model": True,
        "numeric_fields": numeric_fields,
        "categorical_fields": categorical_fields,
    }


class PredictPageView(TemplateView):
    template_name = "pages/predict.html"

    def get_context_data(self, **kwargs):
        context = super().get_context_data(**kwargs)
        context["active"] = "predict"
        context.update(_form_context())
        return context


class ComparePageView(TemplateView):
    template_name = "pages/compare.html"

    def get_context_data(self, **kwargs):
        context = super().get_context_data(**kwargs)
        context["active"] = "compare"
        context["houses"] = ["A", "B", "C"]
        context.update(_form_context())
        return context
