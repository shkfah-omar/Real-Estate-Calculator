"""HTML page views for the analytics section (server-rendered, read-only)."""
from django.views.generic import TemplateView

from . import services


class DashboardView(TemplateView):
    template_name = "pages/dashboard.html"

    def get_context_data(self, **kwargs):
        context = super().get_context_data(**kwargs)
        context["active"] = "dashboard"
        context["stats"] = services.statistics()
        context["comparison"] = services.model_comparison()
        return context


class ModelComparisonPageView(TemplateView):
    template_name = "pages/model_comparison.html"

    def get_context_data(self, **kwargs):
        context = super().get_context_data(**kwargs)
        context["active"] = "models"
        context["comparison"] = services.model_comparison()
        return context


class FeatureImportancePageView(TemplateView):
    template_name = "pages/feature_importance.html"

    def get_context_data(self, **kwargs):
        context = super().get_context_data(**kwargs)
        context["active"] = "importance"
        context["importance"] = services.feature_importance()
        return context


class EdaPageView(TemplateView):
    template_name = "pages/eda.html"

    def get_context_data(self, **kwargs):
        context = super().get_context_data(**kwargs)
        context["active"] = "eda"
        context["figures"] = services.eda_figures()["figures"]
        return context


class AboutView(TemplateView):
    template_name = "pages/about.html"

    def get_context_data(self, **kwargs):
        context = super().get_context_data(**kwargs)
        context["active"] = "about"
        return context
