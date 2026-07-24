"""HTML page view for the training dashboard."""
from django.views.generic import TemplateView

from .services import latest_run


class TrainingPageView(TemplateView):
    template_name = "pages/training.html"

    def get_context_data(self, **kwargs):
        context = super().get_context_data(**kwargs)
        context["active"] = "training"
        run = latest_run()
        context["run"] = run
        context["results"] = list(run.results.all()) if run else []
        return context
