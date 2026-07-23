from drf_spectacular.types import OpenApiTypes
from drf_spectacular.utils import extend_schema
from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import APIView

from . import services

_NO_RUN = {"detail": "No training run found. Train a model first."}


class ModelComparisonView(APIView):
    """Per-model metrics for the latest run, plus chart-ready arrays."""

    @extend_schema(responses=OpenApiTypes.OBJECT)
    def get(self, request):
        data = services.model_comparison()
        if data is None:
            return Response(_NO_RUN, status=status.HTTP_404_NOT_FOUND)
        return Response(data)


class FeatureImportanceView(APIView):
    """Ranked feature importance for the best model of the latest run."""

    @extend_schema(responses=OpenApiTypes.OBJECT)
    def get(self, request):
        data = services.feature_importance()
        if data is None:
            return Response(_NO_RUN, status=status.HTTP_404_NOT_FOUND)
        return Response(data)


class StatisticsView(APIView):
    """Dataset and best-model statistics for the dashboard and forms."""

    @extend_schema(responses=OpenApiTypes.OBJECT)
    def get(self, request):
        data = services.statistics()
        if data is None:
            return Response(_NO_RUN, status=status.HTTP_404_NOT_FOUND)
        return Response(data)


class EdaView(APIView):
    """Catalogue of generated EDA figures."""

    @extend_schema(responses=OpenApiTypes.OBJECT)
    def get(self, request):
        return Response(services.eda_figures())
