from drf_spectacular.utils import extend_schema
from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import APIView

from .serializers import TrainingRunSerializer
from .services import latest_run, train_and_import


class ModelsView(APIView):
    """List every model from the latest training run with its metrics."""

    @extend_schema(responses=TrainingRunSerializer)
    def get(self, request):
        run = latest_run()
        if run is None:
            return Response(
                {"detail": "No training run found. Train a model first."},
                status=status.HTTP_404_NOT_FOUND,
            )
        return Response(TrainingRunSerializer(run).data)


class TrainView(APIView):
    """Retrain all models on the dataset and store the results (synchronous)."""

    @extend_schema(request=None, responses=TrainingRunSerializer)
    def post(self, request):
        run = train_and_import()
        return Response(
            TrainingRunSerializer(run).data, status=status.HTTP_201_CREATED
        )
