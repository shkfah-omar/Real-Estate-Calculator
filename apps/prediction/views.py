from drf_spectacular.utils import extend_schema
from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import APIView

from .serializers import PredictionRequestSerializer, PredictionResponseSerializer
from .services import ModelNotTrained, predict_price


class PredictView(APIView):
    """Predict a house sale price from the nine house features."""

    @extend_schema(
        request=PredictionRequestSerializer,
        responses=PredictionResponseSerializer,
    )
    def post(self, request):
        serializer = PredictionRequestSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        try:
            result = predict_price(serializer.validated_data)
        except ModelNotTrained as exc:
            return Response(
                {"detail": str(exc)},
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        return Response(result)
