from rest_framework import serializers


class PredictionRequestSerializer(serializers.Serializer):
    """Validates the nine house features collected by the prediction form."""

    overall_quality = serializers.IntegerField(min_value=1, max_value=10)
    living_area = serializers.FloatField(min_value=100, max_value=15000)
    bedrooms = serializers.IntegerField(min_value=0, max_value=20)
    bathrooms = serializers.FloatField(min_value=0, max_value=15)
    lot_size = serializers.FloatField(min_value=100, max_value=250000)
    garage_spaces = serializers.IntegerField(min_value=0, max_value=10)
    year_built = serializers.IntegerField(min_value=1800, max_value=2026)
    neighborhood = serializers.CharField(max_length=50)
    house_style = serializers.CharField(max_length=50)


class ConfidenceSerializer(serializers.Serializer):
    rmse = serializers.FloatField()
    r2 = serializers.FloatField()
    lower = serializers.FloatField()
    upper = serializers.FloatField()
    message = serializers.CharField()


class PredictionResponseSerializer(serializers.Serializer):
    predicted_price = serializers.FloatField()
    model_used = serializers.CharField()
    confidence = ConfidenceSerializer()
