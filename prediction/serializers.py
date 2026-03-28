from rest_framework import serializers
from .models import PredictionHistory, ModelTrainingLog, SoftwareModule


class PredictionHistorySerializer(serializers.ModelSerializer):
    predictions = serializers.SerializerMethodField()
    summary = serializers.SerializerMethodField()
    
    class Meta:
        model = PredictionHistory
        fields = ['id', 'created_at', 'predictions', 'summary']
    
    def get_predictions(self, obj):
        return obj.get_predictions()
    
    def get_summary(self, obj):
        return obj.get_summary()


class ModelTrainingLogSerializer(serializers.ModelSerializer):
    results = serializers.SerializerMethodField()
    
    class Meta:
        model = ModelTrainingLog
        fields = ['id', 'status', 'started_at', 'completed_at', 'progress', 'current_step', 'results', 'error_message']
    
    def get_results(self, obj):
        return obj.get_results()


class SoftwareModuleSerializer(serializers.ModelSerializer):
    complexity_per_function = serializers.ReadOnlyField()
    loc_per_function = serializers.ReadOnlyField()
    volume_per_loc = serializers.ReadOnlyField()
    
    class Meta:
        model = SoftwareModule
        fields = '__all__'


class PredictionRequestSerializer(serializers.Serializer):
    csv_data = serializers.CharField()
    
    def validate_csv_data(self, value):
        if not value.strip():
            raise serializers.ValidationError("CSV data cannot be empty")
        return value
