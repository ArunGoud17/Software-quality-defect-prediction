from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.utils.decorators import method_decorator
from django.views import View
from django.contrib.auth.decorators import login_required
from rest_framework import viewsets, status
from rest_framework.decorators import api_view, action
from rest_framework.response import Response
from rest_framework.views import APIView
import json
import threading
from datetime import datetime

from .models import PredictionHistory, ModelTrainingLog, SoftwareModule
from .serializers import (
    PredictionHistorySerializer, 
    ModelTrainingLogSerializer, 
    SoftwareModuleSerializer,
    PredictionRequestSerializer
)
from .ml_models import DefectPredictionModel


@login_required
def index(request):
    """Main dashboard view"""
    return render(request, 'prediction/index.html')


class PredictionAPIView(APIView):
    """API view for making predictions"""
    
    def post(self, request):
        serializer = PredictionRequestSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)
        
        try:
            csv_data = serializer.validated_data['csv_data']
            
            # Initialize model and make prediction
            model = DefectPredictionModel()
            result = model.predict(csv_data)
            
            # Save prediction history
            prediction_history = PredictionHistory.objects.create(
                user=request.user if request.user.is_authenticated else None,
                input_data=csv_data,
                predictions=json.dumps(result['predictions']),
                summary=json.dumps(result['summary'])
            )
            
            return Response(result, status=status.HTTP_200_OK)
            
        except Exception as e:
            return Response(
                {'error': str(e)}, 
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )


class ModelTrainingAPIView(APIView):
    """API view for model training"""
    
    def post(self, request):
        """Start model training"""
        try:
            # Create training log
            training_log = ModelTrainingLog.objects.create(
                status='started',
                current_step='Initializing training...'
            )
            
            # Start training in background thread
            thread = threading.Thread(
                target=self._train_models_background,
                args=(training_log.id,)
            )
            thread.daemon = True
            thread.start()
            
            return Response({
                'training_id': training_log.id,
                'status': 'started',
                'message': 'Model training started successfully'
            }, status=status.HTTP_200_OK)
            
        except Exception as e:
            return Response(
                {'error': str(e)}, 
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )
    
    def get(self, request):
        """Get training status"""
        training_id = request.query_params.get('training_id')
        
        if training_id:
            try:
                training_log = ModelTrainingLog.objects.get(id=training_id)
                serializer = ModelTrainingLogSerializer(training_log)
                return Response(serializer.data, status=status.HTTP_200_OK)
            except ModelTrainingLog.DoesNotExist:
                return Response(
                    {'error': 'Training log not found'}, 
                    status=status.HTTP_404_NOT_FOUND
                )
        else:
            # Return latest training logs
            logs = ModelTrainingLog.objects.all()[:10]
            serializer = ModelTrainingLogSerializer(logs, many=True)
            return Response(serializer.data, status=status.HTTP_200_OK)
    
    def _train_models_background(self, training_log_id):
        """Background task for model training"""
        try:
            training_log = ModelTrainingLog.objects.get(id=training_log_id)
            
            def progress_callback(progress, step):
                training_log.progress = progress
                training_log.current_step = step
                training_log.save()
            
            # Initialize model and start training
            model = DefectPredictionModel()
            results = model.train_models(progress_callback=progress_callback)
            
            # Update training log with results
            training_log.status = 'completed'
            training_log.completed_at = datetime.now()
            training_log.progress = 100
            training_log.current_step = 'Training completed successfully!'
            training_log.results = json.dumps(results)
            training_log.save()
            
        except Exception as e:
            # Update training log with error
            training_log.status = 'failed'
            training_log.error_message = str(e)
            training_log.save()


class PredictionHistoryViewSet(viewsets.ReadOnlyModelViewSet):
    """ViewSet for prediction history"""
    queryset = PredictionHistory.objects.all()
    serializer_class = PredictionHistorySerializer
    
    def get_queryset(self):
        queryset = super().get_queryset()
        if self.request.user.is_authenticated:
            queryset = queryset.filter(user=self.request.user)
        return queryset


class SoftwareModuleViewSet(viewsets.ModelViewSet):
    """ViewSet for software modules"""
    queryset = SoftwareModule.objects.all()
    serializer_class = SoftwareModuleSerializer
    
    @action(detail=False, methods=['post'])
    def bulk_create(self, request):
        """Bulk create software modules from CSV"""
        try:
            csv_data = request.data.get('csv_data', '')
            if not csv_data:
                return Response(
                    {'error': 'CSV data is required'}, 
                    status=status.HTTP_400_BAD_REQUEST
                )
            
            # Parse CSV and create modules
            import pandas as pd
            from io import StringIO
            
            df = pd.read_csv(StringIO(csv_data))
            created_modules = []
            
            for _, row in df.iterrows():
                module, created = SoftwareModule.objects.get_or_create(
                    module_id=row.get('Module_ID', f'Module_{len(created_modules)+1}'),
                    defaults={
                        'loc': int(row['LOC']),
                        'cyclomatic_complexity': int(row['Cyclomatic_Complexity']),
                        'num_functions': int(row['Num_Functions']),
                        'halstead_volume': float(row['Halstead_Volume']),
                        'maintainability_index': float(row['Maintainability_Index']),
                        'has_defect': bool(row.get('Defect', 0)) if 'Defect' in row else False
                    }
                )
                if created:
                    created_modules.append(module)
            
            serializer = self.get_serializer(created_modules, many=True)
            return Response({
                'created_count': len(created_modules),
                'modules': serializer.data
            }, status=status.HTTP_201_CREATED)
            
        except Exception as e:
            return Response(
                {'error': str(e)}, 
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )


@api_view(['GET'])
def model_evaluation(request):
    """Get model evaluation metrics"""
    try:
        # Get latest training results
        latest_training = ModelTrainingLog.objects.filter(
            status='completed'
        ).order_by('-completed_at').first()
        
        if not latest_training:
            return Response(
                {'error': 'No completed training found'}, 
                status=status.HTTP_404_NOT_FOUND
            )
        
        results = latest_training.get_results()
        return Response(results, status=status.HTTP_200_OK)
        
    except Exception as e:
        return Response(
            {'error': str(e)}, 
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )


@api_view(['GET'])
def dashboard_stats(request):
    """Get dashboard statistics"""
    try:
        stats = {
            'total_predictions': PredictionHistory.objects.count(),
            'total_modules': SoftwareModule.objects.count(),
            'defective_modules': SoftwareModule.objects.filter(has_defect=True).count(),
            'recent_predictions': PredictionHistory.objects.count(),
            'model_trained': ModelTrainingLog.objects.filter(status='completed').exists()
        }
        
        return Response(stats, status=status.HTTP_200_OK)
        
    except Exception as e:
        return Response(
            {'error': str(e)}, 
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )
