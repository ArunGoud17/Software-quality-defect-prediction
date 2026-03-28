from django.contrib import admin
from .models import PredictionHistory, ModelTrainingLog, SoftwareModule


@admin.register(PredictionHistory)
class PredictionHistoryAdmin(admin.ModelAdmin):
    list_display = ['id', 'user', 'created_at', 'get_module_count']
    list_filter = ['created_at']
    readonly_fields = ['created_at']
    
    def get_module_count(self, obj):
        try:
            predictions = obj.get_predictions()
            return len(predictions)
        except:
            return 0
    get_module_count.short_description = 'Module Count'


@admin.register(ModelTrainingLog)
class ModelTrainingLogAdmin(admin.ModelAdmin):
    list_display = ['id', 'status', 'started_at', 'completed_at', 'progress']
    list_filter = ['status', 'started_at']
    readonly_fields = ['started_at', 'completed_at']


@admin.register(SoftwareModule)
class SoftwareModuleAdmin(admin.ModelAdmin):
    list_display = ['module_id', 'loc', 'cyclomatic_complexity', 'num_functions', 'has_defect', 'created_at']
    list_filter = ['has_defect', 'created_at']
    search_fields = ['module_id']
    readonly_fields = ['created_at']
