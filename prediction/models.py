from django.db import models
from django.contrib.auth.models import User
import json


class PredictionHistory(models.Model):
    """Model to store prediction history"""
    user = models.ForeignKey(User, on_delete=models.CASCADE, null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    input_data = models.TextField()  # JSON string of input CSV data
    predictions = models.TextField()  # JSON string of predictions
    summary = models.TextField()  # JSON string of summary statistics
    
    class Meta:
        ordering = ['-created_at']
        verbose_name_plural = "Prediction Histories"
    
    def __str__(self):
        return f"Prediction {self.id} - {self.created_at.strftime('%Y-%m-%d %H:%M')}"
    
    def get_predictions(self):
        """Return predictions as Python object"""
        return json.loads(self.predictions)
    
    def get_summary(self):
        """Return summary as Python object"""
        return json.loads(self.summary)


class ModelTrainingLog(models.Model):
    """Model to store model training logs"""
    STATUS_CHOICES = [
        ('started', 'Started'),
        ('preprocessing', 'Preprocessing'),
        ('training', 'Training'),
        ('completed', 'Completed'),
        ('failed', 'Failed'),
    ]
    
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='started')
    started_at = models.DateTimeField(auto_now_add=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    progress = models.IntegerField(default=0)
    current_step = models.CharField(max_length=200, blank=True)
    results = models.TextField(blank=True)  # JSON string of training results
    error_message = models.TextField(blank=True)
    
    class Meta:
        ordering = ['-started_at']
    
    def __str__(self):
        return f"Training {self.id} - {self.status}"
    
    def get_results(self):
        """Return results as Python object"""
        if self.results:
            return json.loads(self.results)
        return None


class SoftwareModule(models.Model):
    """Model to store software module metrics"""
    module_id = models.CharField(max_length=100, unique=True)
    loc = models.IntegerField(help_text="Lines of Code")
    cyclomatic_complexity = models.IntegerField(help_text="Cyclomatic Complexity")
    num_functions = models.IntegerField(help_text="Number of Functions")
    halstead_volume = models.FloatField(help_text="Halstead Volume")
    maintainability_index = models.FloatField(help_text="Maintainability Index")
    has_defect = models.BooleanField(default=False, help_text="Actual defect status")
    created_at = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        ordering = ['module_id']
    
    def __str__(self):
        return self.module_id
    
    @property
    def complexity_per_function(self):
        """Calculate complexity per function"""
        return self.cyclomatic_complexity / self.num_functions if self.num_functions > 0 else 0
    
    @property
    def loc_per_function(self):
        """Calculate LOC per function"""
        return self.loc / self.num_functions if self.num_functions > 0 else 0
    
    @property
    def volume_per_loc(self):
        """Calculate volume per LOC"""
        return self.halstead_volume / self.loc if self.loc > 0 else 0
