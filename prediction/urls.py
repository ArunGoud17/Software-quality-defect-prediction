from django.urls import path, include
from django.contrib.auth import views as auth_views
from rest_framework.routers import DefaultRouter
from . import views

# Create router for ViewSets
router = DefaultRouter()
router.register(r'history', views.PredictionHistoryViewSet)
router.register(r'modules', views.SoftwareModuleViewSet)

urlpatterns = [
    # Main dashboard - protected
    path('', views.index, name='index'),
    
    # Login/Logout URLs
    path('login/', auth_views.LoginView.as_view(template_name='registration/login.html'), name='login'),
    path('logout/', auth_views.LogoutView.as_view(next_page='login'), name='logout'),
    
    # API endpoints
    path('api/predict/', views.PredictionAPIView.as_view(), name='api_predict'),
    path('api/train/', views.ModelTrainingAPIView.as_view(), name='api_train'),
    path('api/evaluation/', views.model_evaluation, name='api_evaluation'),
    path('api/stats/', views.dashboard_stats, name='api_stats'),
    
    # ViewSet routes
    path('api/', include(router.urls)),
]
