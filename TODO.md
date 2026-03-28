# Software Defect Prediction Using an Intelligent Ensemble-Based Model

## Project Overview

This is a **Django-based web application** that uses **Machine Learning** to predict software defects by analyzing code metrics.

---

## What Problem Does It Solve?

When software is developed, developers want to know which parts of their code are likely to have bugs/defects. Instead of manually reviewing every module, this system uses **historical data** to automatically predict which modules are at high risk of having defects.

---

## Architecture

### 1. **Backend (Django)**
- **Framework**: Django 4.2.7
- **Database**: SQLite (db.sqlite3)
- **Authentication**: Built-in Django auth (login/logout)

### 2. **Machine Learning Models**
The system uses an **Ensemble approach** combining three powerful ML algorithms:

| Model | Description |
|-------|-------------|
| **Random Forest** | 200 decision trees, handles class imbalance |
| **Gradient Boosting** | Sequential learning, 200 estimators |
| **XGBoost** | Fast gradient boosting with regularization |
| **Ensemble (Voting Classifier)** | Combines all three using "soft voting" |

### 3. **Input Features (8 Software Metrics)**

| Feature | Description |
|---------|-------------|
| LOC | Lines of Code |
| Cyclomatic Complexity | Measures code complexity |
| Num_Functions | Number of functions in the module |
| Halstead Volume | Software science metric |
| Maintainability Index | How maintainable the code is |
| **Complexity_per_Function** | Engineered feature |
| **LOC_per_Function** | Engineered feature |
| **Volume_per_LOC** | Engineered feature |

---

## How It Works

### Step 1: Training
```
Dataset (CSV) → Feature Engineering → Train Models → Save Models
```
The system trains on historical data where each module is labeled as "Defective" or "Not Defective".

### Step 2: Prediction
```
New Module Data → Feature Engineering → Ensemble Model → Risk Assessment
```
The system predicts whether a new module has defects and assigns a risk level:
- **High Risk**: >70% probability of defect
- **Medium Risk**: 30-70% probability
- **Low Risk**: <30% probability

---

## User Interface (Frontend)

The application has a **Bootstrap-based dashboard** with 5 main sections:

1. **Dashboard** - Shows statistics (total predictions, modules, defective modules, model status)
2. **Predict Defects** - Upload CSV with software metrics to get predictions
3. **Train Models** - Retrain the ML models on new data
4. **Model Evaluation** - View performance metrics (AUC, Accuracy, Precision, Recall)
5. **Prediction History** - View past predictions

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/predict/` | POST | Make predictions |
| `/api/train/` | POST | Start model training |
| `/api/evaluation/` | GET | Get model metrics |
| `/api/stats/` | GET | Dashboard statistics |
| `/api/history/` | GET | Prediction history |

---

## Project Structure

```
├── defect_prediction/     # Django project settings
├── prediction/            # Main application
│   ├── models.py          # Database models (PredictionHistory, ModelTrainingLog, SoftwareModule)
│   ├── views.py           # API views
│   ├── urls.py            # URL routing
│   ├── ml_models.py       # ML model logic
│   └── serializers.py     # REST framework serializers
├── models/                # Trained ML models (.pkl files)
├── templates/             # HTML templates (base.html, index.html, login.html)
├── db.sqlite3             # Database
├── requirements.txt       # Python dependencies
└── manage.py              # Django management script
```

---

## Dependencies

- **Django** - Web framework
- **Django REST Framework** - API development
- **pandas, numpy** - Data manipulation
- **scikit-learn** - ML algorithms
- **xgboost** - XGBoost classifier
- **joblib** - Model serialization

---

## How to Run

1. Install dependencies: `pip install -r requirements.txt`
2. Run migrations: `python manage.py migrate`
3. Create superuser: `python manage.py createsuperuser`
4. Run server: `python manage.py runserver`
5. Open browser: `http://localhost:8000`

---

## Key Files Description

### defect_prediction/settings.py
- Django configuration
- Database settings (SQLite)
- REST Framework settings
- CORS settings for cross-origin requests
- Model storage path configuration

### prediction/models.py
- **PredictionHistory**: Stores past predictions with input data and results
- **ModelTrainingLog**: Tracks model training progress and results
- **SoftwareModule**: Stores software module metrics

### prediction/views.py
- Main API views for prediction, training, evaluation
- Dashboard statistics endpoint
- Prediction history viewset

### prediction/ml_models.py
- **DefectPredictionModel** class with methods:
  - `load_dataset()`: Load training data
  - `engineer_features()`: Create derived features
  - `train_models()`: Train all ML models
  - `predict()`: Make predictions on new data
  - `save_models()` / `load_models()`: Model serialization

### prediction/urls.py
- Routes for all API endpoints
- Login/logout views
- Dashboard view

### templates/prediction/index.html
- Main dashboard with 5 sections
- AJAX calls to API endpoints
- Dynamic UI for predictions and training

---

This project demonstrates a complete **MLOps pipeline** - from data preprocessing, model training, evaluation, to deployment as a web service with a user-friendly interface.
