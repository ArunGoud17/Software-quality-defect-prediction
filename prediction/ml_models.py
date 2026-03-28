import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

import xgboost as xgb
import joblib
import json
import os
from django.conf import settings
from io import StringIO


class DefectPredictionModel:
    """
    Main class for defect prediction model operations.
    Trains on software_defect_dataset.csv and uses 5 base features
    + 3 engineered features:
        - Complexity_per_Function
        - LOC_per_Function
        - Volume_per_LOC
    """

    def __init__(self):
        # MODEL_STORAGE_PATH should be defined in Django settings
        # e.g. MODEL_STORAGE_PATH = BASE_DIR / "models"
        self.model_path = Path(settings.MODEL_STORAGE_PATH)

        # CSV dataset is expected in the same folder as models
        # i.e. <MODEL_STORAGE_PATH>/software_defect_dataset.csv
        self.dataset_path = self.model_path / "software_defect_dataset.csv"

        self.scaler = None
        self.rf_model = None
        self.gb_model = None
        self.xgb_model = None
        self.ensemble_model = None

        # Base + engineered features
        self.feature_names = [
            "LOC",
            "Cyclomatic_Complexity",
            "Num_Functions",
            "Halstead_Volume",
            "Maintainability_Index",
            "Complexity_per_Function",
            "LOC_per_Function",
            "Volume_per_LOC",
        ]

    # ------------------------------------------------------------------
    #   DATA LOADING & PREPROCESSING
    # ------------------------------------------------------------------

    def load_dataset(self):
        """
        Load the main training dataset from CSV.

        Expected columns in software_defect_dataset.csv:
            Module_ID,
            LOC,
            Cyclomatic_Complexity,
            Num_Functions,
            Halstead_Volume,
            Maintainability_Index,
            Defect
        """
        if not self.dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset not found at {self.dataset_path}. "
                f"Place software_defect_dataset.csv in {self.model_path}"
            )

        df = pd.read_csv(self.dataset_path)

        required_columns = [
            "LOC",
            "Cyclomatic_Complexity",
            "Num_Functions",
            "Halstead_Volume",
            "Maintainability_Index",
            "Defect",
        ]
        missing = [c for c in required_columns if c not in df.columns]
        if missing:
            raise ValueError(
                f"Dataset is missing required columns: {', '.join(missing)}"
            )

        # Clean / normalize target column
        df["Defect"] = df["Defect"].astype(int)

        # Drop rows with NaN in important columns (if any)
        df = df.dropna(subset=required_columns)

        return df

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply feature engineering based on Option A."""
        df = df.copy()

        # Avoid division-by-zero with replace(0, 1)
        safe_num_funcs = df["Num_Functions"].replace(0, 1)
        safe_loc = df["LOC"].replace(0, 1)

        df["Complexity_per_Function"] = df["Cyclomatic_Complexity"] / safe_num_funcs
        df["LOC_per_Function"] = df["LOC"] / safe_num_funcs
        df["Volume_per_LOC"] = df["Halstead_Volume"] / safe_loc

        return df

    def preprocess_data(self, df: pd.DataFrame):
        """
        Preprocess the dataframe for training:
        - Feature engineering
        - Separate X, y
        """
        df = self.engineer_features(df)

        X = df[self.feature_names]
        y = df["Defect"]
        return X, y

    # ------------------------------------------------------------------
    #   TRAINING
    # ------------------------------------------------------------------

    def train_models(self, progress_callback=None):
        """
        Train Random Forest, Gradient Boosting, XGBoost, and Ensemble
        on software_defect_dataset.csv.
        """
        try:
            if progress_callback:
                progress_callback(10, "Loading training dataset...")

            df = self.load_dataset()
            X, y = self.preprocess_data(df)

            if progress_callback:
                progress_callback(20, "Splitting data...")

            # Stratified split to preserve class balance
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=0.3,
                random_state=42,
                stratify=y,
            )

            if progress_callback:
                progress_callback(30, "Scaling features...")

            # Scale features
            self.scaler = StandardScaler()
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)

            # ------------------ Random Forest ------------------
            if progress_callback:
                progress_callback(40, "Training Random Forest...")

            self.rf_model = RandomForestClassifier(
                n_estimators=200,
                max_depth=None,
                min_samples_split=2,
                min_samples_leaf=1,
                random_state=42,
                class_weight="balanced",
            )
            self.rf_model.fit(X_train_scaled, y_train)

            # ---------------- Gradient Boosting ----------------
            if progress_callback:
                progress_callback(55, "Training Gradient Boosting...")

            self.gb_model = GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=3,
                random_state=42,
            )
            self.gb_model.fit(X_train_scaled, y_train)

            # --------------------- XGBoost ---------------------
            if progress_callback:
                progress_callback(70, "Training XGBoost...")

            self.xgb_model = xgb.XGBClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                eval_metric="logloss",
            )
            self.xgb_model.fit(X_train_scaled, y_train)

            # ----------------- Ensemble Model ------------------
            if progress_callback:
                progress_callback(85, "Creating ensemble model...")

            self.ensemble_model = VotingClassifier(
                estimators=[
                    ("rf", self.rf_model),
                    ("gb", self.gb_model),
                    ("xgb", self.xgb_model),
                ],
                voting="soft",
            )
            self.ensemble_model.fit(X_train_scaled, y_train)

            # ------------------ Evaluation ---------------------
            if progress_callback:
                progress_callback(95, "Evaluating models...")

            results = self.evaluate_models(X_test_scaled, y_test)

            # ------------------ Save models --------------------
            if progress_callback:
                progress_callback(100, "Saving models...")

            self.save_models()

            return results

        except Exception as e:
            raise Exception(f"Training failed: {str(e)}")

    def evaluate_models(self, X_test, y_test):
        """Evaluate all trained models and return metrics."""
        models = {
            "Random Forest": self.rf_model,
            "Gradient Boosting": self.gb_model,
            "XGBoost": self.xgb_model,
            "Ensemble": self.ensemble_model,
        }

        results = {}

        for name, model in models.items():
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]

            report = classification_report(y_test, y_pred, output_dict=True)
            cm = confusion_matrix(y_test, y_pred)
            auc_score = roc_auc_score(y_test, y_pred_proba)

            results[name] = {
                "auc": float(auc_score),
                "precision": float(report["weighted avg"]["precision"]),
                "recall": float(report["weighted avg"]["recall"]),
                "f1": float(report["weighted avg"]["f1-score"]),
                "accuracy": float(report["accuracy"]),
                "confusion_matrix": cm.tolist(),
            }

        return results

    # ------------------------------------------------------------------
    #   SAVE / LOAD
    # ------------------------------------------------------------------

    def save_models(self):
        """Save trained models, scaler, and feature names to disk."""
        self.model_path.mkdir(parents=True, exist_ok=True)

        joblib.dump(self.scaler, self.model_path / "scaler.pkl")
        joblib.dump(self.rf_model, self.model_path / "random_forest.pkl")
        joblib.dump(self.gb_model, self.model_path / "gradient_boosting.pkl")
        joblib.dump(self.xgb_model, self.model_path / "xgboost.pkl")
        joblib.dump(self.ensemble_model, self.model_path / "ensemble.pkl")

        with open(self.model_path / "feature_names.json", "w") as f:
            json.dump(self.feature_names, f)

    def load_models(self):
        """Load scaler and ensemble model (used for prediction)."""
        try:
            self.scaler = joblib.load(self.model_path / "scaler.pkl")
            self.ensemble_model = joblib.load(self.model_path / "ensemble.pkl")

            with open(self.model_path / "feature_names.json", "r") as f:
                self.feature_names = json.load(f)

            return True
        except FileNotFoundError:
            return False

    # ------------------------------------------------------------------
    #   PREDICTION
    # ------------------------------------------------------------------

    def predict(self, csv_data: str):
        """
        Make predictions on new CSV data (string).
        Required columns in input CSV:
            LOC,
            Cyclomatic_Complexity,
            Num_Functions,
            Halstead_Volume,
            Maintainability_Index
        """
        if not self.load_models():
            raise Exception("Models not found. Please train the models first.")

        try:
            df = pd.read_csv(StringIO(csv_data))

            required_columns = [
                "LOC",
                "Cyclomatic_Complexity",
                "Num_Functions",
                "Halstead_Volume",
                "Maintainability_Index",
            ]
            missing_columns = [c for c in required_columns if c not in df.columns]
            if missing_columns:
                raise Exception(
                    f"Missing required columns in input CSV: {', '.join(missing_columns)}"
                )

            # Feature engineering
            df = self.engineer_features(df)

            # Select features
            X = df[self.feature_names]

            # Scale
            X_scaled = self.scaler.transform(X)

            # Predict using ensemble
            predictions = self.ensemble_model.predict(X_scaled)
            probabilities = self.ensemble_model.predict_proba(X_scaled)

            # Build response
            results = []
            for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
                module_id = df.iloc[i].get("Module_ID", f"Module_{i+1}")
                prob_defect = float(prob[1])

                if prob_defect > 0.7:
                    risk_level = "High"
                elif prob_defect > 0.3:
                    risk_level = "Medium"
                else:
                    risk_level = "Low"

                results.append(
                    {
                        "module_id": module_id,
                        "prediction": int(pred),
                        "probability_no_defect": float(prob[0]),
                        "probability_defect": prob_defect,
                        "risk_level": risk_level,
                    }
                )

            summary = {
                "total_modules": len(results),
                "predicted_defects": int(sum(r["prediction"] for r in results)),
                "high_risk_modules": int(
                    sum(1 for r in results if r["risk_level"] == "High")
                ),
            }

            return {
                "success": True,
                "predictions": results,
                "summary": summary,
            }

        except Exception as e:
            raise Exception(f"Prediction failed: {str(e)}")
