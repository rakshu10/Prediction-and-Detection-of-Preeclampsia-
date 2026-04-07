import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


class ClinicalPreeclampsiaSystem:

    def __init__(self):
        self.model_path = "assets/models/"
        self.detection_model = None
        self.prediction_model = None
        self.scaler = None

        # ✅ DEFINE FEATURES ONLY ONCE
        self.clinical_features = [
            "age",
            "bmi",
            "systolic_bp",
            "diastolic_bp",
            "mean_uta_pi",
            "gravidity"
        ]

    # ----------------------------------------------------
    # LOAD MODELS
    # ----------------------------------------------------
    def load_models(self):
        self.detection_model = joblib.load(
            os.path.join(self.model_path, "preeclampsia_detection_model.pkl")
        )
        self.prediction_model = joblib.load(
            os.path.join(self.model_path, "preeclampsia_prediction_model.pkl")
        )
        self.scaler = joblib.load(
            os.path.join(self.model_path, "clinical_scaler.pkl")
        )

    # ----------------------------------------------------
    # SINGLE PATIENT ANALYSIS
    # ----------------------------------------------------
    def analyze_single_patient(self, patient_data):

        if self.detection_model is None or self.prediction_model is None:
            raise Exception("Models not loaded. Call load_models() first.")

        features = np.array([[
            patient_data["age"],
            patient_data["bmi"],
            patient_data["systolic_bp"],
            patient_data["diastolic_bp"],
            patient_data["mean_uta_pi"],
            patient_data["gravidity"]
        ]])

        features_scaled = self.scaler.transform(features)

        # ---- Detection Model ----
        detection_pred = self.detection_model.predict(features_scaled)[0]
        detection_probs = self.detection_model.predict_proba(features_scaled)[0]

        prob_no = detection_probs[0]   # Probability of class 0
        prob_yes = detection_probs[1]  # Probability of class 1

        # Confidence should match predicted class
        detection_confidence = prob_yes if detection_pred == 1 else prob_no

        # ---- Risk Prediction Model ----
        risk_prob = self.prediction_model.predict_proba(features_scaled)[0][1]

        return {
            "diagnosis": self._get_clinical_diagnosis(detection_pred, detection_confidence),
            "preeclampsia_detected": bool(detection_pred),
            "detection_confidence": float(detection_confidence),
            "risk_probability": float(risk_prob),
            "risk_level": self._get_risk_stratification(risk_prob),
            "certainty_level": "High" if detection_confidence > 0.8 else "Moderate",
            "feature_importance": self.get_feature_importance()
        }
    
    # ----------------------------------------------------
    # FEATURE IMPORTANCE
    # ----------------------------------------------------
    def get_feature_importance(self):
        if hasattr(self.detection_model, "feature_importances_"):
            importance = self.detection_model.feature_importances_
            return dict(zip(self.clinical_features, importance))
        return None

    # ----------------------------------------------------
    # DIAGNOSIS LOGIC
    # ----------------------------------------------------
    def _get_clinical_diagnosis(self, prediction, confidence):
        if prediction == 1:
            if confidence >= 0.8:
                return "Preeclampsia Confirmed"
            elif confidence >= 0.6:
                return "Preeclampsia Likely"
            else:
                return "Suspected Preeclampsia"
        else:
            return "No Preeclampsia"

    # ----------------------------------------------------
    # RISK LOGIC
    # ----------------------------------------------------
    def _get_risk_stratification(self, risk_prob):
        if risk_prob >= 0.7:
            return "High Risk"
        elif risk_prob >= 0.4:
            return "Moderate Risk"
        elif risk_prob >= 0.2:
            return "Low Risk"
        else:
            return "Minimal Risk"