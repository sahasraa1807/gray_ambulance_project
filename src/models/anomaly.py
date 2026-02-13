import os
import joblib
import numpy as np
from sklearn.ensemble import IsolationForest


MODEL_PATH = "models/anomaly.pkl"


class AnomalyModel:

    def __init__(self):
        self.model = IsolationForest(
            contamination=0.05,
            random_state=42
        )
        self.loaded = False

    # --------------------------
    # Training
    # --------------------------
    def train(self, df):

        X = df[[
            "hr_mean",
            "hr_std",
            "spo2_mean",
            "spo2_trend",
            "motion_mean"
        ]]

        self.model.fit(X)

    # --------------------------
    # Prediction
    # --------------------------
    def predict(self, df):

        try:
            X = df[[
                "hr_mean",
                "hr_std",
                "spo2_mean",
                "spo2_trend",
                "motion_mean"
            ]]

            raw_pred = self.model.predict(X)

            # Simple binary anomaly
            anomaly_flag = np.where(raw_pred == -1, 1, 0)

            # Simple confidence
            confidence = np.where(anomaly_flag == 1, 0.8, 0.6)

            # Simple score
            anomaly_score = anomaly_flag.astype(float)

            return anomaly_flag, anomaly_score, confidence

        except Exception:
            # FAIL SAFE
            n = len(df)
            return np.zeros(n), np.zeros(n), np.zeros(n)

    # --------------------------
    # Save / Load
    # --------------------------
    def save(self, path=MODEL_PATH):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.model, path)

    def load(self, path=MODEL_PATH):
        if os.path.exists(path):
            self.model = joblib.load(path)
            self.loaded = True
