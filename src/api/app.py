from fastapi import FastAPI
import pandas as pd

from src.models.anomaly import AnomalyModel
from src.models.risk_score import compute_risk

app = FastAPI()

model = AnomalyModel()

try:
    model.load()
except Exception:
    pass


@app.post("/predict")
def predict(data: dict):

    try:
        df = pd.DataFrame([data])

        flags, scores, conf = model.predict(df)

        risk_output = compute_risk(df.iloc[0])

        return {
            "anomaly_flag": int(flags[0]),
            "anomaly_score": float(scores[0]),
            "anomaly_confidence": float(conf[0]),
            "risk_score": risk_output["risk_score"],
            "alert_level": risk_output["alert_level"],
            "system_confidence": risk_output["confidence"],
            "reasons": risk_output["reasons"]
        }

    except Exception as e:
        return {
            "anomaly_flag": 0,
            "anomaly_score": 0.0,
            "anomaly_confidence": 0.0,
            "risk_score": 0,
            "alert_level": "LOW",
            "system_confidence": 0.0,
            "reasons": ["System fallback activated"],
            "error": str(e)
        }
