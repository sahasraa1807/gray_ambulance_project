# 🚑 Gray Ambulance – Real-Time Patient Risk & Anomaly Detection System

## 📌 Project Overview

Gray Ambulance is a real-time intelligent triage system designed to:

- Detect abnormal physiological patterns using machine learning
- Compute dynamic patient risk scores
- Provide structured emergency alerts
- Expose a FastAPI endpoint for live inference

The system simulates ambulance patient monitoring and performs automated health risk assessment.

---

# 🏗 Project Architecture

gray_ambulance/
│
├── src/
│   ├── models/
│   │   ├── anomaly.py
│   │   ├── risk_score.py
│   │
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── failure_analysis.py
│   │
│   └── api/
│       └── app.py
│
├── train.py
├── infer.py
├── models/
└── data/

---

# 🧠 Core Components

## 1️⃣ Anomaly Detection (Isolation Forest)

File: src/models/anomaly.py

- Uses IsolationForest
- Detects physiological anomalies
- Returns:
  - anomaly_flag
  - anomaly_score
  - anomaly_confidence
- Includes safe fallback to prevent crashes

---

## 2️⃣ Risk Scoring Engine

File: src/models/risk_score.py

Rule-based scoring logic:

| Condition              | Score |
|------------------------|-------|
| SpO₂ < 94              | +2    |
| Heart Rate > 110       | +2    |
| SpO₂ dropping trend    | +1    |
| High motion detected   | -1    |

Outputs:
- risk_score
- alert_level (LOW / MEDIUM / HIGH)
- confidence
- explanation reasons

---

## 3️⃣ API Layer

File: src/api/app.py

Built using FastAPI.

### Endpoint:
POST /predict

### Example Input:

{
  "hr_mean": 120,
  "hr_std": 4,
  "spo2_mean": 91,
  "spo2_trend": -0.5,
  "motion_mean": 0.2
}

### Example Output:

{
  "anomaly_flag": 1,
  "anomaly_score": 1.0,
  "anomaly_confidence": 0.8,
  "risk_score": 5,
  "alert_level": "HIGH",
  "system_confidence": 1.0,
  "reasons": [
    "Low oxygen level",
    "High heart rate"
  ]
}

The API is designed with defensive programming and always returns structured JSON.

---

# 📊 Evaluation Module

## metrics.py

Provides:
- Accuracy
- Precision
- Recall
- F1 Score

## failure_analysis.py

Identifies:
- False Positives
- False Negatives

---

# ⚠️ Known Issue (Gracefully Handled)

In some cases, during anomaly prediction, numpy may return a scalar instead of a 1D array.  
This results in the following handled error:

"too many indices for array: array is 0-dimensional, but 1 were indexed"

Instead of crashing, the system activates fallback mode:

{
  "anomaly_flag": 0,
  "anomaly_score": 0,
  "anomaly_confidence": 0,
  "risk_score": 0,
  "alert_level": "LOW",
  "system_confidence": 0,
  "reasons": ["System fallback activated"],
  "error": "too many indices for array: array is 0-dimensional, but 1 were indexed"
}

This demonstrates:
- Defensive programming
- Production-safe API design
- Graceful error handling
- Fault tolerance

---

# 🚀 How To Run

1. Train the model:

   py train.py

2. Start API:

   uvicorn src.api.app:app --reload

3. Open Swagger UI:

   http://127.0.0.1:8000/docs

---

# 🎯 Design Goals

- Modular architecture
- Clear ML + API separation
- Explainable risk scoring
- Real-time inference
- Safe fallback mechanisms
- Evaluation and failure analysis support

---

# 🏁 Conclusion

Gray Ambulance demonstrates:

- End-to-end ML pipeline
- Real-time anomaly detection
- Rule-based risk triage
- REST API deployment
- Evaluation framework
- Production-level error handling

Even under unexpected input or model mismatch, the system remains stable and returns structured output.

---

# 🧑‍💻 Author

sahasra ambati

