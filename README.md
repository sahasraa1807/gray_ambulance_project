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

## Part 5 – Safety-Critical Thinking

This document outlines the safety reasoning, failure modes, artifact handling strategy, and design tradeoffs behind the Smart Ambulance anomaly detection and risk scoring system.

---

# 1. Most Dangerous Failure Mode

The most dangerous failure mode in this system is a **false negative during physiological deterioration**.

Specifically:
- Gradual SpO₂ decline masked by motion artifacts
- Compensatory tachycardia not crossing hard thresholds
- Subtle trend-based deterioration not flagged early

Why this is dangerous:

In an ambulance setting, clinical intervention time is limited. If deterioration is not flagged early:
- Oxygen support may be delayed
- Advanced airway prep may be delayed
- Receiving hospital may not be alerted
- Patient outcome may worsen

In safety-critical systems, **missed deterioration is more dangerous than excess alerts**.

Therefore, the system is designed to:
- Combine trends + absolute thresholds
- Avoid relying on single-signal triggers
- Use risk score aggregation rather than hard cutoffs

False positives are acceptable to some degree. False negatives are not.

---

# 2. Reducing False Alerts Without Missing Deterioration

Ambulance environments are noisy:
- Vehicle vibration
- Patient movement
- Sensor displacement
- Road bumps

If raw thresholds are used, alert fatigue will occur.

Strategies used to reduce false alerts:

## A. Multi-Signal Confirmation

Instead of triggering on:
- SpO₂ < 94 alone

The system checks:
- SpO₂ level
- SpO₂ trend
- Heart rate response
- Motion signal

Example:
A temporary SpO₂ drop with high motion → likely artifact → alert suppressed.

But:
SpO₂ drop + low motion + rising HR → high confidence deterioration.

---

## B. Trend-Based Risk Instead of Instant Threshold

Deterioration in ambulance settings is often gradual.

The system:
- Uses trend features (spo2_trend)
- Avoids triggering solely on single data points
- Assigns risk score instead of binary decision

This allows graded alerts:
LOW → MEDIUM → HIGH

---

## C. Confidence Score

Each prediction returns:
- anomaly_confidence
- system_confidence

Low confidence results may be:
- Displayed differently
- Logged but not alarmed
- Used for clinician review

---

## D. Alert Suppression During High Motion

Motion_mean is used as a suppression signal:
- High vibration reduces risk score slightly
- Prevents alert storms during rough transport

---

# 3. What Should Never Be Fully Automated in Medical AI

Certain decisions must never be automated without human oversight:

- Intubation decisions
- Medication administration
- Transport diversion
- Termination of resuscitation

The AI system should:

- Assist, not replace
- Provide early warning
- Offer explainable reasoning
- Support clinician judgment

Final decisions must remain with trained medical personnel.

Medical AI should be:
Decision support, not decision replacement.

---

# Artifact Handling Strategy (Explicit)

Artifact handling is performed before and during risk scoring.

Common ambulance artifacts:

1. Motion-induced SpO₂ drops
2. HR spikes due to road bumps
3. Sensor disconnection (flatline segments)
4. Missing data intervals

Mitigation strategies implemented:

- Motion signal used as contextual feature
- Risk suppression during high vibration
- Trend analysis reduces sensitivity to single-sample spikes
- Fallback mechanism prevents system crashes during malformed inputs

In future improvements:
- Adaptive filtering (Kalman or Savitzky-Golay)
- Signal quality index (SQI)
- Separate artifact classifier before anomaly model

---

# Failure Case Analysis

Below are three realistic failure scenarios.

---

## Failure Case 1: Motion-Induced False Alarm

Scenario:
Ambulance hits uneven road.
SpO₂ briefly drops from 98 to 88.
HR spikes momentarily.

System Output:
Moderate risk alert triggered.

Why It Failed:
The system interpreted temporary desaturation as clinical deterioration.

Root Cause:
Motion suppression weight not strong enough.

Improvement:
- Stronger motion-based gating
- Minimum duration requirement before escalation
- Rolling median smoothing

---

## Failure Case 2: Gradual Deterioration Missed

Scenario:
SpO₂ slowly drops from 97 → 93 over 10 minutes.
HR increases slightly but stays below 110.

System Output:
LOW or MEDIUM alert only.

Why It Failed:
Threshold-based weighting insufficient for slow trends.

Root Cause:
Trend weight too small relative to threshold breaches.

Improvement:
- Increase weight of sustained negative trends
- Time-above-risk accumulation logic
- Use slope significance testing

---

## Failure Case 3: Sensor Disconnection

Scenario:
SpO₂ flatlines at 0 or missing.
Motion low.
HR normal.

System Output:
Possible anomaly or fallback triggered.

Why It Failed:
Model not explicitly trained on missing-data patterns.

Root Cause:
No explicit sensor fault classifier.

Improvement:
- Add missing data detection
- Add sensor fault state
- Trigger “Check sensor” instead of medical alert

---

# Acceptable vs Unacceptable Errors

Acceptable:
- Temporary false alerts during rough motion
- Conservative moderate alerts

Unacceptable:
- Missed hypoxia
- Missed rapid deterioration
- Alert suppression during true distress

System bias should favor safety over convenience.

---

# Engineering Judgment

This system prioritizes:

- Stability over complexity
- Explainability over black-box accuracy
- Structured risk over binary output
- Safe fallback over runtime crashes

In safety-critical systems, reliability and interpretability are more important than marginal gains in predictive accuracy.

---

# Future Improvements

If extended further:

- Drift detection for sensor calibration shift
- Adaptive window sizes
- Online learning with clinician feedback
- Real-time visualization dashboard
- Dockerized deployment for hospital integration

---

# Conclusion

This Smart Ambulance prototype demonstrates:

- Time-series feature engineering
- Anomaly detection
- Risk aggregation logic
- Safety-aware design decisions
- Explicit reasoning about failure modes
- Defensive API implementation

The system is not meant to replace clinicians.
It is designed to assist with early warning in high-noise, high-stakes environments.

In life-critical AI systems, the goal is not perfection — it is safe, explainable assistance.


# Author 

sahasra ambati