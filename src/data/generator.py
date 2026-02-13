import numpy as np
import pandas as pd

def generate_patient_data(minutes=30, seed=42):
    np.random.seed(seed)

    n = minutes * 60   # 1 sample per second

    time_index = pd.date_range(
        start="2024-01-01",
        periods=n,
        freq="s"
    )

    # ---- BASELINES ----
    hr = np.random.normal(82, 3, n)          # heart rate
    spo2 = np.random.normal(97, 0.5, n)      # oxygen
    sys = np.random.normal(118, 4, n)        # systolic
    dia = np.random.normal(76, 3, n)         # diastolic
    motion = np.random.normal(0.2, 0.05, n)  # vehicle vibration

    # ---- SCENARIO 1: ROAD BUMPS → FAKE SpO2 DROP ----
    for i in range(5):
        start = np.random.randint(0, n-40)
        spo2[start:start+40] -= np.linspace(0, 6, 40)
        motion[start:start+40] += np.linspace(0.2, 1.2, 40)

    # ---- SCENARIO 2: REAL DISTRESS ----
    start = int(n * 0.55)
    hr[start:start+120] += np.linspace(0, 25, 120)
    spo2[start:start+120] -= np.linspace(0, 8, 120)
    sys[start:start+120] -= np.linspace(0, 12, 120)

    # ---- SCENARIO 3: SENSOR DROPOUT ----
    miss = np.random.choice(n, size=20, replace=False)
    spo2[miss] = np.nan

    # ---- CLIPPING PHYSIOLOGICAL LIMITS ----
    hr = np.clip(hr, 50, 160)
    spo2 = np.clip(spo2, 70, 100)
    sys = np.clip(sys, 80, 180)
    dia = np.clip(dia, 40, 120)

    df = pd.DataFrame({
        "time": time_index,
        "heart_rate": hr,
        "spo2": spo2,
        "sys": sys,
        "dia": dia,
        "motion": motion
    })

    return df
