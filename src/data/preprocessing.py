import pandas as pd
import numpy as np

def clean_artifacts(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 1. Interpolate short missing SpO2
    df["spo2"] = df["spo2"].interpolate(limit=5)

    # 2. Motion induced false drops
    mask = (df["motion"] > 0.6) & (df["spo2"] < 92)

    # replace with local median
    df.loc[mask, "spo2"] = df["spo2"].rolling(10, min_periods=1).median()

    # 3. Remove impossible jumps
    df["hr"] = df["heart_rate"]
    jump = df["hr"].diff().abs() > 25
    df.loc[jump, "hr"] = np.nan
    df["hr"] = df["hr"].interpolate()

    # 4. Smoothing
    df["spo2_smooth"] = df["spo2"].rolling(5, min_periods=1).mean()
    df["hr_smooth"] = df["hr"].rolling(5, min_periods=1).mean()

    return df
