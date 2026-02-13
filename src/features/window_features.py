import pandas as pd
import numpy as np

def create_features(df, window=10):

    d = df.copy()

    d["hr_mean"] = d["hr_smooth"].rolling(window).mean()
    d["hr_std"]  = d["hr_smooth"].rolling(window).std()

    d["spo2_mean"] = d["spo2_smooth"].rolling(window).mean()
    d["spo2_trend"] = d["spo2_smooth"].diff()

    d["motion_mean"] = d["motion"].rolling(window).mean()

    d = d.dropna()
    return d
