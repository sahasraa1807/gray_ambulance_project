import pandas as pd


def analyze_failures(df, y_true, y_pred):

    df = df.copy()
    df["true"] = y_true
    df["pred"] = y_pred

    false_pos = df[(df["true"] == 0) & (df["pred"] == 1)]
    false_neg = df[(df["true"] == 1) & (df["pred"] == 0)]

    return {
        "false_positives": len(false_pos),
        "false_negatives": len(false_neg)
    }
