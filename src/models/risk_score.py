def compute_risk(row):

    score = 0
    reasons = []

    if row["spo2_mean"] < 94:
        score += 2
        reasons.append("Low oxygen level")

    if row["hr_mean"] > 110:
        score += 2
        reasons.append("High heart rate")

    if row["spo2_trend"] < -0.3:
        score += 1
        reasons.append("Oxygen dropping trend")

    if row["motion_mean"] > 0.7:
        score -= 1
        reasons.append("High motion detected")

    score = max(score, 0)

    if score >= 4:
        alert = "HIGH"
    elif score >= 2:
        alert = "MEDIUM"
    else:
        alert = "LOW"

    return {
        "risk_score": score,
        "alert_level": alert,
        "confidence": min(score / 5, 1),
        "reasons": reasons
    }
