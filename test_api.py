import requests

data = {
    "hr_mean": 110,
    "spo2_mean": 92,
    "spo2_trend": -0.5,
    "motion_mean": 0.2
}

res = requests.post("http://127.0.0.1:8000/predict", json=data)

print(res.json())
