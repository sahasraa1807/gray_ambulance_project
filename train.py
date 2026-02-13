import os
import pickle
import pandas as pd

from src.features.window_features import create_features
from src.models.anomaly import AnomalyModel

# Load cleaned data
df = pd.read_csv("data/processed/clean.csv")

# Create features
feat = create_features(df)

# Train model
model = AnomalyModel()
model.train(feat)

# Save predictions
flags, scores, conf = model.predict(feat)

feat["anomaly"] = flags
feat["anomaly_score"] = scores
feat["confidence"] = conf

model.save()

feat.to_csv("data/processed/with_pred.csv", index=False)

# SAVE THE TRAINED MODEL
os.makedirs("models", exist_ok=True)

with open("models/anomaly.pkl", "wb") as f:
    pickle.dump(model, f)

print("Training done + model saved to models/anomaly.pkl")
