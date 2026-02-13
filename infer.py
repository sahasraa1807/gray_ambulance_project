import pickle
import pandas as pd
from src.data.generator import generate_patient_data
from src.data.preprocessing import clean_artifacts
from src.features.window_features import create_features

MODEL_PATH = "models/anomaly.pkl"

def load_model():
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    return model


def main():

    print("Generating sample ambulance data...")
    
    # 1 Generate raw data
    df = generate_patient_data(minutes=5)

    # 2 Clean artifacts 
    df_clean = clean_artifacts(df)

    # 3 Create rolling window features
    features = create_features(df_clean)


    # 4 Load model
    model = load_model()

    # 5 Predict
    preds = model.predict(features)

    results = features.copy()
    results["anomaly"] = preds

    print("\n===== INFERENCE RESULT =====")
    print(results.head())

    results.to_csv("data/inference_output.csv", index=False)
    print("\nSaved → data/inference_output.csv")


if __name__ == "__main__":
    main()
