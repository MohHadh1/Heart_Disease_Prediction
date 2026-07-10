"""
Run inference on a single patient record.
Usage: python predict.py
"""
import joblib
import pandas as pd
from model import FEATURES

MODEL_PATH = "heart_model.pkl"


def predict(patient: dict) -> str:
    model = joblib.load(MODEL_PATH)
    df = pd.DataFrame([patient])[FEATURES]
    prob = model.predict_proba(df)[0][1]
    label = "Disease detected" if prob >= 0.5 else "No disease detected"
    return f"{label} (confidence: {prob:.1%})"


if __name__ == "__main__":
    # Patient 13 from dataset (actual label: Disease)
    sample_patient = {
        "age": 56,
        "sex": 1,        # 1=male, 0=female
        "cp": 3,         # chest pain type (0-3)
        "trestbps": 130, # resting blood pressure
        "chol": 256,     # serum cholesterol
        "fbs": 1,        # fasting blood sugar > 120mg/dl (1=true)
        "restecg": 2,    # resting ECG results (0-2)
        "thalach": 142,  # max heart rate achieved
        "exang": 1,      # exercise induced angina (1=yes)
        "oldpeak": 0.6,  # ST depression
        "slope": 2,      # slope of peak exercise ST segment
        "ca": 1,         # number of major vessels (0-3)
        "thal": 6        # thal: 1=normal, 2=fixed defect, 3=reversible defect
    }

    result = predict(sample_patient)
    print(result)
