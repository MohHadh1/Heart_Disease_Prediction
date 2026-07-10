"""
Downloads the UCI Heart Disease dataset and saves it as heart.csv
Run this once before training: python data/download_data.py
"""
import urllib.request
import os

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope",
    "ca", "thal", "target"
]

def download():
    out_path = os.path.join(os.path.dirname(__file__), "heart.csv")
    print("Downloading dataset...")
    urllib.request.urlretrieve(URL, out_path)

    # Add headers and clean '?' missing values marker
    import pandas as pd
    df = pd.read_csv(out_path, header=None, names=COLUMNS, na_values="?")
    df.dropna(inplace=True)
    # Binarize target: 0 = no disease, 1 = disease
    df["target"] = (df["target"] > 0).astype(int)
    df.to_csv(out_path, index=False)
    print(f"Saved to {out_path} — {len(df)} rows")

if __name__ == "__main__":
    download()
