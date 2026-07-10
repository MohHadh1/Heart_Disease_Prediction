# Heart Disease Prediction using Machine Learning

Predicts the presence of heart disease from clinical data using Logistic Regression and Random Forest classifiers, trained on the UCI Cleveland Heart Disease dataset.

---

## Results

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Logistic Regression | 83% | 0.9498 |
| Random Forest | 87% | 0.9414 |

Best model selected: Logistic Regression (highest ROC-AUC)

---

## Project Structure

```
heart-disease-prediction/
├── data/
│   ├── download_data.py   # downloads and cleans the dataset
│   └── heart.csv          # generated after running download_data.py
├── model.py               # pipeline definitions (LR + RF)
├── train.py               # training, evaluation, model saving
├── predict.py             # inference on a single patient
├── generate_figures.py    # generates all report figures
├── figures/               # output figures (generated)
├── requirements.txt
└── heart_model.pkl        # saved model (generated after training)
```

---

## Setup

```bash
pip install -r requirements.txt
python data/download_data.py
```

---

## Usage

Train the model:
```bash
python train.py
```

Run a prediction:
```bash
python predict.py
```

Edit the `sample_patient` dict in `predict.py` with the patient's clinical values before running.

Generate report figures:
```bash
python generate_figures.py
```

---

## Features Used

13 clinical features from the UCI Cleveland dataset: age, sex, chest pain type, resting blood pressure, cholesterol, fasting blood sugar, resting ECG, max heart rate, exercise-induced angina, ST depression, ST slope, number of blocked vessels, and thalassemia type.

---

## Dataset

UCI Machine Learning Repository — Heart Disease Dataset  
https://archive.ics.uci.edu/ml/datasets/Heart+Disease

297 patient records (after cleaning), binary target: 0 = no disease, 1 = disease.

---
