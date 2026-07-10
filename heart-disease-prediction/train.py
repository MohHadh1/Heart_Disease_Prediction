"""
Trains and evaluates both models, then saves the best one.
Usage: python train.py
"""
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve
)
from model import build_logistic_regression, build_random_forest, FEATURES, TARGET

DATA_PATH = os.path.join("data", "heart.csv")
MODEL_PATH = "heart_model.pkl"


def load_data():
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def evaluate(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")

    print(f"\n{'='*40}")
    print(f"  {name}")
    print(f"{'='*40}")
    print(classification_report(y_test, y_pred, target_names=["No Disease", "Disease"]))
    print(f"ROC-AUC (test):       {roc_auc_score(y_test, y_prob):.4f}")
    print(f"ROC-AUC (CV mean):    {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    return model, roc_auc_score(y_test, y_prob), y_pred, y_prob


def plot_results(models_data, y_test, X_test):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ROC curves
    ax = axes[0]
    for name, _, y_prob in models_data:
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()

    # Confusion matrix for best model
    best_name, best_pred, _ = models_data[0]
    cm = confusion_matrix(y_test, best_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[1],
                xticklabels=["No Disease", "Disease"],
                yticklabels=["No Disease", "Disease"])
    axes[1].set_title(f"Confusion Matrix — {best_name}")
    axes[1].set_ylabel("Actual")
    axes[1].set_xlabel("Predicted")

    plt.tight_layout()
    plt.savefig("results.png", dpi=150)
    print("\nPlot saved to results.png")
    plt.show()


def main():
    X_train, X_test, y_train, y_test = load_data()
    print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")

    lr_model, lr_auc, lr_pred, lr_prob = evaluate(
        "Logistic Regression", build_logistic_regression(),
        X_train, X_test, y_train, y_test
    )
    rf_model, rf_auc, rf_pred, rf_prob = evaluate(
        "Random Forest", build_random_forest(),
        X_train, X_test, y_train, y_test
    )

    # Pick best model by ROC-AUC
    if rf_auc >= lr_auc:
        best_name, best_model, best_pred, best_prob = "Random Forest", rf_model, rf_pred, rf_prob
    else:
        best_name, best_model, best_pred, best_prob = "Logistic Regression", lr_model, lr_pred, lr_prob

    print(f"\nBest model: {best_name} (AUC={max(lr_auc, rf_auc):.4f})")
    joblib.dump(best_model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

    # Sort so best model is first for confusion matrix
    if best_name == "Random Forest":
        models_data = [("Random Forest", rf_pred, rf_prob), ("Logistic Regression", lr_pred, lr_prob)]
    else:
        models_data = [("Logistic Regression", lr_pred, lr_prob), ("Random Forest", rf_pred, rf_prob)]

    plot_results(models_data, y_test, X_test)


if __name__ == "__main__":
    main()
