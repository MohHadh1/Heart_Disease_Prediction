"""
Generates all report figures and saves them to figures/ folder.
Usage: python generate_figures.py
"""
import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, roc_curve, roc_auc_score, classification_report
)
from sklearn.inspection import permutation_importance
from model import build_logistic_regression, build_random_forest, FEATURES, TARGET

os.makedirs("figures", exist_ok=True)
sns.set_theme(style="whitegrid", palette="muted")

DATA_PATH = os.path.join("data", "heart.csv")


def load_and_split():
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


# ─────────────────────────────────────────────
# Figure 3.1 — System Architecture Diagram
# ─────────────────────────────────────────────
def fig_3_1_architecture():
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5)
    ax.axis("off")
    fig.patch.set_facecolor("#f8f9fa")

    boxes = [
        (0.3,  1.5, "Raw Patient\nData\n(CSV)", "#4e79a7"),
        (2.3,  1.5, "Data\nPreprocessing", "#f28e2b"),
        (4.3,  1.5, "Feature\nSelection\n(13 features)", "#59a14f"),
        (6.3,  1.5, "Model\nTraining\n(LR / RF)", "#e15759"),
        (8.3,  1.5, "Model\nEvaluation", "#76b7b2"),
        (10.3, 1.5, "Saved\nModel\n(.pkl)", "#edc948"),
        (12.1, 1.5, "Prediction\nOutput", "#b07aa1"),
    ]

    for x, y, label, color in boxes:
        box = FancyBboxPatch((x, y), 1.8, 2,
                             boxstyle="round,pad=0.1",
                             facecolor=color, edgecolor="white",
                             linewidth=2, alpha=0.9)
        ax.add_patch(box)
        ax.text(x + 0.9, y + 1, label, ha="center", va="center",
                fontsize=8.5, fontweight="bold", color="white", wrap=True)

    for i in range(len(boxes) - 1):
        x_start = boxes[i][0] + 1.8
        x_end   = boxes[i+1][0]
        y_mid   = boxes[i][1] + 1
        ax.annotate("", xy=(x_end, y_mid), xytext=(x_start, y_mid),
                    arrowprops=dict(arrowstyle="->", color="#333333", lw=2))

    ax.set_title("Figure 3.1 — System Architecture Diagram",
                 fontsize=13, fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig("figures/fig_3_1_architecture.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved fig_3_1_architecture.png")


# ─────────────────────────────────────────────
# Figure 3.2 — Block Diagram
# ─────────────────────────────────────────────
def fig_3_2_block_diagram():
    fig, ax = plt.subplots(figsize=(6, 12))
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 12)
    ax.axis("off")
    fig.patch.set_facecolor("#f8f9fa")

    blocks = [
        (11.2, "UCI Cleveland Dataset",       "#4e79a7"),
        (9.7,  "Load & Clean Data",           "#f28e2b"),
        (8.2,  "Handle Missing Values",       "#f28e2b"),
        (6.7,  "Binarize Target Column",      "#59a14f"),
        (5.2,  "Train / Test Split (80/20)",  "#59a14f"),
        (3.7,  "StandardScaler\n(Normalize)", "#e15759"),
        (2.2,  "Train LR + RF Models",        "#e15759"),
        (0.7,  "Evaluate & Save Best Model",  "#76b7b2"),
    ]

    bw, bh = 4.0, 1.0
    bx = 1.0

    for by, label, color in blocks:
        box = FancyBboxPatch((bx, by), bw, bh,
                             boxstyle="round,pad=0.08",
                             facecolor=color, edgecolor="white",
                             linewidth=2, alpha=0.88)
        ax.add_patch(box)
        ax.text(bx + bw/2, by + bh/2, label,
                ha="center", va="center",
                fontsize=9, fontweight="bold", color="white")

    for i in range(len(blocks) - 1):
        y_top    = blocks[i][0]
        y_bottom = blocks[i+1][0] + bh
        ax.annotate("", xy=(bx + bw/2, y_bottom),
                    xytext=(bx + bw/2, y_top),
                    arrowprops=dict(arrowstyle="->", color="#333", lw=2))

    ax.set_title("Figure 3.2 — Block Diagram of the Proposed System",
                 fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig("figures/fig_3_2_block_diagram.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved fig_3_2_block_diagram.png")


# ─────────────────────────────────────────────
# Figure 3.3 — Data Preprocessing Flowchart
# ─────────────────────────────────────────────
def draw_flowchart(ax, steps, title):
    ax.set_xlim(0, 6)
    ax.set_ylim(-0.5, len(steps) * 1.6 + 0.5)
    ax.axis("off")

    colors = {"oval": "#4e79a7", "rect": "#59a14f", "diamond": "#e15759"}
    bw, bh = 3.5, 0.9
    bx = 1.25

    for i, (shape, label) in enumerate(reversed(steps)):
        by = i * 1.6

        if shape == "oval":
            ellipse = mpatches.Ellipse((bx + bw/2, by + bh/2), bw, bh,
                                       facecolor=colors["oval"],
                                       edgecolor="white", linewidth=2, alpha=0.9)
            ax.add_patch(ellipse)
        elif shape == "rect":
            box = FancyBboxPatch((bx, by), bw, bh,
                                 boxstyle="round,pad=0.05",
                                 facecolor=colors["rect"],
                                 edgecolor="white", linewidth=2, alpha=0.9)
            ax.add_patch(box)
        elif shape == "diamond":
            cx, cy = bx + bw/2, by + bh/2
            diamond = plt.Polygon(
                [[cx, cy+bh*0.6], [cx+bw*0.55, cy],
                 [cx, cy-bh*0.6], [cx-bw*0.55, cy]],
                facecolor=colors["diamond"], edgecolor="white",
                linewidth=2, alpha=0.9)
            ax.add_patch(diamond)

        ax.text(bx + bw/2, by + bh/2, label,
                ha="center", va="center",
                fontsize=8.5, fontweight="bold", color="white")

        if i < len(steps) - 1:
            ax.annotate("", xy=(bx + bw/2, by + bh),
                        xytext=(bx + bw/2, by + bh + 0.6),
                        arrowprops=dict(arrowstyle="->", color="#333", lw=1.8))

    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)


def fig_3_3_preprocessing_flowchart():
    steps = [
        ("oval",    "START"),
        ("rect",    "Load heart.csv"),
        ("diamond", "Missing values?"),
        ("rect",    "Drop null rows"),
        ("rect",    "Binarize target (0/1)"),
        ("rect",    "Save cleaned CSV"),
        ("oval",    "END"),
    ]
    fig, ax = plt.subplots(figsize=(6, 12))
    fig.patch.set_facecolor("#f8f9fa")
    draw_flowchart(ax, steps, "Figure 3.3 — Data Preprocessing Flowchart")
    plt.tight_layout()
    plt.savefig("figures/fig_3_3_preprocessing_flowchart.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved fig_3_3_preprocessing_flowchart.png")


# ─────────────────────────────────────────────
# Figure 3.4 — Model Training Flowchart
# ─────────────────────────────────────────────
def fig_3_4_training_flowchart():
    steps = [
        ("oval",    "START"),
        ("rect",    "Load cleaned CSV"),
        ("rect",    "Train/Test Split 80/20"),
        ("rect",    "Apply StandardScaler"),
        ("rect",    "Train Logistic Regression"),
        ("rect",    "Train Random Forest"),
        ("rect",    "Evaluate ROC-AUC"),
        ("diamond", "RF AUC >= LR AUC?"),
        ("rect",    "Save Best Model (.pkl)"),
        ("rect",    "Plot ROC & Confusion Matrix"),
        ("oval",    "END"),
    ]
    fig, ax = plt.subplots(figsize=(6, 18))
    fig.patch.set_facecolor("#f8f9fa")
    draw_flowchart(ax, steps, "Figure 3.4 — Model Training Flowchart")
    plt.tight_layout()
    plt.savefig("figures/fig_3_4_training_flowchart.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved fig_3_4_training_flowchart.png")


# ─────────────────────────────────────────────
# Figures 5.1, 5.2, 5.3, 5.4 — Results
# ─────────────────────────────────────────────
def fig_5_results():
    X_train, X_test, y_train, y_test = load_and_split()

    lr = build_logistic_regression()
    rf = build_random_forest()
    lr.fit(X_train, y_train)
    rf.fit(X_train, y_train)

    lr_prob = lr.predict_proba(X_test)[:, 1]
    rf_prob = rf.predict_proba(X_test)[:, 1]
    lr_pred = lr.predict(X_test)
    rf_pred = rf.predict(X_test)

    # ── Figure 5.1 — ROC Curve
    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor("#f8f9fa")

    for prob, name, color in [
        (lr_prob, "Logistic Regression", "#4e79a7"),
        (rf_prob, "Random Forest",       "#e15759"),
    ]:
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc = roc_auc_score(y_test, prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.4f})", lw=2.5, color=color)

    ax.plot([0,1],[0,1],"k--", lw=1.5, label="Random Baseline (AUC = 0.5000)")
    ax.fill_between(*roc_curve(y_test, lr_prob)[:2],
                    alpha=0.08, color="#4e79a7")
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("Figure 5.1 — ROC Curve Comparison", fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig("figures/fig_5_1_roc_curve.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved fig_5_1_roc_curve.png")

    # ── Figure 5.2 — Confusion Matrix LR
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor("#f8f9fa")
    cm = confusion_matrix(y_test, lr_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["No Disease", "Disease"],
                yticklabels=["No Disease", "Disease"],
                linewidths=0.5, linecolor="white",
                annot_kws={"size": 14, "weight": "bold"})
    ax.set_title("Figure 5.2 — Confusion Matrix\nLogistic Regression",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("Actual", fontsize=11)
    ax.set_xlabel("Predicted", fontsize=11)
    plt.tight_layout()
    plt.savefig("figures/fig_5_2_confusion_lr.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved fig_5_2_confusion_lr.png")

    # ── Figure 5.3 — Confusion Matrix RF
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor("#f8f9fa")
    cm = confusion_matrix(y_test, rf_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Reds", ax=ax,
                xticklabels=["No Disease", "Disease"],
                yticklabels=["No Disease", "Disease"],
                linewidths=0.5, linecolor="white",
                annot_kws={"size": 14, "weight": "bold"})
    ax.set_title("Figure 5.3 — Confusion Matrix\nRandom Forest",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("Actual", fontsize=11)
    ax.set_xlabel("Predicted", fontsize=11)
    plt.tight_layout()
    plt.savefig("figures/fig_5_3_confusion_rf.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved fig_5_3_confusion_rf.png")

    # ── Figure 5.4 — Feature Importance (RF built-in + LR coefficients)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor("#f8f9fa")
    fig.suptitle("Figure 5.4 — Feature Importance Plot",
                 fontsize=13, fontweight="bold")

    # RF feature importances
    rf_clf = rf.named_steps["clf"]
    importances = rf_clf.feature_importances_
    indices = np.argsort(importances)
    axes[0].barh([FEATURES[i] for i in indices], importances[indices],
                 color="#e15759", edgecolor="white", alpha=0.85)
    axes[0].set_title("Random Forest — Feature Importances", fontsize=11)
    axes[0].set_xlabel("Importance Score")
    axes[0].grid(axis="x", alpha=0.4)

    # LR coefficients
    lr_clf = lr.named_steps["clf"]
    coefs = lr_clf.coef_[0]
    indices_lr = np.argsort(np.abs(coefs))
    colors_lr = ["#4e79a7" if c > 0 else "#f28e2b" for c in coefs[indices_lr]]
    axes[1].barh([FEATURES[i] for i in indices_lr], coefs[indices_lr],
                 color=colors_lr, edgecolor="white", alpha=0.85)
    axes[1].set_title("Logistic Regression — Coefficients", fontsize=11)
    axes[1].set_xlabel("Coefficient Value")
    axes[1].axvline(0, color="black", lw=1)
    axes[1].grid(axis="x", alpha=0.4)
    blue_patch  = mpatches.Patch(color="#4e79a7", label="Increases risk")
    orange_patch = mpatches.Patch(color="#f28e2b", label="Decreases risk")
    axes[1].legend(handles=[blue_patch, orange_patch], fontsize=9)

    plt.tight_layout()
    plt.savefig("figures/fig_5_4_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved fig_5_4_feature_importance.png")


if __name__ == "__main__":
    print("Generating all figures...\n")
    fig_3_1_architecture()
    fig_3_2_block_diagram()
    fig_3_3_preprocessing_flowchart()
    fig_3_4_training_flowchart()
    fig_5_results()
    print("\nAll figures saved to figures/")
