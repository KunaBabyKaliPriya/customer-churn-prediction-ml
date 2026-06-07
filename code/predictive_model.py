"""
Customer Churn Prediction Using Machine Learning
=================================================

End-to-end ML pipeline:
  1. Generate / load raw data
  2. Clean & preprocess
  3. EDA + visualizations
  4. Train multiple classifiers
  5. Evaluate & compare
  6. Save best model + dashboard + report artifacts

Author : Senior Data Scientist (Internship Project Template)
Run    : python code/predictive_model.py
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="Set2")
RNG = np.random.default_rng(42)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
VIZ_DIR = ROOT / "visualizations"
MODELS_DIR = ROOT / "models"
for d in (DATA_DIR, VIZ_DIR, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)

RAW_PATH = DATA_DIR / "raw_data.csv"
CLEAN_PATH = DATA_DIR / "clean_data.csv"
METRICS_PATH = ROOT / "model_performance.csv"
MODEL_PATH = MODELS_DIR / "trained_model.pkl"


# ---------------------------------------------------------------------------
# Step 0 — Synthetic but realistic dataset generator (3000+ rows)
# ---------------------------------------------------------------------------
def generate_dataset(n: int = 3200) -> pd.DataFrame:
    gender = RNG.choice(["Male", "Female"], n)
    age = RNG.integers(18, 80, n)
    tenure = RNG.integers(0, 72, n)
    monthly = np.round(RNG.uniform(18, 120, n), 2)
    total = np.round(monthly * np.maximum(tenure, 1) * RNG.uniform(0.85, 1.15, n), 2)
    contract = RNG.choice(
        ["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.20]
    )
    internet = RNG.choice(["DSL", "Fiber optic", "No"], n, p=[0.35, 0.45, 0.20])
    payment = RNG.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n
    )
    tech = RNG.choice(["Yes", "No", "No internet service"], n, p=[0.35, 0.45, 0.20])
    sec = RNG.choice(["Yes", "No", "No internet service"], n, p=[0.30, 0.50, 0.20])
    tv = RNG.choice(["Yes", "No", "No internet service"], n, p=[0.40, 0.40, 0.20])
    senior = RNG.choice([0, 1], n, p=[0.84, 0.16])

    # Build churn probability with realistic drivers
    logit = (
        -1.8
        + 1.4 * (contract == "Month-to-month")
        - 1.1 * (contract == "Two year")
        + 0.9 * (internet == "Fiber optic")
        - 0.025 * tenure
        + 0.012 * (monthly - 65)
        + 0.6 * (tech == "No")
        + 0.4 * (sec == "No")
        + 0.5 * senior
        + 0.4 * (payment == "Electronic check")
        + RNG.normal(0, 0.4, n)
    )
    prob = 1 / (1 + np.exp(-logit))
    churn = np.where(RNG.uniform(0, 1, n) < prob, "Yes", "No")

    df = pd.DataFrame(
        {
            "CustomerID": [f"CUST{100000 + i}" for i in range(n)],
            "Gender": gender,
            "Age": age,
            "Tenure": tenure,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
            "ContractType": contract,
            "InternetService": internet,
            "PaymentMethod": payment,
            "TechSupport": tech,
            "OnlineSecurity": sec,
            "StreamingTV": tv,
            "SeniorCitizen": senior,
            "Churn": churn,
        }
    )

    # Inject a few NaNs and dupes for cleaning demo
    df.loc[RNG.choice(n, 40, replace=False), "TotalCharges"] = np.nan
    df.loc[RNG.choice(n, 25, replace=False), "TechSupport"] = np.nan
    df = pd.concat([df, df.sample(15, random_state=1)], ignore_index=True)
    return df


# ---------------------------------------------------------------------------
# Step 1 — Preprocessing
# ---------------------------------------------------------------------------
def preprocess(df: pd.DataFrame):
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    # Duplicates
    df = df.drop_duplicates(subset="CustomerID").reset_index(drop=True)

    # Missing values
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
    df["TechSupport"] = df["TechSupport"].fillna("No")

    # Outlier capping (IQR) on numeric columns
    for col in ["MonthlyCharges", "TotalCharges", "Tenure", "Age"]:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        df[col] = df[col].clip(low, high)

    # Feature engineering
    df["AvgChargesPerMonth"] = df["TotalCharges"] / df["Tenure"].replace(0, 1)
    df["IsLoyal"] = (df["Tenure"] >= 24).astype(int)
    df["HighSpender"] = (df["MonthlyCharges"] > df["MonthlyCharges"].median()).astype(int)

    df["ChurnFlag"] = (df["Churn"] == "Yes").astype(int)

    # Save clean dataset (human-readable, before encoding)
    df.to_csv(CLEAN_PATH, index=False)

    # Encoding for modeling
    model_df = df.drop(columns=["CustomerID", "Churn"])
    cat_cols = model_df.select_dtypes(include="object").columns.tolist()
    model_df = pd.get_dummies(model_df, columns=cat_cols, drop_first=True)

    y = model_df.pop("ChurnFlag")
    X = model_df

    # Scale numeric
    num_cols = ["Age", "Tenure", "MonthlyCharges", "TotalCharges", "AvgChargesPerMonth"]
    scaler = StandardScaler()
    X[num_cols] = scaler.fit_transform(X[num_cols])

    return df, X, y, scaler


# ---------------------------------------------------------------------------
# Step 2 — EDA
# ---------------------------------------------------------------------------
def run_eda(df: pd.DataFrame):
    print("\n=== Dataset overview ===")
    print(df.shape)
    print(df.dtypes)
    print(df.describe(include="all").T.head(10))

    # Churn distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="Churn")
    plt.title("Churn Distribution")
    plt.tight_layout()
    plt.savefig(VIZ_DIR / "churn_distribution.png", dpi=120)
    plt.close()

    # Histograms
    df[["Age", "Tenure", "MonthlyCharges", "TotalCharges"]].hist(
        bins=25, figsize=(10, 7), color="#3aa6a0"
    )
    plt.suptitle("Numeric Feature Distributions")
    plt.tight_layout()
    plt.savefig(VIZ_DIR / "histograms.png", dpi=120)
    plt.close()

    # Boxplots
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col in zip(axes, ["MonthlyCharges", "TotalCharges", "Tenure"]):
        sns.boxplot(data=df, x="Churn", y=col, ax=ax)
        ax.set_title(f"{col} by Churn")
    plt.tight_layout()
    plt.savefig(VIZ_DIR / "boxplots.png", dpi=120)
    plt.close()

    # Countplots for categoricals
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, col in zip(
        axes.ravel(),
        ["ContractType", "InternetService", "PaymentMethod", "TechSupport"],
    ):
        sns.countplot(data=df, x=col, hue="Churn", ax=ax)
        ax.tick_params(axis="x", rotation=20)
        ax.set_title(f"{col} vs Churn")
    plt.tight_layout()
    plt.savefig(VIZ_DIR / "countplots.png", dpi=120)
    plt.close()

    # Correlation heatmap
    plt.figure(figsize=(9, 7))
    num = df.select_dtypes(include=np.number)
    sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.4)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(VIZ_DIR / "correlation_heatmap.png", dpi=120)
    plt.close()

    # Pairplot (sampled for speed)
    sample = df.sample(min(400, len(df)), random_state=42)
    pp = sns.pairplot(
        sample[["Age", "Tenure", "MonthlyCharges", "TotalCharges", "Churn"]],
        hue="Churn",
        diag_kind="kde",
    )
    pp.fig.suptitle("Pairplot of Key Features", y=1.02)
    pp.savefig(VIZ_DIR / "pairplot.png", dpi=110)
    plt.close()


# ---------------------------------------------------------------------------
# Step 3-6 — Train / Evaluate / Compare
# ---------------------------------------------------------------------------
def train_and_evaluate(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=12, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=250, max_depth=3, learning_rate=0.08, random_state=42
        ),
    }

    rows, fitted, roc_data = [], {}, {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]

        rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, pred),
                "Precision": precision_score(y_test, pred),
                "Recall": recall_score(y_test, pred),
                "F1 Score": f1_score(y_test, pred),
                "ROC AUC": roc_auc_score(y_test, proba),
            }
        )
        fitted[name] = model
        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_data[name] = (fpr, tpr, roc_auc_score(y_test, proba))

        print(f"\n--- {name} ---")
        print(classification_report(y_test, pred, digits=3))

    metrics = pd.DataFrame(rows).sort_values("ROC AUC", ascending=False).reset_index(drop=True)
    metrics.to_csv(METRICS_PATH, index=False)
    print("\n=== Model Comparison ===")
    print(metrics.to_string(index=False))

    best_name = metrics.iloc[0]["Model"]
    best_model = fitted[best_name]
    print(f"\n>>> Best model: {best_name}")

    # Confusion matrix (best)
    cm = confusion_matrix(y_test, best_model.predict(X_test))
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No", "Yes"], yticklabels=["No", "Yes"])
    plt.title(f"Confusion Matrix — {best_name}")
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(VIZ_DIR / "confusion_matrix.png", dpi=120)
    plt.close()

    # ROC curves (all models)
    plt.figure(figsize=(7, 5))
    for name, (fpr, tpr, auc) in roc_data.items():
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(VIZ_DIR / "roc_curve.png", dpi=120)
    plt.close()

    # Feature importance
    if hasattr(best_model, "feature_importances_"):
        importances = pd.Series(best_model.feature_importances_, index=X.columns)
    else:
        importances = pd.Series(np.abs(best_model.coef_[0]), index=X.columns)
    top = importances.sort_values(ascending=False).head(15)

    plt.figure(figsize=(8, 6))
    sns.barplot(x=top.values, y=top.index, palette="viridis")
    plt.title(f"Top 15 Feature Importances — {best_name}")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(VIZ_DIR / "feature_importance.png", dpi=120)
    plt.close()

    return best_name, best_model, metrics, roc_data, top, y_test


# ---------------------------------------------------------------------------
# Step 8 — Dashboard
# ---------------------------------------------------------------------------
def build_dashboard(df, metrics, roc_data, top_features, best_name):
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    sns.countplot(data=df, x="Churn", ax=axes[0, 0], palette="Set1")
    axes[0, 0].set_title("Churn Distribution")

    for name, (fpr, tpr, auc) in roc_data.items():
        axes[0, 1].plot(fpr, tpr, label=f"{name} ({auc:.2f})")
    axes[0, 1].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0, 1].set_title("ROC Curves"); axes[0, 1].legend(fontsize=8)

    sns.barplot(x=top_features.values, y=top_features.index,
                ax=axes[1, 0], palette="viridis")
    axes[1, 0].set_title(f"Top Features ({best_name})")

    metrics_plot = metrics.set_index("Model")[["Accuracy", "F1 Score", "ROC AUC"]]
    metrics_plot.plot(kind="bar", ax=axes[1, 1], colormap="Set2")
    axes[1, 1].set_title("Model Comparison")
    axes[1, 1].set_ylim(0, 1); axes[1, 1].tick_params(axis="x", rotation=15)

    plt.suptitle("Customer Churn Prediction — Dashboard", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(VIZ_DIR / "dashboard.png", dpi=130)
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("Step 0: generating dataset...")
    raw = generate_dataset()
    raw.to_csv(RAW_PATH, index=False)

    print("Step 1: preprocessing...")
    clean, X, y, _ = preprocess(raw)

    print("Step 2: EDA...")
    run_eda(clean)

    print("Steps 3-7: training + evaluation...")
    best_name, best_model, metrics, roc_data, top, _ = train_and_evaluate(X, y)

    print("Step 8: dashboard...")
    build_dashboard(clean, metrics, roc_data, top, best_name)

    print("Step 9: saving model...")
    joblib.dump({"model": best_model, "features": list(X.columns), "name": best_name},
                MODEL_PATH)

    print(f"\nDONE. Best model = {best_name}")
    print(f"Artifacts written under: {ROOT}")


if __name__ == "__main__":
    main()
