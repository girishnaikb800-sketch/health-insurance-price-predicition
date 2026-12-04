"""
Random Forest Regression Machine Learning Pipeline for Health Insurance Price Prediction.

Workflow:
1. Import dataset (ml/insurance.csv)
2. Load dataset using Pandas
3. Explore dataset & save EDA summary
4. Check and handle missing values
5. Remove duplicate records
6. Perform categorical encoding (OneHotEncoder)
7. Perform feature preprocessing (StandardScaler for numeric features)
8. Split dataset into 80% training and 20% testing
9. Train Random Forest Regressor (primary & sole prediction algorithm)
10. Evaluate performance (MAE, MSE, RMSE, R2 Score)
11. Save trained pipeline using Joblib
"""

import json
import os
from datetime import datetime, timezone

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
DATASET_PATH = os.path.join(BASE_DIR, "ml", "insurance.csv")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "ml", "artifacts")
PLOTS_DIR = os.path.join(PROJECT_ROOT, "frontend", "static", "img", "ml")

NUMERIC_FEATURES = ["age", "bmi", "children"]
CATEGORICAL_FEATURES = ["sex", "smoker", "region"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "charges"


def ensure_dirs():
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)


def load_and_clean_data(path: str):
    df = pd.read_csv(path)
    raw_rows = len(df)
    missing_counts = df.isnull().sum().to_dict()

    for col in NUMERIC_FEATURES + [TARGET_COLUMN]:
        if col in df.columns and df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())
    for col in CATEGORICAL_FEATURES:
        if col in df.columns and df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    duplicates_removed = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    eda_summary = {
        "raw_rows": int(raw_rows),
        "clean_rows": int(len(df)),
        "duplicates_removed": duplicates_removed,
        "missing_values_found": {k: int(v) for k, v in missing_counts.items()},
        "columns": list(df.columns),
        "features_used": ALL_FEATURES,
        "target_column": TARGET_COLUMN,
        "numeric_summary": df[NUMERIC_FEATURES + [TARGET_COLUMN]].describe().round(2).to_dict(),
        "smoker_counts": df["smoker"].value_counts().to_dict(),
        "region_counts": df["region"].value_counts().to_dict(),
        "sex_counts": df["sex"].value_counts().to_dict(),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    return df, eda_summary


def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def evaluate_predictions(y_true, y_pred):
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "mae": round(mae, 2),
        "mse": round(mse, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
    }


def generate_plots(df, pipeline, y_test, y_pred):
    sns.set_theme(style="whitegrid")

    # 1. Feature Importances (Random Forest)
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = pipeline.named_steps["regressor"].feature_importances_
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in feature_names]
    order = np.argsort(importances)
    sorted_names = [clean_names[i] for i in order]
    sorted_vals = [float(importances[i]) for i in order]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.barh(sorted_names, sorted_vals, color="#0d6efd", height=0.65)
    ax.set_xlim(0, max(sorted_vals) * 1.18)
    ax.set_xlabel("Feature Importance")
    ax.set_title("Random Forest Feature Importances")
    for bar, val in zip(bars, sorted_vals):
        ax.text(val + 0.008, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "model_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Actual vs Predicted
    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, y_pred, alpha=0.55, color="#0d6efd", edgecolors="white", linewidth=0.5)
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], "r--", lw=2, label="Ideal Fit")
    plt.xlabel("Actual Charges (USD)")
    plt.ylabel("Predicted Charges (USD)")
    plt.title("Actual vs Predicted (Random Forest Regressor)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "actual_vs_predicted.png"), dpi=150)
    plt.close()

    # 3. Smoker vs Charges Distribution
    plt.figure(figsize=(7, 4.5))
    sns.boxplot(data=df, x="smoker", y="charges", hue="smoker", palette=["#20c997", "#dc3545"], legend=False)
    plt.title("Insurance Charges by Smoking Status")
    plt.xlabel("Smoker")
    plt.ylabel("Charges (USD)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "smoker_charges.png"), dpi=150)
    plt.close()

    # 4. Correlation Heatmap (Numeric Features)
    plt.figure(figsize=(6, 4.5))
    corr = df[NUMERIC_FEATURES + [TARGET_COLUMN]].corr()
    sns.heatmap(corr, annot=True, cmap="Blues", fmt=".2f", linewidths=0.5)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "correlation_heatmap.png"), dpi=150)
    plt.close()


def train_and_save(dataset_path: str = DATASET_PATH):
    ensure_dirs()
    df, eda_summary = load_and_clean_data(dataset_path)

    X = df[ALL_FEATURES]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model_name = "Random Forest Regressor"
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=200,
                    max_depth=8,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    metrics = evaluate_predictions(y_test, preds)

    model_path = os.path.join(ARTIFACTS_DIR, "best_model.joblib")
    joblib.dump(pipeline, model_path)

    metrics_payload = {
        "best_model": model_name,
        "features": ALL_FEATURES,
        "target": TARGET_COLUMN,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "models": {model_name: metrics},
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }

    with open(os.path.join(ARTIFACTS_DIR, "model_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    with open(os.path.join(ARTIFACTS_DIR, "eda_summary.json"), "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    generate_plots(df, pipeline, y_test, preds)

    print(f"{model_name}: MAE={metrics['mae']}, RMSE={metrics['rmse']}, R2={metrics['r2']}")
    print(f"Saved model to: {model_path}")
    return metrics_payload


if __name__ == "__main__":
    train_and_save()
