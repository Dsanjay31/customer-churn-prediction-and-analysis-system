"""
Machine Learning Pipeline for Customer Churn Prediction & Analysis.
------------------------------------------------------------------
Handles data loading, preprocessing (OneHotEncoding + StandardScaler),
training/evaluating Logistic Regression & Random Forest classifiers,
extracting feature importances, and scoring individual or batch customers.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "customer_churn.csv")

NUMERIC_FEATURES = [
    "senior_citizen",
    "tenure_months",
    "support_tickets",
    "monthly_charges_inr",
    "total_charges_inr",
]

CATEGORICAL_FEATURES = [
    "gender",
    "contract_type",
    "internet_service",
    "online_security",
    "tech_support",
    "payment_method",
]


def load_data() -> pd.DataFrame:
    """Load the pre-seeded customer churn dataset."""
    return pd.read_csv(DATA_PATH)


def build_preprocessor() -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for numeric & categorical features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def train_and_evaluate(df: pd.DataFrame, model_name: str = "Random Forest") -> dict:
    """
    Split data, train the selected classifier pipeline, and return
    the fitted pipeline alongside evaluation metrics and feature importances.
    """
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = (df["churn"] == "Yes").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    if model_name == "Logistic Regression":
        clf = LogisticRegression(max_iter=1000, random_state=42)
    else:
        clf = RandomForestClassifier(
            n_estimators=150, max_depth=8, random_state=42
        )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", clf),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
    }

    # Extract readable feature importances / coefficients
    cat_encoder = pipeline.named_steps["preprocessor"].named_transformers_["cat"]
    cat_names = list(cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES))
    all_feature_names = NUMERIC_FEATURES + cat_names

    if model_name == "Logistic Regression":
        importances = np.abs(pipeline.named_steps["classifier"].coef_[0])
    else:
        importances = pipeline.named_steps["classifier"].feature_importances_

    fi_df = (
        pd.DataFrame({"feature": all_feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(12)
    )

    return {
        "pipeline": pipeline,
        "metrics": metrics,
        "feature_importance": fi_df,
    }


def predict_single(pipeline: Pipeline, record: dict) -> tuple[str, float]:
    """Predict churn label and probability for a single customer dict."""
    input_df = pd.DataFrame([record])
    prob = float(pipeline.predict_proba(input_df)[0, 1])
    label = "High Risk (Likely to Churn)" if prob >= 0.5 else "Low Risk (Likely to Stay)"
    return label, prob
