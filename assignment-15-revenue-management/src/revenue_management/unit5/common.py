"""Shared feature preprocessing and evaluation helpers for Unit V neural models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..config import METRICS_DIR, RANDOM_SEED

NUMERIC_FEATURES = [
    "fare",
    "days_left",
    "historical_bookings",
    "search_frequency",
    "inventory",
    "customer_booking_history",
]
CATEGORICAL_FEATURES = ["cabin", "route"]


@dataclass
class PreparedMultiTaskData:
    """Standardized train/val/test arrays shared between Keras and PyTorch."""

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_demand_train: np.ndarray
    y_demand_val: np.ndarray
    y_demand_test: np.ndarray
    y_cancel_train: np.ndarray
    y_cancel_val: np.ndarray
    y_cancel_test: np.ndarray
    feature_names: List[str]


def prepare_multitask_datasets(
    clickstream_df: pd.DataFrame,
    test_size: float = 0.20,
    val_size: float = 0.15,
    random_state: int = RANDOM_SEED,
) -> PreparedMultiTaskData:
    """Split and preprocess customer search features without train-test leakage."""
    required_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES + ["booking_demand", "is_cancelled"]
    df = clickstream_df[required_cols].dropna().reset_index(drop=True)

    X_raw = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_demand = df["booking_demand"].to_numpy(dtype=np.float32)
    y_cancel = df["is_cancelled"].to_numpy(dtype=np.float32)

    X_train_full, X_test_raw, yd_train_full, yd_test, yc_train_full, yc_test = train_test_split(
        X_raw,
        y_demand,
        y_cancel,
        test_size=test_size,
        random_state=random_state,
        stratify=y_cancel.astype(int),
    )

    X_train_raw, X_val_raw, yd_train, yd_val, yc_train, yc_val = train_test_split(
        X_train_full,
        yd_train_full,
        yc_train_full,
        test_size=val_size,
        random_state=random_state,
        stratify=yc_train_full.astype(int),
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )

    X_train = preprocessor.fit_transform(X_train_raw).astype(np.float32)
    X_val = preprocessor.transform(X_val_raw).astype(np.float32)
    X_test = preprocessor.transform(X_test_raw).astype(np.float32)
    feature_names = list(preprocessor.get_feature_names_out())

    return PreparedMultiTaskData(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_demand_train=yd_train,
        y_demand_val=yd_val,
        y_demand_test=yd_test,
        y_cancel_train=yc_train,
        y_cancel_val=yc_val,
        y_cancel_test=yc_test,
        feature_names=feature_names,
    )


def evaluate_multitask_predictions(
    y_demand_true: np.ndarray,
    y_demand_pred: np.ndarray,
    y_cancel_true: np.ndarray,
    y_cancel_prob: np.ndarray,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Compute regression and classification metrics for multi-task evaluation."""
    mae = float(mean_absolute_error(y_demand_true, y_demand_pred))
    rmse = float(np.sqrt(mean_squared_error(y_demand_true, y_demand_pred)))
    r2 = float(r2_score(y_demand_true, y_demand_pred))

    y_cls_true = y_cancel_true.astype(int)
    y_cls_prob = np.clip(y_cancel_prob, 1e-6, 1.0 - 1e-6)
    y_cls_pred = (y_cls_prob >= 0.5).astype(int)

    acc = float(accuracy_score(y_cls_true, y_cls_pred))
    prec = float(precision_score(y_cls_true, y_cls_pred, zero_division=0))
    rec = float(recall_score(y_cls_true, y_cls_pred, zero_division=0))
    f1 = float(f1_score(y_cls_true, y_cls_pred, zero_division=0))
    try:
        roc_auc = float(roc_auc_score(y_cls_true, y_cls_prob))
    except ValueError:
        roc_auc = 0.0

    reg_metrics = {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
    }
    cls_metrics = {
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1": round(f1, 4),
        "ROC_AUC": round(roc_auc, 4),
    }
    return reg_metrics, cls_metrics


def build_model_comparison_dataframe(model_results: Dict[str, Dict[str, Dict[str, float]]]) -> pd.DataFrame:
    """Convert Keras/PyTorch/FastAI evaluation dictionaries into a long comparison table."""
    rows = []
    for model_name, res in model_results.items():
        if not res.get("available", False):
            continue
        for metric_name, val in res.get("regression_metrics", {}).items():
            rows.append({"model": model_name, "task": "regression", "metric": metric_name, "value": val})
        for metric_name, val in res.get("classification_metrics", {}).items():
            rows.append({"model": model_name, "task": "classification", "metric": metric_name, "value": val})

    comp_df = pd.DataFrame(rows)
    if not comp_df.empty:
        METRICS_DIR.mkdir(parents=True, exist_ok=True)
        comp_df.to_csv(METRICS_DIR / "unit5_model_comparison.csv", index=False)
    return comp_df
