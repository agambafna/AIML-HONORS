"""Scikit-learn out-of-sample demand validation without data leakage."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

from ..config import METRICS_DIR, RANDOM_SEED
from .elasticity import ELASTICITY_FORMULA, prepare_elasticity_dataset


@dataclass
class DemandValidationResult:
    """Out-of-sample validation metrics and test predictions."""

    train_size: int
    test_size: int
    glm_metrics: Dict[str, float]
    ridge_metrics: Dict[str, float]
    predictions_df: pd.DataFrame


def _compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, prefix: str) -> Dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {
        f"{prefix}_mae": round(mae, 4),
        f"{prefix}_mse": round(mse, 4),
        f"{prefix}_rmse": round(rmse, 4),
        f"{prefix}_r2": round(r2, 4),
    }


def validate_demand_predictions(
    df: pd.DataFrame,
    test_size: float = 0.25,
    random_state: int = RANDOM_SEED,
) -> DemandValidationResult:
    """Split by flight_id to avoid snapshot leakage and evaluate GLM & Ridge models."""
    cleaned, _ = prepare_elasticity_dataset(df)

    # Grouping by flight_id ensures booking snapshots from the same flight never leak across splits.
    groups = cleaned["flight_id"] if "flight_id" in cleaned.columns else pd.Series(np.arange(len(cleaned)))
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(cleaned, groups=groups))

    train_df = cleaned.iloc[train_idx].reset_index(drop=True)
    test_df = cleaned.iloc[test_idx].reset_index(drop=True)

    # Fit Patsy design matrix strictly on train_df so spline knots use training bounds only
    y_train, X_train = patsy.dmatrices(ELASTICITY_FORMULA, data=train_df, return_type="dataframe")
    rhs_design_info = X_train.design_info

    # Clip test days_left to training range for B-spline evaluation without boundary errors
    d_min = float(train_df["days_left"].min())
    d_max = float(train_df["days_left"].max())
    test_eval = test_df.copy()
    test_eval["days_left"] = test_eval["days_left"].clip(lower=d_min, upper=d_max)
    (X_test,) = patsy.build_design_matrices([rhs_design_info], test_eval, return_type="dataframe")

    # 1. Statsmodels GLM trained solely on train_df
    glm_res = sm.GLM(y_train, X_train, family=sm.families.Gaussian()).fit()
    pred_log_glm = np.asarray(glm_res.predict(X_test), dtype=float)
    pred_count_glm = np.maximum(1.0, np.exp(pred_log_glm))

    # 2. Scikit-learn Ridge Regression on the same training design matrix
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train.to_numpy(dtype=float), y_train.to_numpy(dtype=float).ravel())
    pred_log_ridge = ridge.predict(X_test.to_numpy(dtype=float))
    pred_count_ridge = np.maximum(1.0, np.exp(pred_log_ridge))

    y_test_log = np.log(test_df["bookings"].to_numpy(dtype=float))
    y_test_count = test_df["bookings"].to_numpy(dtype=float)

    glm_metrics = {
        **_compute_regression_metrics(y_test_log, pred_log_glm, "log"),
        **_compute_regression_metrics(y_test_count, pred_count_glm, "count"),
    }
    ridge_metrics = {
        **_compute_regression_metrics(y_test_log, pred_log_ridge, "log"),
        **_compute_regression_metrics(y_test_count, pred_count_ridge, "count"),
    }

    pred_df = test_df[["flight_id", "route", "cabin", "fare_class", "days_left", "fare", "bookings"]].copy()
    pred_df["actual_bookings"] = y_test_count
    pred_df["predicted_glm_bookings"] = np.round(pred_count_glm, 2)
    pred_df["predicted_ridge_bookings"] = np.round(pred_count_ridge, 2)
    pred_df["actual_log_bookings"] = np.round(y_test_log, 4)
    pred_df["predicted_glm_log"] = np.round(pred_log_glm, 4)

    return DemandValidationResult(
        train_size=len(train_df),
        test_size=len(test_df),
        glm_metrics=glm_metrics,
        ridge_metrics=ridge_metrics,
        predictions_df=pred_df,
    )


def save_validation_outputs(validation: DemandValidationResult) -> Dict[str, str]:
    """Save demand validation metrics JSON and test predictions CSV."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = METRICS_DIR / "unit2_validation_metrics.json"
    preds_path = METRICS_DIR / "unit2_demand_predictions.csv"

    payload = {
        "train_size": validation.train_size,
        "test_size": validation.test_size,
        "glm_metrics": validation.glm_metrics,
        "ridge_metrics": validation.ridge_metrics,
    }
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    validation.predictions_df.to_csv(preds_path, index=False)
    return {"metrics_json": str(metrics_path), "predictions_csv": str(preds_path)}
