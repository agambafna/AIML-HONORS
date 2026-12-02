"""Automated tests for Unit II: Patsy elasticity GLM and Scikit-learn validation."""

from __future__ import annotations

import pandas as pd

from revenue_management.data_generator import ensure_synthetic_datasets
from revenue_management.unit2 import (
    fit_elasticity_glm,
    prepare_elasticity_dataset,
    validate_demand_predictions,
)


def test_invalid_observations_filtered_before_log() -> None:
    sample = pd.DataFrame(
        {
            "flight_id": ["F1", "F2", "F3", "F4"],
            "cabin": ["Economy", "Economy", "Business", "Economy"],
            "days_left": [30, 15, 7, 10],
            "fare": [4500.0, 0.0, 12000.0, -500.0],
            "bookings": [12, 5, 0, 8],
        }
    )
    cleaned, invalid_cnt = prepare_elasticity_dataset(sample)
    assert len(cleaned) == 1
    assert invalid_cnt == 3


def test_elasticity_glm_and_sklearn_validation() -> None:
    paths = ensure_synthetic_datasets(seed=42)
    snapshots = pd.read_csv(paths["flights_snapshots"])

    res = fit_elasticity_glm(snapshots)
    assert res.n_observations > 500
    assert {"term", "coefficient", "std_err", "p_value", "ci_lower_95", "ci_upper_95"}.issubset(
        res.coefficients_table.columns
    )
    # Confidence interval upper > lower
    assert (res.coefficients_table["ci_upper_95"] >= res.coefficients_table["ci_lower_95"]).all()

    mean_e = res.elasticity_grid.groupby("cabin")["price_elasticity"].mean()
    # All cabins should exhibit negative own-price elasticity, with Economy more elastic than Business
    assert mean_e["Economy"] < 0.0
    assert mean_e["Business"] < 0.0
    assert mean_e["Economy"] < mean_e["Business"]

    val = validate_demand_predictions(snapshots)
    assert val.train_size > val.test_size > 0
    for key in ("log_mae", "log_mse", "log_rmse", "log_r2", "count_mae", "count_rmse", "count_r2"):
        assert key in val.glm_metrics
        assert key in val.ridge_metrics
    assert val.glm_metrics["log_r2"] > 0.3
