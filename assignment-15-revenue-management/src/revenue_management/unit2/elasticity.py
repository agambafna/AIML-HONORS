"""Patsy log-log spline regression and price elasticity estimation with Statsmodels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm

from ..config import METRICS_DIR, REPORTS_DIR

ELASTICITY_FORMULA = "np.log(bookings) ~ np.log(fare) * C(cabin) * bs(days_left, df=4)"


@dataclass
class ElasticityResult:
    """Container for fitted GLM elasticity model and extracted statistics."""

    formula: str
    n_observations: int
    n_invalid_filtered: int
    model_results: object
    design_info: object
    coefficients_table: pd.DataFrame
    elasticity_grid: pd.DataFrame
    summary_text: str


def prepare_elasticity_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Filter invalid/non-positive rows before applying log transformations."""
    work = df.copy()
    work["bookings"] = pd.to_numeric(work["bookings"], errors="coerce")
    work["fare"] = pd.to_numeric(work["fare"], errors="coerce")
    work["days_left"] = pd.to_numeric(work["days_left"], errors="coerce")

    valid_mask = (
        work["bookings"].notna()
        & (work["bookings"] > 0)
        & work["fare"].notna()
        & (work["fare"] > 0)
        & work["days_left"].notna()
        & (work["days_left"] >= 0)
        & work["cabin"].notna()
    )
    cleaned = work.loc[valid_mask].copy()
    cleaned["cabin"] = cleaned["cabin"].astype(str)
    invalid_count = int((~valid_mask).sum())
    return cleaned.reset_index(drop=True), invalid_count


def fit_elasticity_glm(df: pd.DataFrame) -> ElasticityResult:
    """Fit the Patsy log-log spline GLM model using Statsmodels Gaussian family.

    Gaussian GLM with identity link is chosen for the log-transformed response
    np.log(bookings) because log-demand errors are approximately symmetric and
    homoscedastic, making parameter estimates interpretable as elasticities.
    """
    cleaned, invalid_count = prepare_elasticity_dataset(df)
    if len(cleaned) < 20:
        raise ValueError("Insufficient valid observations to fit the elasticity GLM.")

    y, X = patsy.dmatrices(ELASTICITY_FORMULA, data=cleaned, return_type="dataframe")
    design_info = X.design_info

    glm_model = sm.GLM(y, X, family=sm.families.Gaussian())
    results = glm_model.fit()

    conf_int = results.conf_int(alpha=0.05)
    coef_df = pd.DataFrame(
        {
            "term": results.params.index,
            "coefficient": results.params.values,
            "std_err": results.bse.values,
            "z_value": results.tvalues.values,
            "p_value": results.pvalues.values,
            "ci_lower_95": conf_int[0].values,
            "ci_upper_95": conf_int[1].values,
            "significant_5pct": results.pvalues.values < 0.05,
        }
    )

    elasticity_grid = compute_interaction_elasticities(
        results=results,
        rhs_design_info=design_info,
        cabins=sorted(cleaned["cabin"].unique()),
        days_left_values=[60, 45, 30, 21, 14, 10, 7, 5, 3, 1],
    )

    return ElasticityResult(
        formula=ELASTICITY_FORMULA,
        n_observations=len(cleaned),
        n_invalid_filtered=invalid_count,
        model_results=results,
        design_info=design_info,
        coefficients_table=coef_df,
        elasticity_grid=elasticity_grid,
        summary_text=results.summary().as_text(),
    )


def compute_interaction_elasticities(
    results: object,
    rhs_design_info: object,
    cabins: List[str],
    days_left_values: List[int],
    reference_fare: float = 5000.0,
) -> pd.DataFrame:
    """Evaluate exact marginal price elasticity across cabin and days_left values.

    Because the formula contains two-way and three-way interactions between
    np.log(fare), C(cabin), and bs(days_left, df=4), the elasticity at a point
    equals d[log(bookings)] / d[log(fare)]. Since log(fare) enters linearly
    within each interaction cell, evaluating the design matrix at fare * e
    minus the design matrix at fare gives the exact analytical derivative vector
    for each (cabin, days_left) combination.
    """
    rows = []
    for cabin in cabins:
        for d_left in days_left_values:
            rows.append({"cabin": cabin, "days_left": d_left, "fare": reference_fare})
    grid_base = pd.DataFrame(rows)
    grid_step = grid_base.copy()
    grid_step["fare"] = reference_fare * np.e  # +1.0 increase in np.log(fare)

    (X_base,) = patsy.build_design_matrices([rhs_design_info], grid_base, return_type="dataframe")
    (X_step,) = patsy.build_design_matrices([rhs_design_info], grid_step, return_type="dataframe")

    delta_X = (X_step - X_base).to_numpy(dtype=float)
    beta = np.asarray(results.params, dtype=float)
    cov_beta = np.asarray(results.cov_params(), dtype=float)

    elasticity = delta_X @ beta
    # Variance of linear combination dX @ beta = diag(dX @ Cov @ dX^T)
    se_elasticity = np.sqrt(np.maximum(0.0, np.einsum("ij,jk,ik->i", delta_X, cov_beta, delta_X)))

    out = grid_base[["cabin", "days_left"]].copy()
    out["price_elasticity"] = np.round(elasticity, 4)
    out["elasticity_se"] = np.round(se_elasticity, 4)
    out["ci_lower_95"] = np.round(elasticity - 1.96 * se_elasticity, 4)
    out["ci_upper_95"] = np.round(elasticity + 1.96 * se_elasticity, 4)
    return out


def save_elasticity_outputs(result: ElasticityResult) -> Dict[str, str]:
    """Save coefficient table, elasticity grid, and Statsmodels summary text."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    coef_path = METRICS_DIR / "unit2_glm_coefficients.csv"
    grid_path = METRICS_DIR / "unit2_elasticity_grid.csv"
    summary_path = REPORTS_DIR / "unit2_glm_summary.txt"

    result.coefficients_table.to_csv(coef_path, index=False)
    result.elasticity_grid.to_csv(grid_path, index=False)
    summary_path.write_text(result.summary_text, encoding="utf-8")

    return {
        "coefficients_csv": str(coef_path),
        "elasticity_grid_csv": str(grid_path),
        "glm_summary_txt": str(summary_path),
    }
