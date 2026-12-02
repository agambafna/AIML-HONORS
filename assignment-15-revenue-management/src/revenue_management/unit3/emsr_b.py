"""EMSR-b (Expected Marginal Seat Revenue-b) airline seat protection engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..config import FARE_CLASSES, METRICS_DIR
from .numpy_engine import compute_grouped_cabin_max_with_reduceat


@dataclass
class EMSRbResult:
    """Detailed EMSR-b optimization outputs for a flight."""

    flight_id: str
    route: str
    aircraft_capacity: int
    fare_table: pd.DataFrame
    bid_price_by_remaining_seat: np.ndarray
    cabin_peak_bid_prices: np.ndarray
    expected_total_revenue: float


def compute_emsr_b_for_flight(
    flight_id: str,
    route: str,
    aircraft_capacity: int,
    fares: np.ndarray,
    mean_demands: np.ndarray,
    std_demands: np.ndarray,
    fare_codes: List[str],
    cabin_names: List[str],
) -> EMSRbResult:
    """Run Belobaba's EMSR-b algorithm across nested fare classes ordered high->low.

    Assumptions:
    - Fare classes j = 0..m-1 are sorted strictly in descending order of fare.
    - Demand D_j for each fare class follows Normal(mean_j, std_j^2) independently.
    - Protection levels y_k protect combined demand of classes 0..k from class k+1.
    - Protection levels and booking limits are validated to stay within [0, capacity].
    """
    m = len(fares)
    if m == 0 or len(mean_demands) != m or len(std_demands) != m:
        raise ValueError("Fare, mean_demands, and std_demands arrays must share the same positive length.")
    if aircraft_capacity <= 0:
        raise ValueError("aircraft_capacity must be positive.")

    # Ensure strictly descending order by fare
    order = np.argsort(-fares)
    fares_ord = np.asarray(fares[order], dtype=np.float64)
    mu_ord = np.maximum(0.05, np.asarray(mean_demands[order], dtype=np.float64))
    sigma_ord = np.maximum(0.05, np.asarray(std_demands[order], dtype=np.float64))
    codes_ord = [fare_codes[i] for i in order]
    cabins_ord = [cabin_names[i] for i in order]

    cumulative_mu = np.cumsum(mu_ord)
    cumulative_sigma = np.sqrt(np.cumsum(sigma_ord ** 2))
    weighted_avg_fare = np.cumsum(mu_ord * fares_ord) / np.maximum(cumulative_mu, 1e-9)

    protection_levels = np.zeros(m, dtype=int)
    # Compute joint protection level y_k protecting classes 0..k against class k+1
    for k in range(m - 1):
        ratio = np.clip(fares_ord[k + 1] / max(weighted_avg_fare[k], 1e-9), 1e-6, 1.0 - 1e-6)
        raw_y = cumulative_mu[k] + cumulative_sigma[k] * norm.ppf(1.0 - ratio)
        # Enforce non-decreasing nested protection and physical aircraft capacity limit
        prev_y = protection_levels[k - 1] if k > 0 else 0
        y_k = int(np.clip(np.round(raw_y), prev_y, aircraft_capacity))
        protection_levels[k] = y_k

    # Final protection level spans full capacity for accounting completeness
    protection_levels[-1] = aircraft_capacity

    # Booking limits: top class gets full capacity; lower class j gets capacity - y_{j-1}
    booking_limits = np.empty(m, dtype=int)
    booking_limits[0] = aircraft_capacity
    for j in range(1, m):
        booking_limits[j] = max(0, aircraft_capacity - protection_levels[j - 1])

    # Vectorized bid price vector across remaining seats r = 1..aircraft_capacity
    seat_positions = np.arange(1, aircraft_capacity + 1, dtype=np.float64)  # shape (C,)
    # Broadcast (m, 1) against (1, C): P(aggregate demand 0..k >= seat r) * weighted_avg_fare[k]
    survival_probs = norm.sf(
        seat_positions[None, :],
        loc=cumulative_mu[:, None],
        scale=cumulative_sigma[:, None],
    )
    emsr_matrix = weighted_avg_fare[:, None] * survival_probs  # shape (m, C)

    # Identify cabin group boundaries for meaningful np.maximum.reduceat()
    cabin_starts: List[int] = [0]
    for idx in range(1, m):
        if cabins_ord[idx] != cabins_ord[idx - 1]:
            cabin_starts.append(idx)
    cabin_peak_bid_prices = compute_grouped_cabin_max_with_reduceat(
        emsr_matrix,
        np.asarray(cabin_starts, dtype=np.int64),
    )

    # Overall flight bid price at remaining seat r is the maximum expected marginal revenue across buckets
    bid_price_curve = np.round(emsr_matrix.max(axis=0), 2)

    # Simulate standard low-to-high fare class arrival against nested booking limits
    expected_sold = np.zeros(m, dtype=np.float64)
    sold_below = 0.0
    for j in range(m - 1, -1, -1):
        avail_for_j = max(0.0, float(booking_limits[j]) - sold_below)
        sold_j = min(float(mu_ord[j]), avail_for_j)
        expected_sold[j] = sold_j
        sold_below += sold_j
    expected_rev_per_class = expected_sold * fares_ord

    fare_table = pd.DataFrame(
        {
            "flight_id": flight_id,
            "route": route,
            "fare_class": codes_ord,
            "cabin": cabins_ord,
            "fare": np.round(fares_ord, 2),
            "expected_demand": np.round(mu_ord, 2),
            "demand_std": np.round(sigma_ord, 2),
            "cumulative_demand": np.round(cumulative_mu, 2),
            "weighted_avg_fare": np.round(weighted_avg_fare, 2),
            "protection_level": protection_levels,
            "booking_limit": booking_limits,
            "bid_price_at_half_load": np.round(emsr_matrix[:, aircraft_capacity // 2], 2),
            "expected_revenue": np.round(expected_rev_per_class, 2),
        }
    )

    return EMSRbResult(
        flight_id=flight_id,
        route=route,
        aircraft_capacity=aircraft_capacity,
        fare_table=fare_table,
        bid_price_by_remaining_seat=bid_price_curve,
        cabin_peak_bid_prices=np.round(cabin_peak_bid_prices, 2),
        expected_total_revenue=round(float(expected_rev_per_class.sum()), 2),
    )


def run_emsr_b_across_fleet(snapshots_df: pd.DataFrame, max_flights: int = 18) -> Dict[str, object]:
    """Compute EMSR-b protection levels and booking limits across representative flights."""
    df = snapshots_df.copy()
    unique_flights = df[["flight_id", "route", "aircraft_capacity"]].drop_duplicates(subset=["flight_id"])
    n_routes = max(1, unique_flights["route"].nunique())
    per_route = max(1, max_flights // n_routes)
    flight_meta = unique_flights.groupby("route", group_keys=False).head(per_route).head(max_flights)

    # Estimate per-departure demand per (route, fare_class) normalized to realistic ~1.10x load demand
    # because snapshots_df records unconstrained synthetic sampling volume across checkpoints.
    flight_class_totals = (
        df.groupby(["flight_id", "route", "fare_class", "cabin"], as_index=False)
        .agg(
            mean_period_bookings=("bookings", "mean"),
            avg_fare=("fare", "mean"),
        )
    )
    route_stats = (
        flight_class_totals.groupby(["route", "fare_class", "cabin"], as_index=False)
        .agg(
            raw_demand=("mean_period_bookings", "mean"),
            std_demand=("mean_period_bookings", "std"),
            mean_fare=("avg_fare", "mean"),
        )
    )
    # Convert class demand shares to realistic flight-level counts around ~195 total unconstrained requests
    route_totals = route_stats.groupby("route")["raw_demand"].transform("sum").clip(lower=1.0)
    route_stats["mean_demand"] = (route_stats["raw_demand"] / route_totals) * 195.0
    route_stats["std_demand"] = (
        route_stats["std_demand"].fillna(route_stats["raw_demand"] * 0.25) / route_totals
    ) * 195.0
    route_stats["std_demand"] = route_stats["std_demand"].clip(lower=1.5)

    class_order = {str(fc["code"]): i for i, fc in enumerate(FARE_CLASSES)}
    results: List[EMSRbResult] = []
    tables: List[pd.DataFrame] = []

    for _, f_row in flight_meta.iterrows():
        f_id = str(f_row["flight_id"])
        route = str(f_row["route"])
        cap = int(f_row["aircraft_capacity"])
        r_df = route_stats[route_stats["route"] == route].copy()
        r_df["rank"] = r_df["fare_class"].map(class_order)
        r_df = r_df.sort_values("rank")

        scale = (cap * 1.12) / 195.0
        res = compute_emsr_b_for_flight(
            flight_id=f_id,
            route=route,
            aircraft_capacity=cap,
            fares=r_df["mean_fare"].to_numpy(dtype=float),
            mean_demands=r_df["mean_demand"].to_numpy(dtype=float) * scale,
            std_demands=r_df["std_demand"].to_numpy(dtype=float) * scale,
            fare_codes=r_df["fare_class"].astype(str).tolist(),
            cabin_names=r_df["cabin"].astype(str).tolist(),
        )
        results.append(res)
        tables.append(res.fare_table)

    combined_table = pd.concat(tables, ignore_index=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    combined_path = METRICS_DIR / "unit3_emsr_b_summary.csv"
    combined_table.to_csv(combined_path, index=False)

    return {
        "flight_results": results,
        "summary_table": combined_table,
        "summary_csv": str(combined_path),
    }
