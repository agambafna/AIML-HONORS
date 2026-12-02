"""Parallel dynamic-pricing simulator for flights and hotels using Numba @njit(parallel=True)."""

from __future__ import annotations

import time
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from ..config import CABIN_CONFIG, METRICS_DIR

try:
    from numba import njit, prange

    NUMBA_PARALLEL_AVAILABLE = True
except ImportError:  # pragma: no cover - environment-dependent
    NUMBA_PARALLEL_AVAILABLE = False
    prange = range  # type: ignore[assignment]


def _simulate_kernel_python(
    available_inventory: np.ndarray,
    total_capacity: np.ndarray,
    days_left: np.ndarray,
    forecast_demand: np.ndarray,
    elasticity: np.ndarray,
    historical_pace: np.ndarray,
    base_price: np.ndarray,
    min_price: np.ndarray,
    max_price: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure NumPy/Python implementation matching the parallel Numba kernel."""
    n = available_inventory.shape[0]
    suggested_prices = np.empty(n, dtype=np.float64)
    dynamic_revenues = np.empty(n, dtype=np.float64)
    baseline_revenues = np.empty(n, dtype=np.float64)

    n_grid = 17
    for i in prange(n):
        avail = available_inventory[i]
        cap = total_capacity[i] if total_capacity[i] > 1.0 else 1.0
        booked = cap - avail
        if booked < 0.0:
            booked = 0.0
        pace_ref = historical_pace[i] if historical_pace[i] > 1.0 else 1.0
        pace_delta = (booked - pace_ref) / pace_ref
        if pace_delta > 0.5:
            pace_delta = 0.5
        elif pace_delta < -0.5:
            pace_delta = -0.5

        t_urgency = 1.0 + 0.18 * (1.0 - min(max(days_left[i], 0.0), 60.0) / 60.0)
        b_price = base_price[i] if base_price[i] > 1.0 else 1.0
        elast = elasticity[i]
        f_demand = forecast_demand[i] if forecast_demand[i] > 0.0 else 0.0

        # Baseline expected revenue at current base price
        base_demand = f_demand * (1.0 + 0.15 * pace_delta) * t_urgency
        base_sold = base_demand if base_demand < avail else avail
        baseline_revenues[i] = b_price * base_sold

        best_price = b_price
        if best_price < min_price[i]:
            best_price = min_price[i]
        elif best_price > max_price[i]:
            best_price = max_price[i]
        best_rev = -1.0

        # Grid search candidate multipliers from 0.72 to 1.44
        for g in range(n_grid):
            mult = 0.72 + g * 0.045
            cand_price = b_price * mult
            if cand_price < min_price[i]:
                cand_price = min_price[i]
            elif cand_price > max_price[i]:
                cand_price = max_price[i]

            price_ratio = cand_price / b_price
            if price_ratio < 0.25:
                price_ratio = 0.25
            cand_demand = f_demand * (price_ratio ** elast) * (1.0 + 0.15 * pace_delta) * t_urgency
            sold = cand_demand if cand_demand < avail else avail
            rev = cand_price * sold
            if rev > best_rev:
                best_rev = rev
                best_price = cand_price

        suggested_prices[i] = best_price
        dynamic_revenues[i] = best_rev

    return suggested_prices, dynamic_revenues, baseline_revenues


if NUMBA_PARALLEL_AVAILABLE:
    _simulate_kernel_numba = njit(parallel=True)(_simulate_kernel_python)
else:  # pragma: no cover - fallback when numba is unavailable
    _simulate_kernel_numba = _simulate_kernel_python


def prepare_simulation_inputs(
    flight_snapshots: pd.DataFrame,
    hotel_bookings: pd.DataFrame,
    elasticity_grid: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build combined flight + hotel state table for the parallel pricing simulator."""
    # Map estimated elasticity by cabin from Unit II when available
    cabin_elast = {k: float(v["elasticity_base"]) for k, v in CABIN_CONFIG.items()}
    if elasticity_grid is not None and not elasticity_grid.empty:
        avg_e = elasticity_grid.groupby("cabin")["price_elasticity"].mean().to_dict()
        for k, v in avg_e.items():
            cabin_elast[str(k)] = float(v)

    flight_rows = pd.DataFrame(
        {
            "asset_type": "Flight",
            "asset_id": flight_snapshots["flight_id"].astype(str) + "-" + flight_snapshots["fare_class"].astype(str),
            "segment": flight_snapshots["cabin"].astype(str),
            "days_left": flight_snapshots["days_left"].astype(float),
            "available_inventory": flight_snapshots["available_seats"].clip(lower=1).astype(float),
            "total_capacity": flight_snapshots["cabin_capacity"].clip(lower=1).astype(float),
            "forecast_demand": (flight_snapshots["bookings"] * 1.35).clip(lower=1.0).astype(float),
            "elasticity": flight_snapshots["cabin"].map(cabin_elast).fillna(-1.2).astype(float),
            "historical_pace": flight_snapshots["historical_booking_pace"].clip(lower=1.0).astype(float),
            "base_price": flight_snapshots["fare"].astype(float),
            "min_price": (flight_snapshots["fare"] * 0.70).round(2),
            "max_price": (flight_snapshots["fare"] * 1.50).round(2),
        }
    )

    room_elast = {"Standard": -1.35, "Deluxe": -1.05, "Suite": -0.75}
    hotel_rows = pd.DataFrame(
        {
            "asset_type": "Hotel",
            "asset_id": hotel_bookings["hotel_id"].astype(str) + "-" + hotel_bookings["room_type"].astype(str),
            "segment": hotel_bookings["room_type"].astype(str),
            "days_left": hotel_bookings["days_left"].astype(float),
            "available_inventory": hotel_bookings["available_rooms"].clip(lower=1).astype(float),
            "total_capacity": hotel_bookings["room_capacity"].clip(lower=1).astype(float),
            "forecast_demand": (hotel_bookings["reservations"] * 1.25).clip(lower=1.0).astype(float),
            "elasticity": hotel_bookings["room_type"].map(room_elast).fillna(-1.1).astype(float),
            "historical_pace": (hotel_bookings["room_capacity"] * 0.55).astype(float),
            "base_price": hotel_bookings["room_price"].astype(float),
            "min_price": (hotel_bookings["room_price"] * 0.75).round(2),
            "max_price": (hotel_bookings["room_price"] * 1.45).round(2),
        }
    )

    return pd.concat([flight_rows, hotel_rows], ignore_index=True)


def run_parallel_pricing_simulator(
    flight_snapshots: pd.DataFrame,
    hotel_bookings: pd.DataFrame,
    elasticity_grid: pd.DataFrame | None = None,
) -> Dict[str, object]:
    """Execute the parallel dynamic-pricing simulator across all flight and hotel assets."""
    sim_inputs = prepare_simulation_inputs(flight_snapshots, hotel_bookings, elasticity_grid)

    args = (
        sim_inputs["available_inventory"].to_numpy(dtype=np.float64),
        sim_inputs["total_capacity"].to_numpy(dtype=np.float64),
        sim_inputs["days_left"].to_numpy(dtype=np.float64),
        sim_inputs["forecast_demand"].to_numpy(dtype=np.float64),
        sim_inputs["elasticity"].to_numpy(dtype=np.float64),
        sim_inputs["historical_pace"].to_numpy(dtype=np.float64),
        sim_inputs["base_price"].to_numpy(dtype=np.float64),
        sim_inputs["min_price"].to_numpy(dtype=np.float64),
        sim_inputs["max_price"].to_numpy(dtype=np.float64),
    )

    # Warm-up compile on first 16 elements if Numba is active
    t_warm = time.perf_counter()
    _ = _simulate_kernel_numba(*(arr[:16] for arr in args))
    warmup_sec = time.perf_counter() - t_warm

    t_start = time.perf_counter()
    suggested_prices, dyn_rev, base_rev = _simulate_kernel_numba(*args)
    exec_sec = time.perf_counter() - t_start

    out_df = sim_inputs.copy()
    out_df["suggested_price"] = np.round(suggested_prices, 2)
    out_df["dynamic_expected_revenue"] = np.round(dyn_rev, 2)
    out_df["baseline_expected_revenue"] = np.round(base_rev, 2)
    out_df["revenue_lift_pct"] = np.round(
        ((out_df["dynamic_expected_revenue"] - out_df["baseline_expected_revenue"])
         / np.maximum(1.0, out_df["baseline_expected_revenue"]))
        * 100.0,
        2,
    )

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    sim_csv = METRICS_DIR / "unit4_simulator_results.csv"
    out_df.to_csv(sim_csv, index=False)

    total_base = float(out_df["baseline_expected_revenue"].sum())
    total_dyn = float(out_df["dynamic_expected_revenue"].sum())
    lift_pct = round(((total_dyn - total_base) / max(1.0, total_base)) * 100.0, 2)

    return {
        "numba_parallel_available": NUMBA_PARALLEL_AVAILABLE,
        "assets_simulated": len(out_df),
        "flight_assets": int((out_df["asset_type"] == "Flight").sum()),
        "hotel_assets": int((out_df["asset_type"] == "Hotel").sum()),
        "warmup_sec": round(warmup_sec, 6),
        "execution_sec": round(exec_sec, 6),
        "total_baseline_revenue": round(total_base, 2),
        "total_dynamic_revenue": round(total_dyn, 2),
        "overall_revenue_lift_pct": lift_pct,
        "results_df": out_df,
        "results_csv": str(sim_csv),
    }
