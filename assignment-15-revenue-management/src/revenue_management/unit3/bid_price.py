"""Dynamic bid-price matrix generation across flights, fare classes, periods, and capacities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

from ..config import CABIN_CONFIG, FARE_CLASSES, METRICS_DIR, SNAPSHOT_DAYS_LEFT
from .emsr_b import EMSRbResult


@dataclass
class BidPriceMatrixResult:
    """Multi-dimensional bid-price tensor and flat summary DataFrame."""

    flight_ids: List[str]
    fare_classes: List[str]
    cabin_classes: List[str]
    days_left: List[int]
    capacity_levels: np.ndarray
    # Tensor shape: (n_flights, n_fare_classes, n_days_left, n_capacity_levels)
    bid_price_tensor: np.ndarray
    acceptance_mask: np.ndarray
    summary_df: pd.DataFrame


def build_dynamic_bid_price_matrix(
    emsr_results: List[EMSRbResult],
    days_left_grid: List[int] = SNAPSHOT_DAYS_LEFT,
    capacity_fractions: np.ndarray = np.array([0.10, 0.25, 0.50, 0.75, 0.90]),
) -> BidPriceMatrixResult:
    """Generate 4D bid-price matrix using NumPy broadcasting across flight/class/time/capacity."""
    if not emsr_results:
        raise ValueError("emsr_results cannot be empty.")

    flight_ids = [r.flight_id for r in emsr_results]
    fare_classes = [str(fc["code"]) for fc in FARE_CLASSES]
    cabin_classes = [str(fc["cabin"]) for fc in FARE_CLASSES]
    n_flights = len(emsr_results)
    n_classes = len(fare_classes)
    n_days = len(days_left_grid)
    n_caps = len(capacity_fractions)

    # Base flight x fare matrix: shape (n_flights, n_classes)
    fare_matrix = np.zeros((n_flights, n_classes), dtype=np.float64)
    # Base capacity bid prices per flight & remaining capacity fraction: shape (n_flights, n_caps)
    base_bid_cap = np.zeros((n_flights, n_caps), dtype=np.float64)

    for f_idx, res in enumerate(emsr_results):
        ft = res.fare_table.set_index("fare_class")
        for c_idx, code in enumerate(fare_classes):
            fare_matrix[f_idx, c_idx] = float(ft.loc[code, "fare"])
        seat_indices = np.clip(
            np.round(res.aircraft_capacity * capacity_fractions).astype(int) - 1,
            0,
            res.aircraft_capacity - 1,
        )
        base_bid_cap[f_idx, :] = res.bid_price_by_remaining_seat[seat_indices]

    # Time pressure multiplier by days_left: shape (1, 1, n_days, 1)
    days_arr = np.asarray(days_left_grid, dtype=np.float64)
    time_factor = (1.0 + 0.22 * (1.0 - days_arr / 60.0))[None, None, :, None]

    # Cabin elasticity adjustment: less elastic cabins carry slightly firmer shadow price floor
    cabin_weights = np.array(
        [1.0 + 0.08 * (1.5 + float(CABIN_CONFIG[c]["elasticity_base"])) for c in cabin_classes],
        dtype=np.float64,
    )[None, :, None, None]

    # Broadcast (F, 1, 1, K) * (1, C, 1, 1) * (1, 1, T, 1) -> (F, C, T, K)
    bid_tensor = np.round(base_bid_cap[:, None, None, :] * cabin_weights * time_factor, 2)
    # Acceptance decision: fare >= bid_price (broadcasting (F, C, 1, 1) >= (F, C, T, K))
    acceptance_mask = fare_matrix[:, :, None, None] >= bid_tensor

    # Build readable tabular summary for reporting and CSV export
    rows: List[Dict[str, object]] = []
    for f_idx, res in enumerate(emsr_results):
        for c_idx, code in enumerate(fare_classes):
            for t_idx, d_left in enumerate(days_left_grid):
                for k_idx, frac in enumerate(capacity_fractions):
                    if d_left in (30, 14, 7, 1) and frac in (0.25, 0.50, 0.90):
                        rem_seats = int(round(res.aircraft_capacity * frac))
                        rows.append(
                            {
                                "flight_id": res.flight_id,
                                "route": res.route,
                                "fare_class": code,
                                "cabin": cabin_classes[c_idx],
                                "days_left": int(d_left),
                                "remaining_capacity_pct": int(round(frac * 100)),
                                "remaining_seats": rem_seats,
                                "quoted_fare": round(float(fare_matrix[f_idx, c_idx]), 2),
                                "bid_price": float(bid_tensor[f_idx, c_idx, t_idx, k_idx]),
                                "accept_booking": bool(acceptance_mask[f_idx, c_idx, t_idx, k_idx]),
                            }
                        )

    summary_df = pd.DataFrame(rows)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(METRICS_DIR / "unit3_bid_price_matrix.csv", index=False)

    return BidPriceMatrixResult(
        flight_ids=flight_ids,
        fare_classes=fare_classes,
        cabin_classes=cabin_classes,
        days_left=days_left_grid,
        capacity_levels=capacity_fractions,
        bid_price_tensor=bid_tensor,
        acceptance_mask=acceptance_mask,
        summary_df=summary_df,
    )
