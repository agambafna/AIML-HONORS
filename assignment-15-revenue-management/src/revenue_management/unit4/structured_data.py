"""NumPy structured arrays for compact tabular booking snapshot storage."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

BOOKING_SNAPSHOT_DTYPE = np.dtype(
    [
        ("flight_id", "U12"),
        ("route", "U10"),
        ("cabin", "U18"),
        ("fare_class", "U4"),
        ("fare", "f8"),
        ("booking_date", "U12"),
        ("days_left", "i4"),
        ("booking_count", "i4"),
        ("available_seats", "i4"),
    ]
)


def dataframe_to_structured_array(df: pd.DataFrame) -> np.ndarray:
    """Convert historical booking snapshot DataFrame into a typed NumPy structured array."""
    n_rows = len(df)
    arr = np.empty(n_rows, dtype=BOOKING_SNAPSHOT_DTYPE)
    arr["flight_id"] = df["flight_id"].astype(str).to_numpy()
    arr["route"] = df["route"].astype(str).to_numpy()
    arr["cabin"] = df["cabin"].astype(str).to_numpy()
    arr["fare_class"] = df["fare_class"].astype(str).to_numpy()
    arr["fare"] = pd.to_numeric(df["fare"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    arr["booking_date"] = df["booking_date"].astype(str).str.slice(0, 10).to_numpy()
    arr["days_left"] = pd.to_numeric(df["days_left"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
    arr["booking_count"] = pd.to_numeric(df["bookings"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
    arr["available_seats"] = (
        pd.to_numeric(df["available_seats"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
    )
    return arr


def summarize_structured_array(arr: np.ndarray) -> Dict[str, object]:
    """Demonstrate field-level filtering, sorting, and vectorized aggregations."""
    if arr.size == 0:
        raise ValueError("Structured array cannot be empty.")

    # Vectorized field-level revenue calculation
    line_revenue = arr["fare"] * arr["booking_count"]

    # Boolean mask over structured fields
    late_economy_mask = (arr["cabin"] == "Economy") & (arr["days_left"] <= 7)
    late_economy = arr[late_economy_mask]

    # Sort by days_left ascending, then fare descending (via negative proxy or two-key sort)
    sorted_by_days = np.sort(arr, order=["days_left", "fare"])

    route_revenues: Dict[str, float] = {}
    for route in np.unique(arr["route"]):
        mask = arr["route"] == route
        route_revenues[str(route)] = round(float(np.sum(line_revenue[mask])), 2)

    return {
        "record_count": int(arr.size),
        "itemsize_bytes": int(arr.dtype.itemsize),
        "total_bytes": int(arr.nbytes),
        "total_revenue": round(float(np.sum(line_revenue)), 2),
        "late_economy_records": int(late_economy.size),
        "late_economy_avg_fare": round(float(np.mean(late_economy["fare"])), 2) if late_economy.size else 0.0,
        "earliest_sorted_days_left": int(sorted_by_days[0]["days_left"]),
        "route_revenues": route_revenues,
    }
