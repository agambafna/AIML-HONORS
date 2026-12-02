"""Pandas data processing, merge_asof alignment, and booking-pace triangles."""

from __future__ import annotations

from typing import Dict, Tuple

import pandas as pd

from ..config import PROCESSED_DATA_DIR
from .models import BookingCurve


def clean_and_prepare_snapshots(snapshots_df: pd.DataFrame) -> pd.DataFrame:
    """Clean historical flight snapshot DataFrame using Pandas operations."""
    df = snapshots_df.copy()

    # Handle any missing values gracefully
    df["fare"] = pd.to_numeric(df["fare"], errors="coerce")
    df["bookings"] = pd.to_numeric(df["bookings"], errors="coerce")
    df["fare"] = df["fare"].fillna(df.groupby(["route", "cabin"])["fare"].transform("median"))
    df["bookings"] = df["bookings"].fillna(1).clip(lower=1).astype(int)

    df["departure_date"] = pd.to_datetime(df["departure_date"])
    df["booking_date"] = pd.to_datetime(df["booking_date"])

    # Filter valid rows and sort chronologically within each flight/fare_class
    df = df[(df["fare"] > 0) & (df["days_left"] >= 0)].copy()
    df = df.sort_values(["route", "flight_id", "fare_class", "days_left"], ascending=[True, True, True, False])
    df["revenue"] = (df["fare"] * df["bookings"]).round(2)
    return df.reset_index(drop=True)


def align_reservations_with_historical_pace(
    reservations_df: pd.DataFrame,
    snapshots_df: pd.DataFrame,
) -> pd.DataFrame:
    """Use pd.merge_asof() to match reservations to the closest historical booking snapshot."""
    res = reservations_df.copy()
    res["days_left"] = pd.to_numeric(res["days_left"], errors="coerce").astype("int64")
    res = res.sort_values("days_left").reset_index(drop=True)

    # Build reference pace table per (route, cabin, days_left)
    hist = (
        snapshots_df.groupby(["route", "cabin", "days_left"], as_index=False)
        .agg(
            hist_avg_bookings=("bookings", "mean"),
            hist_avg_cumulative=("cumulative_bookings", "mean"),
            hist_avg_fare=("fare", "mean"),
            hist_booking_pace=("historical_booking_pace", "mean"),
        )
        .sort_values("days_left")
        .reset_index(drop=True)
    )
    hist["days_left"] = hist["days_left"].astype("int64")

    # merge_asof requires sorted join key ('days_left'); group exact match by ['route', 'cabin']
    aligned = pd.merge_asof(
        res,
        hist,
        on="days_left",
        by=["route", "cabin"],
        direction="nearest",
        tolerance=10,
    )
    aligned["fare_vs_hist_ratio"] = (aligned["fare"] / aligned["hist_avg_fare"]).round(3)
    return aligned


def build_booking_pace_triangles(snapshots_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Construct booking-pace triangles and chained GroupBy summaries."""
    df = clean_and_prepare_snapshots(snapshots_df)

    # Chained GroupBy summary: flight-level cumulative totals -> route/cabin/days_left averages
    pace_summary = (
        df.groupby(["route", "cabin", "departure_date", "days_left"], as_index=False)
        .agg(
            total_bookings=("bookings", "sum"),
            total_cumulative=("cumulative_bookings", "sum"),
            avg_fare=("fare", "mean"),
            total_revenue=("revenue", "sum"),
        )
        .groupby(["route", "cabin", "days_left"], as_index=False)
        .agg(
            mean_period_bookings=("total_bookings", "mean"),
            mean_cumulative_bookings=("total_cumulative", "mean"),
            mean_fare=("avg_fare", "mean"),
            mean_revenue=("total_revenue", "mean"),
        )
        .sort_values(["route", "cabin", "days_left"], ascending=[True, True, False])
    )

    # Classic Booking-Pace Triangle: rows = departure_date, columns = days_left (from 60 down to 1)
    # Using Economy on the busiest Nagpur corridor or aggregated across routes
    triangle_source = (
        df.groupby(["departure_date", "days_left"], as_index=False)["cumulative_bookings"]
        .sum()
    )
    booking_triangle = triangle_source.pivot(
        index="departure_date",
        columns="days_left",
        values="cumulative_bookings",
    )
    # Order columns descending (60 days out -> 1 day left before departure)
    ordered_cols = sorted(booking_triangle.columns, reverse=True)
    booking_triangle = booking_triangle[ordered_cols]
    booking_triangle.index = booking_triangle.index.strftime("%Y-%m-%d")

    # Route x days_left booking pace heatmap matrix
    route_pace_matrix = (
        df.groupby(["route", "days_left"], as_index=False)["cumulative_bookings"]
        .mean()
        .pivot(index="route", columns="days_left", values="cumulative_bookings")
    )
    route_pace_matrix = route_pace_matrix[sorted(route_pace_matrix.columns, reverse=True)]

    return {
        "pace_summary": pace_summary,
        "booking_triangle": booking_triangle,
        "route_pace_matrix": route_pace_matrix,
    }


def extract_sample_booking_curves(snapshots_df: pd.DataFrame, max_flights: int = 6) -> Dict[str, BookingCurve]:
    """Create OOP BookingCurve instances for top flights in the historical snapshot data."""
    df = clean_and_prepare_snapshots(snapshots_df)
    curves: Dict[str, BookingCurve] = {}
    flight_ids = list(df["flight_id"].drop_duplicates().head(max_flights))

    grouped = (
        df[df["flight_id"].isin(flight_ids)]
        .groupby(["flight_id", "aircraft_capacity", "days_left"], as_index=False)["cumulative_bookings"]
        .sum()
    )
    for flight_id, grp in grouped.groupby("flight_id"):
        cap = int(grp["aircraft_capacity"].iloc[0])
        curve = BookingCurve(resource_id=str(flight_id), physical_capacity=cap)
        for _, row in grp.iterrows():
            curve.record_snapshot(int(row["days_left"]), int(row["cumulative_bookings"]))
        curves[str(flight_id)] = curve
    return curves


def run_unit1_pandas_pipeline(
    snapshots_df: pd.DataFrame,
    airline_res_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Run cleaning, merge_asof alignment, and triangle construction and persist summaries."""
    cleaned_snapshots = clean_and_prepare_snapshots(snapshots_df)
    aligned_res = align_reservations_with_historical_pace(airline_res_df, cleaned_snapshots)
    triangles = build_booking_pace_triangles(cleaned_snapshots)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    aligned_res.to_csv(PROCESSED_DATA_DIR / "aligned_reservations.csv", index=False)
    triangles["pace_summary"].to_csv(PROCESSED_DATA_DIR / "booking_pace_summary.csv", index=False)
    triangles["booking_triangle"].to_csv(PROCESSED_DATA_DIR / "booking_triangle.csv")
    return aligned_res, triangles
