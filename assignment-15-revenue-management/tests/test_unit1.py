"""Automated tests for Unit I: OOP, OverbookingLimitError, File I/O, and Pandas."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from revenue_management.data_generator import ensure_synthetic_datasets
from revenue_management.unit1 import (
    BookingCurve,
    BookingManager,
    FareClass,
    Flight,
    Hotel,
    InvalidReservationError,
    OverbookingLimitError,
    Passenger,
    RevenueManager,
    align_reservations_with_historical_pace,
    build_booking_pace_triangles,
    parse_airline_reservations_csv,
    parse_hotel_reservations_json,
)


def test_flight_and_hotel_polymorphism_and_overbooking() -> None:
    flight = Flight(
        flight_id="RM-TEST-1",
        route="NAG-BOM",
        departure_date=date(2026, 11, 15),
        aircraft_capacity=100,
        base_fare=4500.0,
        overbooking_limit_pct=0.05,  # max bookable = 105
    )
    flight.add_fare_class(FareClass("M", "Economy", 4500.0, seat_limit=105))

    hotel = Hotel(
        hotel_id="HTL-NAG-01",
        name="Orange City Grand",
        city="Nagpur",
        room_type="Deluxe",
        check_in_date=date(2026, 11, 15),
        room_capacity=40,
        base_rate=6000.0,
        overbooking_limit_pct=0.05,  # max bookable = 42
    )

    assert flight.max_bookable_capacity() == 105
    assert hotel.max_bookable_capacity() == 42
    assert flight.calculate_dynamic_rate(days_left=2) != hotel.calculate_dynamic_rate(days_left=2)

    mgr = BookingManager()
    mgr.register_inventory(flight)
    mgr.register_inventory(hotel)

    pax = Passenger("P-1", "Riya Kulkarni", "riya@example.in", loyalty_tier="Silver")
    res = mgr.create_reservation(
        reservation_id="RES-OK-1",
        passenger=pax,
        unit_id="RM-TEST-1",
        units=103,  # within 105 overbooking limit
        booking_date=date(2026, 11, 10),
        days_left=5,
        cabin_or_room="Economy",
        fare_class_code="M",
    )
    assert res.status == "CONFIRMED"
    assert flight.booked_units == 103

    # Attempting 3 more seats -> 106 > 105 must raise OverbookingLimitError
    with pytest.raises(OverbookingLimitError) as exc_info:
        mgr.create_reservation(
            reservation_id="RES-FAIL-1",
            passenger=pax,
            unit_id="RM-TEST-1",
            units=3,
            booking_date=date(2026, 11, 12),
            days_left=3,
            cabin_or_room="Economy",
            fare_class_code="M",
        )
    assert exc_info.value.max_allowed == 105
    assert exc_info.value.requested_units == 3

    rev_mgr = RevenueManager(mgr)
    summary = rev_mgr.portfolio_summary()
    assert summary["confirmed_reservations"] == 1


def test_csv_and_json_parsing_and_malformed_handling(tmp_path: Path) -> None:
    paths = ensure_synthetic_datasets(seed=42)
    airline_df, air_report = parse_airline_reservations_csv(paths["airline_csv"])
    hotel_df, htl_report = parse_hotel_reservations_json(paths["hotel_json"])

    assert air_report.valid_rows > 100
    assert air_report.missing_fields_repaired > 0
    assert htl_report.valid_rows > 80
    assert (airline_df["fare"] > 0).all()
    assert (hotel_df["room_price"] > 0).all()

    bad_json = tmp_path / "broken.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(InvalidReservationError):
        parse_hotel_reservations_json(bad_json)

    bad_csv = tmp_path / "missing_cols.csv"
    bad_csv.write_text("reservation_id,fare\nR1,5000\n", encoding="utf-8")
    with pytest.raises(InvalidReservationError):
        parse_airline_reservations_csv(bad_csv)


def test_pandas_merge_asof_and_booking_pace_triangles() -> None:
    paths = ensure_synthetic_datasets(seed=42)
    snapshots = pd.read_csv(paths["flights_snapshots"])
    airline_df, _ = parse_airline_reservations_csv(paths["airline_csv"])

    aligned = align_reservations_with_historical_pace(airline_df, snapshots)
    assert "hist_booking_pace" in aligned.columns
    assert aligned["hist_booking_pace"].notna().all()

    triangles = build_booking_pace_triangles(snapshots)
    tri = triangles["booking_triangle"]
    assert not tri.empty
    # Columns ordered from high days_left (60) down to 1
    assert list(tri.columns)[0] > list(tri.columns)[-1]

    curve = BookingCurve("RM-101", physical_capacity=180)
    curve.record_snapshot(30, 45)
    curve.record_snapshot(7, 120)
    assert curve.pickup_between(30, 7) == 75
    assert curve.ordered_points()[0] == (30, 45)
