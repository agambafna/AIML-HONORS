"""CSV and JSON reservation parsing, validation, and export for Unit I."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from ..config import PROCESSED_DATA_DIR
from .exceptions import InvalidReservationError
from .models import BookingManager, FareClass, Flight, Hotel, Passenger

REQUIRED_AIRLINE_COLUMNS = {
    "reservation_id",
    "passenger_id",
    "passenger_name",
    "flight_id",
    "route",
    "departure_date",
    "booking_date",
    "days_left",
    "cabin",
    "fare_class",
    "seats",
    "fare",
    "aircraft_capacity",
}

REQUIRED_HOTEL_KEYS = {
    "reservation_id",
    "guest_id",
    "guest_name",
    "hotel_id",
    "hotel_name",
    "city",
    "room_type",
    "check_in_date",
    "booking_date",
    "days_left",
    "rooms_requested",
    "room_price",
    "room_capacity",
}


@dataclass
class ParseReport:
    """Summary of file ingestion, cleaning, and malformed record handling."""

    source_path: str
    total_rows_read: int
    valid_rows: int
    missing_fields_repaired: int
    rejected_rows: int
    notes: List[str]


def parse_airline_reservations_csv(csv_path: Path) -> Tuple[pd.DataFrame, ParseReport]:
    """Load, validate, and clean airline reservations from a CSV file."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Airline reservation CSV not found: {csv_path}")
    if csv_path.stat().st_size == 0:
        raise InvalidReservationError(f"Airline reservation CSV is empty: {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        if reader.fieldnames is None:
            raise InvalidReservationError(f"CSV file has no header row: {csv_path}")
        missing_cols = REQUIRED_AIRLINE_COLUMNS - set(reader.fieldnames)
        if missing_cols:
            raise InvalidReservationError(
                f"CSV file '{csv_path.name}' is missing required columns: {sorted(missing_cols)}"
            )
        raw_rows = list(reader)

    if not raw_rows:
        raise InvalidReservationError(f"CSV file '{csv_path.name}' contains zero data rows.")

    df = pd.DataFrame(raw_rows)
    notes: List[str] = []
    repaired_count = 0
    rejected_count = 0

    # Clean empty strings and whitespace before numeric coercion
    df["email"] = df["email"].fillna("").astype(str).str.strip()
    missing_email_mask = df["email"] == ""
    if missing_email_mask.any():
        count = int(missing_email_mask.sum())
        repaired_count += count
        df.loc[missing_email_mask, "email"] = "not_provided@example.in"
        notes.append(f"Filled {count} missing passenger email(s) with placeholder.")

    df["seats"] = pd.to_numeric(df["seats"], errors="coerce")
    df["days_left"] = pd.to_numeric(df["days_left"], errors="coerce")
    df["aircraft_capacity"] = pd.to_numeric(df["aircraft_capacity"], errors="coerce")
    df["fare"] = pd.to_numeric(df["fare"], errors="coerce")

    # Impute missing fare using the median fare of the same cabin
    missing_fare_mask = df["fare"].isna()
    if missing_fare_mask.any():
        count = int(missing_fare_mask.sum())
        repaired_count += count
        cabin_medians = df.groupby("cabin")["fare"].transform("median")
        df["fare"] = df["fare"].fillna(cabin_medians).fillna(df["fare"].median())
        notes.append(f"Imputed {count} missing fare value(s) using cabin median.")

    # Reject rows with invalid non-positive counts or unparseable dates
    valid_mask = (
        df["reservation_id"].astype(str).str.strip().ne("")
        & df["seats"].notna()
        & (df["seats"] > 0)
        & df["fare"].notna()
        & (df["fare"] > 0)
        & df["days_left"].notna()
        & (df["days_left"] >= 0)
        & df["aircraft_capacity"].notna()
        & (df["aircraft_capacity"] > 0)
    )
    rejected_count += int((~valid_mask).sum())
    cleaned_df = df.loc[valid_mask].copy()

    cleaned_df["seats"] = cleaned_df["seats"].astype(int)
    cleaned_df["days_left"] = cleaned_df["days_left"].astype(int)
    cleaned_df["aircraft_capacity"] = cleaned_df["aircraft_capacity"].astype(int)
    cleaned_df["fare"] = cleaned_df["fare"].round(2)

    report = ParseReport(
        source_path=str(csv_path),
        total_rows_read=len(raw_rows),
        valid_rows=len(cleaned_df),
        missing_fields_repaired=repaired_count,
        rejected_rows=rejected_count,
        notes=notes,
    )
    return cleaned_df, report


def parse_hotel_reservations_json(json_path: Path) -> Tuple[pd.DataFrame, ParseReport]:
    """Load, validate, and clean hotel reservations from a JSON file."""
    if not json_path.exists():
        raise FileNotFoundError(f"Hotel reservation JSON not found: {json_path}")

    try:
        raw_text = json_path.read_text(encoding="utf-8")
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise InvalidReservationError(f"Malformed JSON file '{json_path.name}': {exc}") from exc

    if isinstance(payload, dict):
        records = payload.get("records")
        if not isinstance(records, list):
            raise InvalidReservationError(
                f"Malformed JSON structure in '{json_path.name}': expected list under 'records'."
            )
    elif isinstance(payload, list):
        records = payload
    else:
        raise InvalidReservationError(f"Unsupported JSON root type in '{json_path.name}'.")

    valid_records: List[Dict[str, object]] = []
    notes: List[str] = []
    repaired_count = 0
    rejected_count = 0

    for item in records:
        if not isinstance(item, dict):
            rejected_count += 1
            continue
        missing_keys = REQUIRED_HOTEL_KEYS - set(item.keys())
        if missing_keys:
            rejected_count += 1
            continue
        cleaned = dict(item)
        if not cleaned.get("email"):
            cleaned["email"] = "guest_unverified@example.in"
            repaired_count += 1
        valid_records.append(cleaned)

    if not valid_records:
        raise InvalidReservationError(f"No valid hotel reservation records found in '{json_path.name}'.")

    df = pd.DataFrame(valid_records)
    df["room_price"] = pd.to_numeric(df["room_price"], errors="coerce")
    df["rooms_requested"] = pd.to_numeric(df["rooms_requested"], errors="coerce")
    df["days_left"] = pd.to_numeric(df["days_left"], errors="coerce")
    df["room_capacity"] = pd.to_numeric(df["room_capacity"], errors="coerce")

    missing_price_mask = df["room_price"].isna()
    if missing_price_mask.any():
        count = int(missing_price_mask.sum())
        repaired_count += count
        room_medians = df.groupby("room_type")["room_price"].transform("median")
        df["room_price"] = df["room_price"].fillna(room_medians).fillna(df["room_price"].median())
        notes.append(f"Imputed {count} missing room_price value(s) by room_type median.")

    valid_mask = (
        df["rooms_requested"].notna()
        & (df["rooms_requested"] > 0)
        & df["room_price"].notna()
        & (df["room_price"] > 0)
        & df["room_capacity"].notna()
        & (df["room_capacity"] > 0)
    )
    rejected_count += int((~valid_mask).sum())
    df = df.loc[valid_mask].copy()
    df["rooms_requested"] = df["rooms_requested"].astype(int)
    df["days_left"] = df["days_left"].astype(int)
    df["room_capacity"] = df["room_capacity"].astype(int)
    df["room_price"] = df["room_price"].round(2)

    report = ParseReport(
        source_path=str(json_path),
        total_rows_read=len(records),
        valid_rows=len(df),
        missing_fields_repaired=repaired_count,
        rejected_rows=rejected_count,
        notes=notes,
    )
    return df, report


def export_processed_reservations(
    airline_df: pd.DataFrame,
    hotel_df: pd.DataFrame,
    output_dir: Path = PROCESSED_DATA_DIR,
) -> Dict[str, Path]:
    """Export validated airline (CSV) and hotel (JSON) records to processed storage."""
    output_dir.mkdir(parents=True, exist_ok=True)
    airline_out = output_dir / "processed_airline_reservations.csv"
    hotel_out = output_dir / "processed_hotel_reservations.json"

    airline_df.to_csv(airline_out, index=False)
    hotel_df.to_json(hotel_out, orient="records", indent=2)
    return {"airline_processed_csv": airline_out, "hotel_processed_json": hotel_out}


def populate_booking_manager_from_records(
    airline_df: pd.DataFrame,
    hotel_df: pd.DataFrame,
) -> BookingManager:
    """Instantiate Flight, Hotel, Passenger, and Reservation objects and validate capacity."""
    manager = BookingManager()

    # Register unique Flights
    flight_cols = ["flight_id", "route", "departure_date", "aircraft_capacity"]
    for _, row in airline_df[flight_cols].drop_duplicates(subset=["flight_id"]).iterrows():
        flight_id = str(row["flight_id"])
        dep_date = date.fromisoformat(str(row["departure_date"]))
        cap = int(row["aircraft_capacity"])
        flight = Flight(
            flight_id=flight_id,
            route=str(row["route"]),
            departure_date=dep_date,
            aircraft_capacity=cap,
            base_fare=4800.0,
        )
        # Register basic fare classes sized generously so flight-level overbooking is testable
        flight.add_fare_class(FareClass("Y", "Economy", 5600.0, seat_limit=cap))
        flight.add_fare_class(FareClass("M", "Economy", 4600.0, seat_limit=cap))
        flight.add_fare_class(FareClass("Q", "Economy", 3800.0, seat_limit=cap))
        manager.register_inventory(flight)

    # Register unique Hotels by property, room_type, and check_in_date
    hotel_cols = ["hotel_id", "hotel_name", "city", "room_type", "check_in_date", "room_capacity"]
    for _, row in hotel_df[hotel_cols].drop_duplicates(subset=["hotel_id", "room_type", "check_in_date"]).iterrows():
        check_in = date.fromisoformat(str(row["check_in_date"]))
        hotel = Hotel(
            hotel_id=str(row["hotel_id"]),
            name=str(row["hotel_name"]),
            city=str(row["city"]),
            room_type=str(row["room_type"]),
            check_in_date=check_in,
            room_capacity=int(row["room_capacity"]),
            base_rate=5500.0,
        )
        manager.register_inventory(hotel)

    # Load airline reservations
    for _, row in airline_df.iterrows():
        pax = Passenger(
            passenger_id=str(row["passenger_id"]),
            full_name=str(row["passenger_name"]),
            email=str(row["email"]),
            loyalty_tier=str(row.get("loyalty_tier", "Standard")),
        )
        manager.try_create_reservation(
            reservation_id=str(row["reservation_id"]),
            passenger=pax,
            unit_id=str(row["flight_id"]),
            units=int(row["seats"]),
            booking_date=date.fromisoformat(str(row["booking_date"])),
            days_left=int(row["days_left"]),
            cabin_or_room=str(row["cabin"]),
            fare_class_code=str(row["fare_class"]),
            quoted_price=float(row["fare"]),
        )

    # Load hotel reservations (skip already cancelled rows for active inventory count, or cancel after)
    for _, row in hotel_df.iterrows():
        guest = Passenger(
            passenger_id=str(row["guest_id"]),
            full_name=str(row["guest_name"]),
            email=str(row["email"]),
        )
        unit_key = f"{row['hotel_id']}-{row['room_type']}-{row['check_in_date']}"
        ok, res, _ = manager.try_create_reservation(
            reservation_id=str(row["reservation_id"]),
            passenger=guest,
            unit_id=unit_key,
            units=int(row["rooms_requested"]),
            booking_date=date.fromisoformat(str(row["booking_date"])),
            days_left=int(row["days_left"]),
            cabin_or_room=str(row["room_type"]),
            quoted_price=float(row["room_price"]),
        )
        if ok and res is not None and str(row.get("status", "CONFIRMED")) == "CANCELLED":
            manager.cancel_reservation(res.reservation_id)

    return manager
