"""Synthetic dataset generator for airline, hospitality, and clickstream revenue data.

All datasets are 100% synthetic, deterministic (controlled by RANDOM_SEED), and
constructed with realistic economic relationships between price, lead time
(days_left), demand, inventory, and cancellation behaviour.
"""

from __future__ import annotations

import csv
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from .config import (
    CABIN_CONFIG,
    FARE_CLASSES,
    HOTEL_PROPERTIES,
    RANDOM_SEED,
    RAW_DATA_DIR,
    ROOM_TYPES,
    ROUTES,
    SNAPSHOT_DAYS_LEFT,
    SYNTHETIC_DATA_DIR,
    ensure_directories,
)


def _cabin_true_elasticity(cabin: str, days_left: int) -> float:
    """Return realistic price elasticity varying by cabin and lead time."""
    t_norm = 1.0 - min(max(days_left, 1), 60) / 60.0  # 0 at 60d out -> ~1 near departure
    if cabin == "Economy":
        return -1.65 + 0.45 * t_norm
    if cabin == "Premium Economy":
        return -1.20 + 0.30 * t_norm
    return -0.75 + 0.22 * t_norm  # Business is much less price-sensitive


def generate_flight_snapshots(
    rng: np.random.Generator,
    num_departures_per_route: int = 8,
    base_start_date: date = date(2026, 10, 1),
) -> pd.DataFrame:
    """Generate synthetic historical flight booking snapshots across routes and cabins."""
    records: List[Dict[str, object]] = []
    flight_counter = 101

    for route_info in ROUTES:
        route = str(route_info["code"])
        base_fare = float(route_info["base_fare"])
        popularity = float(route_info["popularity"])

        for dep_idx in range(num_departures_per_route):
            flight_id = f"RM-{flight_counter}"
            flight_counter += 1
            dep_date = base_start_date + timedelta(days=dep_idx * 4 + (flight_counter % 3))
            aircraft_capacity = int(rng.choice([150, 180, 210], p=[0.25, 0.50, 0.25]))
            # Demand regime factor per flight (weekend / peak vs off-peak)
            flight_demand_factor = float(rng.uniform(0.85, 1.25))

            for fc in FARE_CLASSES:
                cabin = str(fc["cabin"])
                fare_code = str(fc["code"])
                fc_mult = float(fc["fare_multiplier"])
                share = float(fc["mean_demand_share"])
                cabin_cap = max(12, int(round(aircraft_capacity * float(CABIN_CONFIG[cabin]["seat_share"]))))

                cumulative = 0
                for days_left in SNAPSHOT_DAYS_LEFT:
                    booking_date = dep_date - timedelta(days=days_left)
                    # Fare climbs as departure nears, with independent promo/yield shocks
                    # so price elasticity is cleanly identifiable separately from days_left.
                    time_multiplier = 1.0 + 0.32 * (1.0 - days_left / 60.0) ** 1.3
                    promo_shock = float(rng.lognormal(mean=0.0, sigma=0.22))
                    cabin_ref_fare = 5000.0 * float(CABIN_CONFIG[cabin]["multiplier"])
                    fare = round(base_fare * fc_mult * time_multiplier * promo_shock, 2)

                    elasticity = _cabin_true_elasticity(cabin, days_left)
                    # Smooth booking intensity over days_left (faster pickup inside 21 days)
                    urgency_boost = 0.72 * np.exp(-days_left / 22.0) + 0.28
                    base_volume = 42.0 * (0.85 + 0.25 * (popularity / 1.5)) * (0.6 + share * 2.0)
                    log_base_rate = np.log(max(8.0, base_volume * flight_demand_factor * urgency_boost))
                    log_demand = (
                        log_base_rate
                        + elasticity * np.log(fare / cabin_ref_fare)
                        + float(rng.normal(0.0, 0.12))
                    )
                    # Keep positive bookings for valid log-log observations
                    bookings = int(max(1, round(np.exp(log_demand))))
                    cumulative = min(cabin_cap + 12, cumulative + bookings)
                    available_seats = max(0, cabin_cap - cumulative)

                    records.append(
                        {
                            "is_synthetic": True,
                            "flight_id": flight_id,
                            "route": route,
                            "departure_date": dep_date.isoformat(),
                            "booking_date": booking_date.isoformat(),
                            "days_left": days_left,
                            "aircraft_capacity": aircraft_capacity,
                            "cabin_capacity": cabin_cap,
                            "cabin": cabin,
                            "fare_class": fare_code,
                            "fare": fare,
                            "bookings": bookings,
                            "cumulative_bookings": cumulative,
                            "available_seats": available_seats,
                            "refund_fee_pct": float(fc["refund_fee_pct"]),
                        }
                    )

    df = pd.DataFrame(records)
    # Historical booking pace benchmark at (route, cabin, days_left)
    pace_ref = (
        df.groupby(["route", "cabin", "days_left"], as_index=False)["cumulative_bookings"]
        .mean()
        .rename(columns={"cumulative_bookings": "historical_booking_pace"})
    )
    pace_ref["historical_booking_pace"] = pace_ref["historical_booking_pace"].round(2)
    df = df.merge(pace_ref, on=["route", "cabin", "days_left"], how="left")
    return df


def generate_hotel_bookings(
    rng: np.random.Generator,
    num_dates: int = 12,
    base_start_date: date = date(2026, 10, 1),
) -> pd.DataFrame:
    """Generate synthetic hotel room booking and cancellation records."""
    records: List[Dict[str, object]] = []
    for prop in HOTEL_PROPERTIES:
        hotel_id = str(prop["hotel_id"])
        hotel_name = str(prop["name"])
        city = str(prop["city"])
        total_rooms = int(prop["rooms"])
        base_rate = float(prop["base_rate"])

        for dt_idx in range(num_dates):
            check_in = base_start_date + timedelta(days=dt_idx * 3)
            seasonal_factor = 1.15 if check_in.weekday() >= 4 else 0.96

            for room_type, r_cfg in ROOM_TYPES.items():
                room_cap = max(10, int(round(total_rooms * float(r_cfg["share"]))))
                ref_rate = base_rate * float(r_cfg["multiplier"]) * seasonal_factor
                booked_cum = 0

                for days_left in [45, 30, 21, 14, 7, 3, 1]:
                    price_shock = float(rng.lognormal(0.0, 0.12))
                    room_price = round(ref_rate * (1.0 + 0.18 * (1.0 - days_left / 45.0)) * price_shock, 2)
                    demand_intensity = max(1.0, room_cap * 0.16 * np.exp(-days_left / 28.0) * (ref_rate / room_price) ** 1.1)
                    reservations = int(max(1, rng.poisson(demand_intensity)))
                    cancel_prob = float(np.clip(0.08 + 0.10 * (days_left / 45.0), 0.04, 0.25))
                    cancellations = int(rng.binomial(reservations, cancel_prob))
                    net_add = max(0, reservations - cancellations)
                    booked_cum = min(room_cap + 5, booked_cum + net_add)

                    records.append(
                        {
                            "is_synthetic": True,
                            "hotel_id": hotel_id,
                            "hotel_name": hotel_name,
                            "city": city,
                            "room_type": room_type,
                            "room_capacity": room_cap,
                            "check_in_date": check_in.isoformat(),
                            "booking_date": (check_in - timedelta(days=days_left)).isoformat(),
                            "days_left": days_left,
                            "room_price": room_price,
                            "reservations": reservations,
                            "cancellations": cancellations,
                            "cumulative_booked": booked_cum,
                            "available_rooms": max(0, room_cap - booked_cum),
                        }
                    )

    return pd.DataFrame(records)


def generate_raw_reservations(
    rng: np.random.Generator,
    flight_df: pd.DataFrame,
    hotel_df: pd.DataFrame,
) -> Dict[str, Path]:
    """Export raw CSV airline and JSON hotel reservations with controlled messy rows."""
    csv_path = RAW_DATA_DIR / "airline_reservations.csv"
    json_path = RAW_DATA_DIR / "hotel_reservations.json"

    sample_flights = flight_df.sample(n=min(180, len(flight_df)), random_state=RANDOM_SEED).reset_index(drop=True)
    csv_rows: List[Dict[str, object]] = []
    tiers = ["Standard", "Silver", "Gold", "Platinum"]

    for idx, row in sample_flights.iterrows():
        seats = int(rng.choice([1, 1, 2, 3], p=[0.55, 0.20, 0.18, 0.07]))
        fare_val: object = row["fare"]
        email_val = f"passenger{idx + 100}@example.in"
        # Inject realistic data-cleaning test cases into ~4% of rows
        if idx % 37 == 5:
            fare_val = ""
        if idx % 41 == 9:
            email_val = ""
        csv_rows.append(
            {
                "reservation_id": f"AIR-RES-{1000 + idx}",
                "passenger_id": f"PAX-{5000 + (idx % 120)}",
                "passenger_name": f"Traveler {idx + 1}",
                "email": email_val,
                "loyalty_tier": str(rng.choice(tiers, p=[0.55, 0.25, 0.15, 0.05])),
                "flight_id": row["flight_id"],
                "route": row["route"],
                "departure_date": row["departure_date"],
                "booking_date": row["booking_date"],
                "days_left": int(row["days_left"]),
                "cabin": row["cabin"],
                "fare_class": row["fare_class"],
                "seats": seats,
                "fare": fare_val,
                "aircraft_capacity": int(row["aircraft_capacity"]),
                "status": "CONFIRMED",
            }
        )

    fieldnames = list(csv_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    sample_hotels = hotel_df.sample(n=min(120, len(hotel_df)), random_state=RANDOM_SEED).reset_index(drop=True)
    hotel_json_records: List[Dict[str, object]] = []
    for idx, row in sample_hotels.iterrows():
        price_val: object = float(row["room_price"])
        if idx % 35 == 7:
            price_val = None
        hotel_json_records.append(
            {
                "reservation_id": f"HTL-RES-{2000 + idx}",
                "guest_id": f"GST-{7000 + (idx % 90)}",
                "guest_name": f"Guest {idx + 1}",
                "email": f"guest{idx + 1}@example.in" if idx % 29 != 3 else None,
                "hotel_id": row["hotel_id"],
                "hotel_name": row["hotel_name"],
                "city": row["city"],
                "room_type": row["room_type"],
                "check_in_date": row["check_in_date"],
                "booking_date": row["booking_date"],
                "days_left": int(row["days_left"]),
                "rooms_requested": int(rng.choice([1, 2], p=[0.8, 0.2])),
                "room_price": price_val,
                "room_capacity": int(row["room_capacity"]),
                "status": "CANCELLED" if idx % 11 == 0 else "CONFIRMED",
            }
        )

    with json_path.open("w", encoding="utf-8") as fp:
        json.dump({"dataset": "synthetic_hotel_reservations", "records": hotel_json_records}, fp, indent=2)

    return {"airline_csv": csv_path, "hotel_json": json_path}


def generate_customer_and_logs(
    rng: np.random.Generator,
    flight_df: pd.DataFrame,
    hotel_df: pd.DataFrame,
    num_customers: int = 500,
    num_clickstream: int = 8000,
) -> Dict[str, pd.DataFrame]:
    """Generate customer search, clickstream, booking, and cancellation logs for Unit V.

    Route frequencies are intentionally skewed (DEL-BOM and NAG-BOM dominate) so
    PySpark Catalyst join & salting experiments reflect realistic key skew.
    """
    route_codes = [str(r["code"]) for r in ROUTES]
    # Intentionally skewed weights for DEL-BOM (0.34) and NAG-BOM (0.26)
    skewed_weights = np.array([0.14, 0.26, 0.34, 0.12, 0.09, 0.05])
    route_lookup = {str(r["code"]): r for r in ROUTES}
    cabins = list(CABIN_CONFIG.keys())

    customer_ids = [f"CUST-{10000 + i}" for i in range(num_customers)]
    cust_history = rng.integers(1, 18, size=num_customers)
    cust_base_cancel_propensity = rng.beta(1.5, 6.0, size=num_customers)

    # Clickstream / search logs
    c_idx = rng.integers(0, num_customers, size=num_clickstream)
    chosen_routes = rng.choice(route_codes, size=num_clickstream, p=skewed_weights)
    chosen_cabins = rng.choice(cabins, size=num_clickstream, p=[0.70, 0.18, 0.12])
    days_left_arr = rng.integers(1, 61, size=num_clickstream)
    search_freq_arr = rng.integers(1, 16, size=num_clickstream)

    base_fares = np.array([float(route_lookup[r]["base_fare"]) for r in chosen_routes])
    cabin_mults = np.array([float(CABIN_CONFIG[c]["multiplier"]) for c in chosen_cabins])
    fare_searched = np.round(
        base_fares
        * cabin_mults
        * (1.0 + 0.32 * (1.0 - days_left_arr / 60.0))
        * rng.lognormal(0.0, 0.15, size=num_clickstream),
        2,
    )

    base_ts = pd.Timestamp("2026-09-01 08:00:00")
    offset_minutes = rng.integers(0, 60 * 24 * 45, size=num_clickstream)
    search_ts = [base_ts + pd.Timedelta(minutes=int(m)) for m in offset_minutes]

    inventory_arr = rng.integers(8, 160, size=num_clickstream)
    hist_bookings_arr = np.clip(
        np.round(140 - inventory_arr * 0.6 + rng.normal(0, 8, size=num_clickstream)),
        2,
        175,
    ).astype(int)
    cust_hist_arr = cust_history[c_idx]
    cust_prop_arr = cust_base_cancel_propensity[c_idx]

    # True demand regression target (non-linear relationship with fare, search_freq, days_left)
    elasticity_vec = np.array([_cabin_true_elasticity(c, int(d)) for c, d in zip(chosen_cabins, days_left_arr)])
    ref_fare_vec = base_fares * cabin_mults
    demand_signal = (
        6.0
        + 0.85 * search_freq_arr
        + 0.08 * hist_bookings_arr
        + 0.04 * inventory_arr
        + 4.5 * np.exp(-days_left_arr / 20.0)
        + 4.0 * np.exp(0.35 * elasticity_vec * np.log(np.maximum(0.4, fare_searched / ref_fare_vec)))
        + rng.normal(0.0, 1.3, size=num_clickstream)
    )
    booking_demand = np.round(np.clip(demand_signal, 1.0, 45.0), 2)

    # True cancellation probability driven by observable features (lead time, fare ratio,
    # loyalty history, search intent, and cabin flexibility)
    fare_ratio = fare_searched / ref_fare_vec
    cancel_logit = (
        -0.45
        + 0.055 * (days_left_arr - 30.0)
        + 2.4 * (fare_ratio - 1.0)
        - 0.14 * (search_freq_arr - 7.0)
        - 0.12 * (cust_hist_arr - 8.0)
        + 0.65 * cust_prop_arr
        + np.where(chosen_cabins == "Business", -0.85, 0.30)
    )
    cancel_prob = 1.0 / (1.0 + np.exp(-cancel_logit))
    is_cancelled = (rng.random(num_clickstream) < cancel_prob).astype(int)

    clickstream_df = pd.DataFrame(
        {
            "is_synthetic": True,
            "session_id": [f"SESS-{100000 + i}" for i in range(num_clickstream)],
            "customer_id": [customer_ids[i] for i in c_idx],
            "search_timestamp": pd.Series(search_ts).dt.strftime("%Y-%m-%d %H:%M:%S"),
            "route": chosen_routes,
            "cabin": chosen_cabins,
            "days_left": days_left_arr,
            "fare": fare_searched,
            "search_frequency": search_freq_arr,
            "inventory": inventory_arr,
            "historical_bookings": hist_bookings_arr,
            "customer_booking_history": cust_hist_arr,
            "booking_demand": booking_demand,
            "is_cancelled": is_cancelled,
        }
    )

    # Split view logs for PySpark multi-source ingestion
    flight_search_logs = clickstream_df[
        ["session_id", "customer_id", "search_timestamp", "route", "cabin", "fare", "days_left", "search_frequency"]
    ].copy()

    hotel_sample = hotel_df.sample(n=min(1500, len(hotel_df) * 2), replace=True, random_state=RANDOM_SEED).reset_index(
        drop=True
    )
    hotel_search_logs = pd.DataFrame(
        {
            "is_synthetic": True,
            "hotel_search_id": [f"HSRCH-{20000 + i}" for i in range(len(hotel_sample))],
            "customer_id": rng.choice(customer_ids, size=len(hotel_sample)),
            "city": hotel_sample["city"].values,
            "hotel_id": hotel_sample["hotel_id"].values,
            "room_type": hotel_sample["room_type"].values,
            "room_price": hotel_sample["room_price"].values,
            "days_left": hotel_sample["days_left"].values,
            "search_timestamp": pd.Series(search_ts[: len(hotel_sample)]).dt.strftime("%Y-%m-%d %H:%M:%S"),
        }
    )

    booking_subset = clickstream_df.iloc[:2400].copy()
    booking_subset["booking_id"] = [f"BKG-{300000 + i}" for i in range(len(booking_subset))]
    booking_subset["booking_timestamp"] = (
        pd.to_datetime(booking_subset["search_timestamp"]) + pd.to_timedelta(rng.integers(5, 180, len(booking_subset)), unit="m")
    ).dt.strftime("%Y-%m-%d %H:%M:%S")

    booking_logs = booking_subset[
        [
            "booking_id",
            "session_id",
            "customer_id",
            "route",
            "cabin",
            "fare",
            "days_left",
            "booking_timestamp",
            "booking_demand",
        ]
    ].copy()

    cancel_subset = booking_subset[booking_subset["is_cancelled"] == 1].copy()
    cancellation_logs = pd.DataFrame(
        {
            "cancellation_id": [f"CAN-{400000 + i}" for i in range(len(cancel_subset))],
            "booking_id": cancel_subset["booking_id"].values,
            "customer_id": cancel_subset["customer_id"].values,
            "route": cancel_subset["route"].values,
            "cancellation_reason": rng.choice(
                ["Schedule Change", "Found Lower Fare", "Trip Postponed", "Medical/Personal"],
                size=len(cancel_subset),
                p=[0.30, 0.35, 0.25, 0.10],
            ),
            "cancelled_at": (
                pd.to_datetime(cancel_subset["booking_timestamp"])
                + pd.to_timedelta(rng.integers(1, 72, len(cancel_subset)), unit="h")
            ).dt.strftime("%Y-%m-%d %H:%M:%S"),
        }
    )

    return {
        "clickstream_searches": clickstream_df,
        "flight_searches": flight_search_logs,
        "hotel_searches": hotel_search_logs,
        "booking_logs": booking_logs,
        "cancellation_logs": cancellation_logs,
    }


def generate_all_datasets(seed: int = RANDOM_SEED) -> Dict[str, Path]:
    """Generate and persist all synthetic CSV and JSON datasets."""
    ensure_directories()
    rng = np.random.default_rng(seed)

    flight_df = generate_flight_snapshots(rng)
    hotel_df = generate_hotel_bookings(rng)
    raw_paths = generate_raw_reservations(rng, flight_df, hotel_df)
    log_dfs = generate_customer_and_logs(rng, flight_df, hotel_df)

    outputs: Dict[str, Path] = {
        "flights_snapshots": SYNTHETIC_DATA_DIR / "flights_snapshots.csv",
        "hotel_bookings": SYNTHETIC_DATA_DIR / "hotel_bookings.csv",
        **raw_paths,
    }
    flight_df.to_csv(outputs["flights_snapshots"], index=False)
    hotel_df.to_csv(outputs["hotel_bookings"], index=False)

    for name, df in log_dfs.items():
        path = SYNTHETIC_DATA_DIR / f"{name}.csv"
        df.to_csv(path, index=False)
        outputs[name] = path

    return outputs


def ensure_synthetic_datasets(seed: int = RANDOM_SEED) -> Dict[str, Path]:
    """Return paths to synthetic datasets, generating them only if missing."""
    expected = {
        "flights_snapshots": SYNTHETIC_DATA_DIR / "flights_snapshots.csv",
        "hotel_bookings": SYNTHETIC_DATA_DIR / "hotel_bookings.csv",
        "airline_csv": RAW_DATA_DIR / "airline_reservations.csv",
        "hotel_json": RAW_DATA_DIR / "hotel_reservations.json",
        "clickstream_searches": SYNTHETIC_DATA_DIR / "clickstream_searches.csv",
        "flight_searches": SYNTHETIC_DATA_DIR / "flight_searches.csv",
        "hotel_searches": SYNTHETIC_DATA_DIR / "hotel_searches.csv",
        "booking_logs": SYNTHETIC_DATA_DIR / "booking_logs.csv",
        "cancellation_logs": SYNTHETIC_DATA_DIR / "cancellation_logs.csv",
    }
    if all(path.exists() for path in expected.values()):
        return expected
    return generate_all_datasets(seed=seed)
