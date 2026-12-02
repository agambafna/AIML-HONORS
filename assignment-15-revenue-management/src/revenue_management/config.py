"""Central configuration, domain constants, and directory paths."""

from __future__ import annotations

import os
from pathlib import Path

# Project root (two levels above src/revenue_management/config.py)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SYNTHETIC_DATA_DIR = DATA_DIR / "synthetic"

RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
REPORTS_DIR = RESULTS_DIR / "reports"
METRICS_DIR = RESULTS_DIR / "metrics"

MODELS_DIR = PROJECT_ROOT / "models"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

RANDOM_SEED = int(os.getenv("REVENUE_RANDOM_SEED", "42"))

# Indian domestic routes anchored around Nagpur (Ramdeobaba University location)
ROUTES = [
    {"code": "NAG-DEL", "origin": "Nagpur", "destination": "Delhi", "base_fare": 5200.0, "popularity": 1.25},
    {"code": "NAG-BOM", "origin": "Nagpur", "destination": "Mumbai", "base_fare": 4600.0, "popularity": 1.40},
    {"code": "DEL-BOM", "origin": "Delhi", "destination": "Mumbai", "base_fare": 5800.0, "popularity": 1.85},
    {"code": "BLR-DEL", "origin": "Bengaluru", "destination": "Delhi", "base_fare": 6400.0, "popularity": 1.55},
    {"code": "BOM-GOI", "origin": "Mumbai", "destination": "Goa", "base_fare": 3900.0, "popularity": 1.30},
    {"code": "HYD-BLR", "origin": "Hyderabad", "destination": "Bengaluru", "base_fare": 3600.0, "popularity": 1.15},
]

# Cabin configuration and price multipliers relative to route base Economy fare
CABIN_CONFIG = {
    "Economy": {"multiplier": 1.00, "seat_share": 0.72, "elasticity_base": -1.45},
    "Premium Economy": {"multiplier": 1.55, "seat_share": 0.16, "elasticity_base": -1.05},
    "Business": {"multiplier": 2.65, "seat_share": 0.12, "elasticity_base": -0.65},
}

# Ordered from highest-yield fare bucket to lowest discount fare bucket (for EMSR-b)
FARE_CLASSES = [
    {"code": "J", "cabin": "Business", "fare_multiplier": 2.95, "refund_fee_pct": 0.05, "mean_demand_share": 0.05},
    {"code": "C", "cabin": "Business", "fare_multiplier": 2.35, "refund_fee_pct": 0.10, "mean_demand_share": 0.07},
    {"code": "W", "cabin": "Premium Economy", "fare_multiplier": 1.55, "refund_fee_pct": 0.15, "mean_demand_share": 0.14},
    {"code": "Y", "cabin": "Economy", "fare_multiplier": 1.25, "refund_fee_pct": 0.12, "mean_demand_share": 0.16},
    {"code": "M", "cabin": "Economy", "fare_multiplier": 1.00, "refund_fee_pct": 0.25, "mean_demand_share": 0.22},
    {"code": "Q", "cabin": "Economy", "fare_multiplier": 0.82, "refund_fee_pct": 0.40, "mean_demand_share": 0.20},
    {"code": "L", "cabin": "Economy", "fare_multiplier": 0.68, "refund_fee_pct": 0.60, "mean_demand_share": 0.16},
]

HOTEL_PROPERTIES = [
    {"hotel_id": "HTL-NAG-01", "name": "Orange City Grand", "city": "Nagpur", "rooms": 120, "base_rate": 4200.0},
    {"hotel_id": "HTL-BOM-02", "name": "Marine Bay Suites", "city": "Mumbai", "rooms": 180, "base_rate": 7800.0},
    {"hotel_id": "HTL-DEL-03", "name": "Connaught Residency", "city": "Delhi", "rooms": 160, "base_rate": 6900.0},
    {"hotel_id": "HTL-BLR-04", "name": "TechPark Executive", "city": "Bengaluru", "rooms": 150, "base_rate": 6400.0},
    {"hotel_id": "HTL-GOI-05", "name": "Calangute Cove Resort", "city": "Goa", "rooms": 140, "base_rate": 7200.0},
    {"hotel_id": "HTL-HYD-06", "name": "Banjara Heritage Inn", "city": "Hyderabad", "rooms": 130, "base_rate": 5400.0},
]

ROOM_TYPES = {
    "Standard": {"multiplier": 1.00, "share": 0.55},
    "Deluxe": {"multiplier": 1.45, "share": 0.30},
    "Suite": {"multiplier": 2.30, "share": 0.15},
}

DEFAULT_OVERBOOKING_LIMIT_PCT = 0.08
SNAPSHOT_DAYS_LEFT = [60, 45, 30, 21, 14, 10, 7, 5, 3, 2, 1]


def ensure_directories() -> None:
    """Create all project data, model, and output directories if absent."""
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        SYNTHETIC_DATA_DIR,
        PLOTS_DIR,
        REPORTS_DIR,
        METRICS_DIR,
        MODELS_DIR,
        NOTEBOOKS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
