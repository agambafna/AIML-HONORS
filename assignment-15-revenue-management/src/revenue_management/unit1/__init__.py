"""Unit I: OOP booking engine, custom exceptions, file I/O, and Pandas triangles."""

from .booking_curves import (
    align_reservations_with_historical_pace,
    build_booking_pace_triangles,
    clean_and_prepare_snapshots,
    extract_sample_booking_curves,
    run_unit1_pandas_pipeline,
)
from .exceptions import InvalidReservationError, OverbookingLimitError, RevenueManagementError
from .models import (
    BookingCurve,
    BookingManager,
    FareClass,
    Flight,
    Hotel,
    InventoryUnit,
    Passenger,
    Reservation,
    RevenueManager,
)
from .reservation_parser import (
    ParseReport,
    export_processed_reservations,
    parse_airline_reservations_csv,
    parse_hotel_reservations_json,
    populate_booking_manager_from_records,
)

__all__ = [
    "BookingCurve",
    "BookingManager",
    "FareClass",
    "Flight",
    "Hotel",
    "InventoryUnit",
    "InvalidReservationError",
    "OverbookingLimitError",
    "ParseReport",
    "Passenger",
    "Reservation",
    "RevenueManagementError",
    "RevenueManager",
    "align_reservations_with_historical_pace",
    "build_booking_pace_triangles",
    "clean_and_prepare_snapshots",
    "export_processed_reservations",
    "extract_sample_booking_curves",
    "parse_airline_reservations_csv",
    "parse_hotel_reservations_json",
    "populate_booking_manager_from_records",
    "run_unit1_pandas_pipeline",
]
