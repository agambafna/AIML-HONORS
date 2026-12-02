"""Object-oriented airline and hospitality booking and revenue management models."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Dict, List, Optional, Tuple

from ..config import DEFAULT_OVERBOOKING_LIMIT_PCT
from .exceptions import InvalidReservationError, OverbookingLimitError


@dataclass
class FareClass:
    """Represents an airline fare bucket inside a cabin (e.g., Y, M, Q, L)."""

    code: str
    cabin: str
    base_fare: float
    seat_limit: int
    refund_fee_pct: float = 0.25
    _booked_seats: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.base_fare <= 0:
            raise ValueError(f"FareClass {self.code} base_fare must be positive.")
        if self.seat_limit < 0:
            raise ValueError(f"FareClass {self.code} seat_limit cannot be negative.")

    @property
    def booked_seats(self) -> int:
        return self._booked_seats

    @property
    def remaining_seats(self) -> int:
        return max(0, self.seat_limit - self._booked_seats)

    def allocate(self, seats: int) -> None:
        if seats <= 0:
            raise InvalidReservationError("Seat allocation count must be positive.")
        if self._booked_seats + seats > self.seat_limit:
            raise OverbookingLimitError(
                resource_id=f"FareClass-{self.code}",
                requested_units=seats,
                current_booked=self._booked_seats,
                physical_capacity=self.seat_limit,
                max_allowed=self.seat_limit,
            )
        self._booked_seats += seats

    def release(self, seats: int) -> None:
        if seats <= 0:
            return
        self._booked_seats = max(0, self._booked_seats - seats)


@dataclass
class Passenger:
    """Represents a traveler or hotel guest with loyalty history."""

    passenger_id: str
    full_name: str
    email: str
    loyalty_tier: str = "Standard"
    past_bookings: int = 0
    past_cancellations: int = 0

    @property
    def historical_cancel_rate(self) -> float:
        if self.past_bookings <= 0:
            return 0.0
        return min(1.0, self.past_cancellations / self.past_bookings)


class InventoryUnit:
    """Base class for perishable travel inventory (flights and hotels)."""

    def __init__(
        self,
        unit_id: str,
        physical_capacity: int,
        base_price: float,
        overbooking_limit_pct: float = DEFAULT_OVERBOOKING_LIMIT_PCT,
    ) -> None:
        if physical_capacity <= 0:
            raise ValueError("physical_capacity must be positive.")
        if base_price <= 0:
            raise ValueError("base_price must be positive.")
        if not 0.0 <= overbooking_limit_pct <= 0.35:
            raise ValueError("overbooking_limit_pct must lie between 0.0 and 0.35.")

        self.unit_id = unit_id
        self._physical_capacity = physical_capacity
        self._base_price = float(base_price)
        self._overbooking_limit_pct = float(overbooking_limit_pct)
        self._booked_units = 0
        self._total_revenue = 0.0

    @property
    def physical_capacity(self) -> int:
        return self._physical_capacity

    @property
    def base_price(self) -> float:
        return self._base_price

    @property
    def booked_units(self) -> int:
        return self._booked_units

    @property
    def total_revenue(self) -> float:
        return self._total_revenue

    def max_bookable_capacity(self) -> int:
        """Maximum bookings allowed including configured overbooking buffer."""
        buffer_units = int(round(self._physical_capacity * self._overbooking_limit_pct))
        return self._physical_capacity + buffer_units

    def available_units(self) -> int:
        """Remaining physical capacity (never negative)."""
        return max(0, self._physical_capacity - self._booked_units)

    def available_with_overbooking(self) -> int:
        """Remaining bookable units up to the configured overbooking ceiling."""
        return max(0, self.max_bookable_capacity() - self._booked_units)

    def load_factor(self) -> float:
        return self._booked_units / self._physical_capacity

    def validate_booking(self, requested_units: int) -> None:
        if requested_units <= 0:
            raise InvalidReservationError("Requested booking units must be at least 1.")
        max_allowed = self.max_bookable_capacity()
        if self._booked_units + requested_units > max_allowed:
            raise OverbookingLimitError(
                resource_id=self.unit_id,
                requested_units=requested_units,
                current_booked=self._booked_units,
                physical_capacity=self._physical_capacity,
                max_allowed=max_allowed,
            )

    def book_units(self, requested_units: int, unit_price: Optional[float] = None) -> float:
        """Validate capacity/overbooking limits and record a booking."""
        self.validate_booking(requested_units)
        effective_price = float(unit_price) if unit_price is not None else self._base_price
        self._booked_units += requested_units
        revenue = requested_units * effective_price
        self._total_revenue += revenue
        return revenue

    def cancel_units(self, units: int, refund_amount: float = 0.0) -> None:
        if units <= 0:
            return
        self._booked_units = max(0, self._booked_units - units)
        self._total_revenue = max(0.0, self._total_revenue - max(0.0, refund_amount))

    def calculate_dynamic_rate(self, days_left: int, demand_factor: float = 1.0) -> float:
        """Base dynamic pricing calculation overridden by Flight and Hotel."""
        urgency = 1.0 + max(0, 30 - max(0, days_left)) * 0.01
        return round(self._base_price * urgency * max(0.5, demand_factor), 2)

    def describe_inventory(self) -> str:
        """Human-readable inventory summary (overridden by subclasses)."""
        return (
            f"Inventory {self.unit_id}: {self._booked_units}/{self._physical_capacity} "
            f"(max {self.max_bookable_capacity()})"
        )


class Flight(InventoryUnit):
    """Airline flight inventory with route, departure date, and cabin fare classes."""

    def __init__(
        self,
        flight_id: str,
        route: str,
        departure_date: date,
        aircraft_capacity: int,
        base_fare: float,
        overbooking_limit_pct: float = DEFAULT_OVERBOOKING_LIMIT_PCT,
        fare_classes: Optional[Dict[str, FareClass]] = None,
    ) -> None:
        super().__init__(
            unit_id=flight_id,
            physical_capacity=aircraft_capacity,
            base_price=base_fare,
            overbooking_limit_pct=overbooking_limit_pct,
        )
        self.flight_id = flight_id
        self.route = route
        self.departure_date = departure_date
        self.fare_classes: Dict[str, FareClass] = fare_classes or {}

    def add_fare_class(self, fare_class: FareClass) -> None:
        self.fare_classes[fare_class.code] = fare_class

    def book_fare_class(self, fare_code: str, seats: int, quoted_fare: Optional[float] = None) -> float:
        """Book seats on the flight while optionally enforcing a fare-class bucket."""
        self.validate_booking(seats)
        if fare_code in self.fare_classes:
            fc = self.fare_classes[fare_code]
            fc.allocate(seats)
            price = float(quoted_fare) if quoted_fare is not None else fc.base_fare
        else:
            price = float(quoted_fare) if quoted_fare is not None else self._base_price
        self._booked_units += seats
        revenue = seats * price
        self._total_revenue += revenue
        return revenue

    def calculate_dynamic_rate(self, days_left: int, demand_factor: float = 1.0) -> float:
        """Override: Airline fares rise sharply as departure approaches and load rises."""
        time_premium = 1.0 + 0.45 * max(0.0, (30 - max(0, days_left)) / 30.0)
        load_premium = 1.0 + 0.35 * min(1.1, self.load_factor())
        return round(self._base_price * time_premium * load_premium * max(0.6, demand_factor), 2)

    def describe_inventory(self) -> str:
        return (
            f"Flight {self.flight_id} ({self.route} on {self.departure_date}): "
            f"{self._booked_units}/{self._physical_capacity} seats booked "
            f"[overbook cap {self.max_bookable_capacity()}], load={self.load_factor():.1%}"
        )


class Hotel(InventoryUnit):
    """Hospitality hotel property inventory with city, room type, and check-in date."""

    def __init__(
        self,
        hotel_id: str,
        name: str,
        city: str,
        room_type: str,
        check_in_date: date,
        room_capacity: int,
        base_rate: float,
        overbooking_limit_pct: float = 0.06,
    ) -> None:
        super().__init__(
            unit_id=f"{hotel_id}-{room_type}-{check_in_date.isoformat()}",
            physical_capacity=room_capacity,
            base_price=base_rate,
            overbooking_limit_pct=overbooking_limit_pct,
        )
        self.hotel_id = hotel_id
        self.name = name
        self.city = city
        self.room_type = room_type
        self.check_in_date = check_in_date

    def calculate_dynamic_rate(self, days_left: int, demand_factor: float = 1.0) -> float:
        """Override: Hotel ADR balances occupancy pressure and last-minute discount/premium."""
        occupancy_factor = 0.90 + 0.40 * min(1.0, self.load_factor())
        # Slight weekend/last-minute adjustment
        if days_left <= 3 and self.load_factor() < 0.65:
            time_factor = 0.92
        else:
            time_factor = 1.0 + 0.20 * max(0.0, (21 - max(0, days_left)) / 21.0)
        return round(self._base_price * occupancy_factor * time_factor * max(0.6, demand_factor), 2)

    def describe_inventory(self) -> str:
        return (
            f"Hotel {self.name} [{self.city}, {self.room_type}] on {self.check_in_date}: "
            f"{self._booked_units}/{self._physical_capacity} rooms booked "
            f"[overbook cap {self.max_bookable_capacity()}], occupancy={self.load_factor():.1%}"
        )


@dataclass
class Reservation:
    """Represents a confirmed or cancelled customer reservation."""

    reservation_id: str
    passenger: Passenger
    inventory_unit: InventoryUnit
    units: int
    unit_price: float
    booking_date: date
    days_left: int
    cabin_or_room: str
    fare_class_code: str = "M"
    status: str = "CONFIRMED"
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def total_amount(self) -> float:
        return round(self.units * self.unit_price, 2)

    def mark_cancelled(self) -> None:
        self.status = "CANCELLED"


class BookingCurve:
    """Tracks cumulative bookings by days_left for an inventory resource."""

    def __init__(self, resource_id: str, physical_capacity: int) -> None:
        self.resource_id = resource_id
        self.physical_capacity = physical_capacity
        self._points: Dict[int, int] = {}

    def record_snapshot(self, days_left: int, cumulative_bookings: int) -> None:
        if days_left < 0:
            raise ValueError("days_left cannot be negative.")
        self._points[int(days_left)] = int(cumulative_bookings)

    def ordered_points(self) -> List[Tuple[int, int]]:
        """Return (days_left, cumulative_bookings) sorted from far out to departure."""
        return sorted(self._points.items(), key=lambda item: item[0], reverse=True)

    def pickup_between(self, earlier_days_left: int, later_days_left: int) -> int:
        earlier = self._points.get(earlier_days_left, 0)
        later = self._points.get(later_days_left, 0)
        return later - earlier

    def pace_ratio(self, days_left: int) -> float:
        booked = self._points.get(days_left, 0)
        return booked / max(1, self.physical_capacity)


class BookingManager:
    """Coordinates reservation creation, cancellation, and capacity validation."""

    def __init__(self) -> None:
        self.inventories: Dict[str, InventoryUnit] = {}
        self.reservations: Dict[str, Reservation] = {}
        self.rejected_attempts: List[Dict[str, object]] = []

    def register_inventory(self, unit: InventoryUnit) -> None:
        self.inventories[unit.unit_id] = unit

    def create_reservation(
        self,
        reservation_id: str,
        passenger: Passenger,
        unit_id: str,
        units: int,
        booking_date: date,
        days_left: int,
        cabin_or_room: str = "Economy",
        fare_class_code: str = "M",
        quoted_price: Optional[float] = None,
    ) -> Reservation:
        if unit_id not in self.inventories:
            raise InvalidReservationError(f"Unknown inventory unit '{unit_id}'.")
        if units <= 0:
            raise InvalidReservationError("Reservation units must be positive.")

        unit = self.inventories[unit_id]
        unit_price = quoted_price if quoted_price is not None else unit.calculate_dynamic_rate(days_left)

        if isinstance(unit, Flight) and fare_class_code in unit.fare_classes:
            unit.book_fare_class(fare_class_code, units, quoted_fare=unit_price)
        else:
            unit.book_units(units, unit_price=unit_price)

        reservation = Reservation(
            reservation_id=reservation_id,
            passenger=passenger,
            inventory_unit=unit,
            units=units,
            unit_price=round(float(unit_price), 2),
            booking_date=booking_date,
            days_left=days_left,
            cabin_or_room=cabin_or_room,
            fare_class_code=fare_class_code,
        )
        self.reservations[reservation_id] = reservation
        return reservation

    def try_create_reservation(self, **kwargs: object) -> Tuple[bool, Optional[Reservation], str]:
        """Attempt reservation and catch OverbookingLimitError cleanly for batch workflows."""
        try:
            reservation = self.create_reservation(**kwargs)  # type: ignore[arg-type]
            return True, reservation, "CONFIRMED"
        except OverbookingLimitError as exc:
            self.rejected_attempts.append(
                {
                    "reservation_id": kwargs.get("reservation_id"),
                    "unit_id": kwargs.get("unit_id"),
                    "requested_units": kwargs.get("units"),
                    "reason": str(exc),
                }
            )
            return False, None, str(exc)

    def cancel_reservation(self, reservation_id: str, refund_ratio: float = 0.75) -> None:
        if reservation_id not in self.reservations:
            raise InvalidReservationError(f"Reservation '{reservation_id}' not found.")
        res = self.reservations[reservation_id]
        if res.status == "CANCELLED":
            return
        refund = res.total_amount * max(0.0, min(1.0, refund_ratio))
        res.inventory_unit.cancel_units(res.units, refund_amount=refund)
        res.mark_cancelled()


class RevenueManager:
    """Aggregates revenue KPIs across polymorphic Flight and Hotel inventories."""

    def __init__(self, booking_manager: BookingManager) -> None:
        self.booking_manager = booking_manager
        self.booking_curves: Dict[str, BookingCurve] = {}

    def register_curve(self, curve: BookingCurve) -> None:
        self.booking_curves[curve.resource_id] = curve

    def portfolio_summary(self) -> Dict[str, object]:
        units = list(self.booking_manager.inventories.values())
        total_capacity = sum(u.physical_capacity for u in units)
        total_booked = sum(u.booked_units for u in units)
        total_revenue = sum(u.total_revenue for u in units)
        descriptions = [u.describe_inventory() for u in units[:5]]
        return {
            "inventory_count": len(units),
            "total_physical_capacity": total_capacity,
            "total_booked_units": total_booked,
            "portfolio_occupancy_pct": round((total_booked / max(1, total_capacity)) * 100.0, 2),
            "total_revenue": round(total_revenue, 2),
            "confirmed_reservations": sum(
                1 for r in self.booking_manager.reservations.values() if r.status == "CONFIRMED"
            ),
            "cancelled_reservations": sum(
                1 for r in self.booking_manager.reservations.values() if r.status == "CANCELLED"
            ),
            "overbooking_rejections": len(self.booking_manager.rejected_attempts),
            "sample_descriptions": descriptions,
        }
