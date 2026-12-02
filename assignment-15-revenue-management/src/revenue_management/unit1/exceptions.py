"""Custom domain exceptions for capacity and reservation validation."""

from __future__ import annotations


class RevenueManagementError(Exception):
    """Base exception for revenue management and booking errors."""


class OverbookingLimitError(RevenueManagementError):
    """Raised when a booking request exceeds physical capacity plus overbooking allowance."""

    def __init__(
        self,
        resource_id: str,
        requested_units: int,
        current_booked: int,
        physical_capacity: int,
        max_allowed: int,
    ) -> None:
        self.resource_id = resource_id
        self.requested_units = requested_units
        self.current_booked = current_booked
        self.physical_capacity = physical_capacity
        self.max_allowed = max_allowed
        remaining_allowable = max(0, max_allowed - current_booked)
        message = (
            f"Overbooking limit exceeded for '{resource_id}': "
            f"requested {requested_units} unit(s), already booked {current_booked}, "
            f"physical capacity {physical_capacity}, max allowed with overbooking {max_allowed} "
            f"(only {remaining_allowable} unit(s) remaining)."
        )
        super().__init__(message)


class InvalidReservationError(RevenueManagementError):
    """Raised when reservation input data fails validation."""
