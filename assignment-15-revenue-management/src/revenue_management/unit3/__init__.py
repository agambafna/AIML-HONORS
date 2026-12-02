"""Unit III: Advanced NumPy, EMSR-b optimization, bid-price matrices, and Numba."""

from .bid_price import BidPriceMatrixResult, build_dynamic_bid_price_matrix
from .emsr_b import EMSRbResult, compute_emsr_b_for_flight, run_emsr_b_across_fleet
from .numpy_engine import (
    NUMBA_AVAILABLE,
    benchmark_vectorize_vs_baseline,
    compute_fare_momentum_with_strides,
    compute_grouped_cabin_max_with_reduceat,
    numba_expected_revenue_ufunc,
)

__all__ = [
    "NUMBA_AVAILABLE",
    "BidPriceMatrixResult",
    "EMSRbResult",
    "benchmark_vectorize_vs_baseline",
    "build_dynamic_bid_price_matrix",
    "compute_emsr_b_for_flight",
    "compute_fare_momentum_with_strides",
    "compute_grouped_cabin_max_with_reduceat",
    "numba_expected_revenue_ufunc",
    "run_emsr_b_across_fleet",
]
