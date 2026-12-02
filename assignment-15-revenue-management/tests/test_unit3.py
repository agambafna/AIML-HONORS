"""Automated tests for Unit III: Strides, reduceat, EMSR-b, bid-price matrix, and Numba."""

from __future__ import annotations

import numpy as np
import pandas as pd

from revenue_management.data_generator import ensure_synthetic_datasets
from revenue_management.unit3 import (
    benchmark_vectorize_vs_baseline,
    build_dynamic_bid_price_matrix,
    compute_emsr_b_for_flight,
    compute_fare_momentum_with_strides,
    compute_grouped_cabin_max_with_reduceat,
    run_emsr_b_across_fleet,
)


def test_numpy_strides_and_reduceat() -> None:
    fares = np.array(
        [
            [4000.0, 4200.0, 4600.0, 5100.0, 5500.0],
            [3800.0, 3900.0, 4100.0, 4400.0, 4900.0],
        ]
    )
    stride_out = compute_fare_momentum_with_strides(fares, window_size=3)
    assert stride_out["window_shape"] == (2, 3, 3)
    assert stride_out["rolling_avg_fare"].shape == (2, 3)

    marginal = np.array(
        [
            [12000.0, 9000.0],
            [10500.0, 8200.0],
            [6800.0, 5400.0],
            [4900.0, 3800.0],
            [4200.0, 3100.0],
        ]
    )
    grouped_max = compute_grouped_cabin_max_with_reduceat(marginal, np.array([0, 2, 3]))
    assert grouped_max.shape == (3, 2)
    assert np.allclose(grouped_max[0], [12000.0, 9000.0])
    assert np.allclose(grouped_max[2], [4900.0, 3800.0])


def test_emsr_b_and_bid_price_matrix() -> None:
    res = compute_emsr_b_for_flight(
        flight_id="RM-TEST",
        route="NAG-DEL",
        aircraft_capacity=150,
        fares=np.array([15000.0, 11000.0, 7500.0, 5200.0, 3800.0]),
        mean_demands=np.array([8.0, 12.0, 25.0, 45.0, 50.0]),
        std_demands=np.array([3.0, 4.0, 6.0, 10.0, 12.0]),
        fare_codes=["J", "C", "W", "Y", "M"],
        cabin_names=["Business", "Business", "Premium Economy", "Economy", "Economy"],
    )
    ft = res.fare_table
    prot = ft["protection_level"].to_numpy()
    limits = ft["booking_limit"].to_numpy()
    # Protection levels must be non-decreasing and bounded by capacity
    assert np.all(np.diff(prot) >= 0)
    assert np.all((prot >= 0) & (prot <= 150))
    assert np.all((limits >= 0) & (limits <= 150))
    assert limits[0] == 150
    assert res.cabin_peak_bid_prices.shape == (3, 150)

    paths = ensure_synthetic_datasets(seed=42)
    snapshots = pd.read_csv(paths["flights_snapshots"])
    fleet = run_emsr_b_across_fleet(snapshots, max_flights=4)
    bid = build_dynamic_bid_price_matrix(fleet["flight_results"])
    assert bid.bid_price_tensor.shape[0] == 4
    assert bid.acceptance_mask.shape == bid.bid_price_tensor.shape


def test_numba_vectorize_benchmark() -> None:
    bench = benchmark_vectorize_vs_baseline(n_elements=20_000)
    assert bench["results_match"] is True
    assert bench["baseline_python_sec"] > 0
