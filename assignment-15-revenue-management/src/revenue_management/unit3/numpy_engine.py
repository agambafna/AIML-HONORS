"""Advanced NumPy array operations, strides, ufuncs, and Numba @vectorize benchmark."""

from __future__ import annotations

import time
from typing import Dict, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

try:
    from numba import float64, vectorize

    NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover - environment-dependent
    NUMBA_AVAILABLE = False


def compute_fare_momentum_with_strides(
    fare_history_matrix: np.ndarray,
    window_size: int = 3,
) -> Dict[str, object]:
    """Use NumPy stride views (sliding_window_view) to compute rolling fare averages.

    fare_history_matrix has shape (n_flights, n_booking_periods), ordered from
    earliest booking snapshot to closest to departure.
    """
    arr = np.ascontiguousarray(fare_history_matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < window_size:
        raise ValueError("Expected 2D array with at least `window_size` columns.")

    # sliding_window_view creates a zero-copy strided view with shape:
    # (n_flights, n_booking_periods - window_size + 1, window_size)
    window_view = sliding_window_view(arr, window_shape=window_size, axis=1)
    rolling_avg_fare = window_view.mean(axis=-1)
    rolling_fare_spread = np.ptp(window_view, axis=-1)

    return {
        "source_shape": arr.shape,
        "source_strides": arr.strides,
        "window_shape": window_view.shape,
        "window_strides": window_view.strides,
        "rolling_avg_fare": np.round(rolling_avg_fare, 2),
        "rolling_fare_spread": np.round(rolling_fare_spread, 2),
    }


def compute_grouped_cabin_max_with_reduceat(
    class_marginal_revenues: np.ndarray,
    cabin_start_indices: np.ndarray,
) -> np.ndarray:
    """Use np.maximum.reduceat() to find peak marginal seat value per cabin group.

    Parameters
    ----------
    class_marginal_revenues:
        2D array of shape (n_fare_classes, n_capacities) or 1D (n_fare_classes,),
        grouped contiguously by cabin (e.g. Business [0:2], Premium Econ [2:3], Economy [3:7]).
    cabin_start_indices:
        Starting index of each contiguous cabin group along axis=0.
    """
    values = np.asarray(class_marginal_revenues, dtype=np.float64)
    indices = np.asarray(cabin_start_indices, dtype=np.int64)
    if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= values.shape[0]):
        raise ValueError("Invalid cabin_start_indices for reduceat.")
    return np.maximum.reduceat(values, indices, axis=0)


def _baseline_expected_revenue(
    base_fare: float,
    load_ratio: float,
    days_left: float,
    elasticity: float,
    forecast_demand: float,
) -> float:
    """Pure Python scalar dynamic expected revenue calculation."""
    urgency = 1.0 + 0.35 * max(0.0, (30.0 - days_left) / 30.0)
    load_adj = 0.88 + 0.30 * min(1.0, max(0.0, load_ratio))
    suggested_fare = base_fare * urgency * load_adj
    price_ratio = max(0.3, suggested_fare / max(1.0, base_fare))
    expected_units = forecast_demand * (price_ratio ** elasticity)
    return suggested_fare * expected_units


def _baseline_loop(
    base_fares: np.ndarray,
    load_ratios: np.ndarray,
    days_left: np.ndarray,
    elasticities: np.ndarray,
    forecast_demands: np.ndarray,
) -> np.ndarray:
    n = base_fares.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = _baseline_expected_revenue(
            float(base_fares[i]),
            float(load_ratios[i]),
            float(days_left[i]),
            float(elasticities[i]),
            float(forecast_demands[i]),
        )
    return out


if NUMBA_AVAILABLE:

    @vectorize(
        [float64(float64, float64, float64, float64, float64)],
        nopython=True,
        target="cpu",
    )
    def numba_expected_revenue_ufunc(
        base_fare: float,
        load_ratio: float,
        days_left: float,
        elasticity: float,
        forecast_demand: float,
    ) -> float:
        """Numba @vectorize ufunc accelerating element-wise dynamic revenue calculation."""
        t_diff = 30.0 - days_left
        if t_diff < 0.0:
            t_diff = 0.0
        urgency = 1.0 + 0.35 * (t_diff / 30.0)

        clipped_load = load_ratio
        if clipped_load < 0.0:
            clipped_load = 0.0
        elif clipped_load > 1.0:
            clipped_load = 1.0
        load_adj = 0.88 + 0.30 * clipped_load

        suggested_fare = base_fare * urgency * load_adj
        denom = base_fare if base_fare > 1.0 else 1.0
        price_ratio = suggested_fare / denom
        if price_ratio < 0.3:
            price_ratio = 0.3
        expected_units = forecast_demand * (price_ratio ** elasticity)
        return suggested_fare * expected_units

else:  # pragma: no cover - fallback when numba is unavailable

    def numba_expected_revenue_ufunc(
        base_fares: np.ndarray,
        load_ratios: np.ndarray,
        days_left: np.ndarray,
        elasticities: np.ndarray,
        forecast_demands: np.ndarray,
    ) -> np.ndarray:
        urgency = 1.0 + 0.35 * np.maximum(0.0, (30.0 - days_left) / 30.0)
        load_adj = 0.88 + 0.30 * np.clip(load_ratios, 0.0, 1.0)
        suggested_fare = base_fares * urgency * load_adj
        price_ratio = np.maximum(0.3, suggested_fare / np.maximum(1.0, base_fares))
        expected_units = forecast_demands * (price_ratio ** elasticities)
        return suggested_fare * expected_units


def benchmark_vectorize_vs_baseline(
    n_elements: int = 200_000,
    seed: int = 42,
) -> Dict[str, object]:
    """Compare Python loop baseline, NumPy vectorized, and Numba @vectorize timings."""
    rng = np.random.default_rng(seed)
    base_fares = rng.uniform(3200.0, 14000.0, size=n_elements)
    load_ratios = rng.uniform(0.1, 0.98, size=n_elements)
    days_left = rng.uniform(1.0, 60.0, size=n_elements)
    elasticities = rng.uniform(-1.7, -0.5, size=n_elements)
    forecast_demands = rng.uniform(2.0, 35.0, size=n_elements)

    # 1. Pure Python baseline loop
    t0 = time.perf_counter()
    baseline_res = _baseline_loop(base_fares, load_ratios, days_left, elasticities, forecast_demands)
    baseline_sec = time.perf_counter() - t0

    # 2. Pure NumPy vectorized baseline
    t1 = time.perf_counter()
    urgency = 1.0 + 0.35 * np.maximum(0.0, (30.0 - days_left) / 30.0)
    load_adj = 0.88 + 0.30 * np.clip(load_ratios, 0.0, 1.0)
    suggested_fare = base_fares * urgency * load_adj
    price_ratio = np.maximum(0.3, suggested_fare / np.maximum(1.0, base_fares))
    numpy_res = suggested_fare * forecast_demands * (price_ratio ** elasticities)
    numpy_sec = time.perf_counter() - t1

    # 3. Numba @vectorize ufunc (explicit warm-up to exclude JIT compile overhead)
    t_warm = time.perf_counter()
    _ = numba_expected_revenue_ufunc(
        base_fares[:100], load_ratios[:100], days_left[:100], elasticities[:100], forecast_demands[:100]
    )
    warmup_sec = time.perf_counter() - t_warm

    t2 = time.perf_counter()
    numba_res = numba_expected_revenue_ufunc(
        base_fares, load_ratios, days_left, elasticities, forecast_demands
    )
    numba_sec = time.perf_counter() - t2

    max_abs_diff = float(np.max(np.abs(baseline_res - numba_res)))
    speedup_vs_baseline = round(baseline_sec / max(numba_sec, 1e-9), 2)
    speedup_vs_numpy = round(numpy_sec / max(numba_sec, 1e-9), 2)

    return {
        "numba_available": NUMBA_AVAILABLE,
        "n_elements": n_elements,
        "baseline_python_sec": round(baseline_sec, 6),
        "numpy_vectorized_sec": round(numpy_sec, 6),
        "numba_warmup_compile_sec": round(warmup_sec, 6),
        "numba_vectorize_sec": round(numba_sec, 6),
        "speedup_vs_python_baseline": speedup_vs_baseline,
        "speedup_vs_numpy": speedup_vs_numpy,
        "max_abs_diff": max_abs_diff,
        "results_match": bool(np.allclose(baseline_res, numpy_res) and np.allclose(baseline_res, numba_res)),
    }
