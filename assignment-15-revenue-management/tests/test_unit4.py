"""Automated tests for Unit IV: Structured arrays, memmap, HDF5, and parallel simulator."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from revenue_management.data_generator import ensure_synthetic_datasets
from revenue_management.unit4 import (
    H5PY_AVAILABLE,
    PYTABLES_AVAILABLE,
    append_snapshots_hdf5,
    dataframe_to_structured_array,
    query_and_process_hdf5_chunks,
    read_memmap_in_chunks,
    run_parallel_pricing_simulator,
    save_snapshots_hdf5,
    save_snapshots_memmap,
    summarize_structured_array,
)


def test_structured_array_and_memmap(tmp_path: Path) -> None:
    paths = ensure_synthetic_datasets(seed=42)
    snapshots = pd.read_csv(paths["flights_snapshots"])

    arr = dataframe_to_structured_array(snapshots)
    assert arr.dtype.names is not None
    assert "fare" in arr.dtype.names
    assert "available_seats" in arr.dtype.names
    summary = summarize_structured_array(arr)
    assert summary["record_count"] == len(snapshots)
    assert summary["total_revenue"] > 0

    mm_path = tmp_path / "test_snapshots.memmap"
    meta = save_snapshots_memmap(snapshots, memmap_path=mm_path, chunk_size=256)
    read_res = read_memmap_in_chunks(mm_path, shape=tuple(meta["shape"]), chunk_size=256)  # type: ignore[arg-type]
    assert read_res["chunks_processed"] >= 2
    assert read_res["total_bookings"] == int(snapshots["bookings"].sum())


@pytest.mark.skipif(
    not (H5PY_AVAILABLE or PYTABLES_AVAILABLE),
    reason="HDF5 backend (h5py/tables) not installed in current Python 3.15 environment.",
)
def test_hdf5_chunked_storage_and_append(tmp_path: Path) -> None:
    paths = ensure_synthetic_datasets(seed=42)
    snapshots = pd.read_csv(paths["flights_snapshots"])
    h5_path = tmp_path / "test_snapshots.h5"

    save_info = save_snapshots_hdf5(snapshots.iloc[:-15], hdf5_path=h5_path, chunk_rows=128)
    assert save_info["initial_rows"] == len(snapshots) - 15

    total_after_append = append_snapshots_hdf5(snapshots.iloc[-15:], hdf5_path=h5_path)
    assert total_after_append == len(snapshots)

    query_res = query_and_process_hdf5_chunks(hdf5_path=h5_path, target_route="NAG-BOM", chunk_size=200)
    assert query_res["total_rows_stored"] == len(snapshots)
    assert query_res["selected_route_rows"] > 0


def test_parallel_pricing_simulator() -> None:
    paths = ensure_synthetic_datasets(seed=42)
    snapshots = pd.read_csv(paths["flights_snapshots"])
    hotels = pd.read_csv(paths["hotel_bookings"])

    sim = run_parallel_pricing_simulator(snapshots, hotels)
    res_df = sim["results_df"]
    assert sim["flight_assets"] > 0
    assert sim["hotel_assets"] > 0
    assert (res_df["suggested_price"] >= res_df["min_price"] - 1e-6).all()
    assert (res_df["suggested_price"] <= res_df["max_price"] + 1e-6).all()
    assert sim["total_dynamic_revenue"] >= sim["total_baseline_revenue"]
