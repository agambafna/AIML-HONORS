"""Out-of-core storage using NumPy memmap and chunked compressed HDF5."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from ..config import PROCESSED_DATA_DIR

try:
    import h5py

    H5PY_AVAILABLE = True
except ImportError:  # pragma: no cover - environment-dependent
    H5PY_AVAILABLE = False

try:
    import tables  # PyTables fallback if h5py lacks prebuilt wheel

    PYTABLES_AVAILABLE = True
except ImportError:  # pragma: no cover - environment-dependent
    PYTABLES_AVAILABLE = False


MEMMAP_COLUMNS = [
    "days_left",
    "aircraft_capacity",
    "cabin_capacity",
    "fare",
    "bookings",
    "cumulative_bookings",
    "available_seats",
    "historical_booking_pace",
]


def _close_memmap(mm: np.memmap) -> None:
    """Release Windows file handle associated with a numpy memmap safely."""
    try:
        mm.flush()
        if getattr(mm, "_mmap", None) is not None:
            mm._mmap.close()
    finally:
        del mm
        gc.collect()


def save_snapshots_memmap(
    snapshots_df: pd.DataFrame,
    memmap_path: Path = PROCESSED_DATA_DIR / "booking_snapshots.memmap",
    chunk_size: int = 512,
) -> Dict[str, object]:
    """Persist numeric snapshot features to a disk-backed np.memmap file in chunks."""
    memmap_path.parent.mkdir(parents=True, exist_ok=True)
    numeric_df = snapshots_df[MEMMAP_COLUMNS].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    n_rows, n_cols = numeric_df.shape

    mm = np.memmap(memmap_path, dtype="float64", mode="w+", shape=(n_rows, n_cols))
    try:
        values = numeric_df.to_numpy(dtype=np.float64)
        for start in range(0, n_rows, chunk_size):
            end = min(start + chunk_size, n_rows)
            mm[start:end, :] = values[start:end, :]
        mm.flush()
    finally:
        _close_memmap(mm)

    return {
        "memmap_path": str(memmap_path),
        "shape": (n_rows, n_cols),
        "dtype": "float64",
        "columns": list(MEMMAP_COLUMNS),
        "size_bytes": int(memmap_path.stat().st_size),
    }


def read_memmap_in_chunks(
    memmap_path: Path,
    shape: Tuple[int, int],
    chunk_size: int = 512,
    sample_slice: Tuple[int, int] = (0, 10),
) -> Dict[str, object]:
    """Read slices and compute out-of-core chunked totals without loading full array into RAM."""
    n_rows, n_cols = shape
    mm = np.memmap(memmap_path, dtype="float64", mode="r", shape=(n_rows, n_cols))
    try:
        fare_col_idx = MEMMAP_COLUMNS.index("fare")
        book_col_idx = MEMMAP_COLUMNS.index("bookings")

        total_revenue = 0.0
        total_bookings = 0.0
        chunk_count = 0
        for start in range(0, n_rows, chunk_size):
            end = min(start + chunk_size, n_rows)
            block = mm[start:end, :]
            total_revenue += float(np.sum(block[:, fare_col_idx] * block[:, book_col_idx]))
            total_bookings += float(np.sum(block[:, book_col_idx]))
            chunk_count += 1

        s_start, s_end = sample_slice
        preview_rows = np.array(mm[s_start:min(s_end, n_rows), :], copy=True)
    finally:
        _close_memmap(mm)

    return {
        "chunks_processed": chunk_count,
        "total_bookings": int(round(total_bookings)),
        "total_revenue": round(total_revenue, 2),
        "preview_shape": preview_rows.shape,
        "preview_sample": preview_rows[:3].round(2).tolist(),
    }


def save_snapshots_hdf5(
    snapshots_df: pd.DataFrame,
    hdf5_path: Path = PROCESSED_DATA_DIR / "booking_snapshots.h5",
    chunk_rows: int = 256,
) -> Dict[str, object]:
    """Create a chunked, gzip-compressed, resizable HDF5 dataset for historical snapshots."""
    if not H5PY_AVAILABLE and not PYTABLES_AVAILABLE:
        raise RuntimeError(
            "Neither h5py nor PyTables (tables) is installed in this environment; "
            "cannot write HDF5 files."
        )

    hdf5_path.parent.mkdir(parents=True, exist_ok=True)
    numeric_data = (
        snapshots_df[MEMMAP_COLUMNS]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )
    route_bytes = snapshots_df["route"].astype(str).to_numpy(dtype="S12")
    cabin_bytes = snapshots_df["cabin"].astype(str).to_numpy(dtype="S20")
    flight_bytes = snapshots_df["flight_id"].astype(str).to_numpy(dtype="S12")

    n_rows, n_cols = numeric_data.shape
    eff_chunk = min(chunk_rows, max(1, n_rows))

    if H5PY_AVAILABLE:
        with h5py.File(hdf5_path, "w") as h5f:
            grp = h5f.create_group("historical_snapshots")
            grp.attrs["columns"] = MEMMAP_COLUMNS
            grp.attrs["description"] = "Synthetic airline historical booking snapshots"

            grp.create_dataset(
                "metrics",
                data=numeric_data,
                chunks=(eff_chunk, n_cols),
                maxshape=(None, n_cols),
                compression="gzip",
                compression_opts=4,
            )
            grp.create_dataset(
                "route",
                data=route_bytes,
                chunks=(eff_chunk,),
                maxshape=(None,),
                compression="gzip",
                compression_opts=4,
            )
            grp.create_dataset(
                "cabin",
                data=cabin_bytes,
                chunks=(eff_chunk,),
                maxshape=(None,),
                compression="gzip",
                compression_opts=4,
            )
            grp.create_dataset(
                "flight_id",
                data=flight_bytes,
                chunks=(eff_chunk,),
                maxshape=(None,),
                compression="gzip",
                compression_opts=4,
            )
        backend = "h5py"
    else:
        filters = tables.Filters(complevel=4, complib="zlib")
        with tables.open_file(str(hdf5_path), mode="w") as h5f:
            grp = h5f.create_group("/", "historical_snapshots", "Synthetic airline historical snapshots")
            h5f.create_earray(grp, "metrics", obj=numeric_data, filters=filters, chunkshape=(eff_chunk, n_cols))
            h5f.create_earray(grp, "route", obj=route_bytes, filters=filters, chunkshape=(eff_chunk,))
            h5f.create_earray(grp, "cabin", obj=cabin_bytes, filters=filters, chunkshape=(eff_chunk,))
            h5f.create_earray(grp, "flight_id", obj=flight_bytes, filters=filters, chunkshape=(eff_chunk,))
        backend = "pytables"

    return {
        "backend": backend,
        "hdf5_path": str(hdf5_path),
        "initial_rows": n_rows,
        "chunk_rows": eff_chunk,
        "compression": "gzip/zlib-4",
        "file_size_bytes": int(hdf5_path.stat().st_size),
    }


def append_snapshots_hdf5(
    new_snapshots_df: pd.DataFrame,
    hdf5_path: Path = PROCESSED_DATA_DIR / "booking_snapshots.h5",
) -> int:
    """Append new booking snapshot rows to the resizable HDF5 datasets."""
    if not hdf5_path.exists():
        raise FileNotFoundError(f"HDF5 file not found: {hdf5_path}")
    if len(new_snapshots_df) == 0:
        return 0

    numeric_new = (
        new_snapshots_df[MEMMAP_COLUMNS]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )
    route_new = new_snapshots_df["route"].astype(str).to_numpy(dtype="S12")
    cabin_new = new_snapshots_df["cabin"].astype(str).to_numpy(dtype="S20")
    flight_new = new_snapshots_df["flight_id"].astype(str).to_numpy(dtype="S12")
    add_n = len(new_snapshots_df)

    if H5PY_AVAILABLE:
        with h5py.File(hdf5_path, "a") as h5f:
            grp = h5f["historical_snapshots"]
            old_n = grp["metrics"].shape[0]
            new_n = old_n + add_n

            grp["metrics"].resize((new_n, grp["metrics"].shape[1]))
            grp["metrics"][old_n:new_n, :] = numeric_new

            for key, arr in (("route", route_new), ("cabin", cabin_new), ("flight_id", flight_new)):
                grp[key].resize((new_n,))
                grp[key][old_n:new_n] = arr
            return int(new_n)

    if PYTABLES_AVAILABLE:
        with tables.open_file(str(hdf5_path), mode="a") as h5f:
            grp = h5f.root.historical_snapshots
            grp.metrics.append(numeric_new)
            grp.route.append(route_new)
            grp.cabin.append(cabin_new)
            grp.flight_id.append(flight_new)
            return int(grp.metrics.nrows)

    raise RuntimeError("No HDF5 backend installed.")


def query_and_process_hdf5_chunks(
    hdf5_path: Path = PROCESSED_DATA_DIR / "booking_snapshots.h5",
    target_route: str = "NAG-BOM",
    chunk_size: int = 256,
) -> Dict[str, object]:
    """Read selected route records and aggregate revenue across HDF5 chunks."""
    if not hdf5_path.exists():
        raise FileNotFoundError(f"HDF5 file not found: {hdf5_path}")

    fare_idx = MEMMAP_COLUMNS.index("fare")
    book_idx = MEMMAP_COLUMNS.index("bookings")
    days_idx = MEMMAP_COLUMNS.index("days_left")
    target_bytes = target_route.encode("utf-8")

    total_rows = 0
    selected_rows = 0
    selected_revenue = 0.0
    selected_bookings = 0
    sample_days: List[int] = []
    chunks_read = 0

    def _consume_chunk(metrics_chunk: np.ndarray, route_chunk: np.ndarray) -> None:
        nonlocal total_rows, selected_rows, selected_revenue, selected_bookings, chunks_read
        chunks_read += 1
        total_rows += len(metrics_chunk)
        mask = route_chunk == target_bytes
        if np.any(mask):
            sub = metrics_chunk[mask]
            selected_rows += int(sub.shape[0])
            selected_bookings += int(np.sum(sub[:, book_idx]))
            selected_revenue += float(np.sum(sub[:, fare_idx] * sub[:, book_idx]))
            if len(sample_days) < 5:
                sample_days.extend([int(d) for d in sub[: 5 - len(sample_days), days_idx]])

    if H5PY_AVAILABLE:
        with h5py.File(hdf5_path, "r") as h5f:
            grp = h5f["historical_snapshots"]
            n_total = grp["metrics"].shape[0]
            for start in range(0, n_total, chunk_size):
                end = min(start + chunk_size, n_total)
                _consume_chunk(grp["metrics"][start:end, :], grp["route"][start:end])
    elif PYTABLES_AVAILABLE:
        with tables.open_file(str(hdf5_path), mode="r") as h5f:
            grp = h5f.root.historical_snapshots
            n_total = grp.metrics.nrows
            for start in range(0, n_total, chunk_size):
                end = min(start + chunk_size, n_total)
                _consume_chunk(grp.metrics[start:end, :], grp.route[start:end])
    else:
        raise RuntimeError("No HDF5 backend installed.")

    return {
        "total_rows_stored": total_rows,
        "chunks_processed": chunks_read,
        "selected_route": target_route,
        "selected_route_rows": selected_rows,
        "selected_route_bookings": selected_bookings,
        "selected_route_revenue": round(selected_revenue, 2),
        "sample_days_left": sample_days,
    }
