"""Unit IV: Structured arrays, memmap, HDF5 storage, parallel simulator, and plots."""

from .simulator import (
    NUMBA_PARALLEL_AVAILABLE,
    prepare_simulation_inputs,
    run_parallel_pricing_simulator,
)
from .storage import (
    H5PY_AVAILABLE,
    MEMMAP_COLUMNS,
    PYTABLES_AVAILABLE,
    append_snapshots_hdf5,
    query_and_process_hdf5_chunks,
    read_memmap_in_chunks,
    save_snapshots_hdf5,
    save_snapshots_memmap,
)
from .structured_data import (
    BOOKING_SNAPSHOT_DTYPE,
    dataframe_to_structured_array,
    summarize_structured_array,
)
from .visualization import (
    plot_actual_vs_predicted_demand,
    plot_booking_curves,
    plot_booking_pace_heatmap,
    plot_booking_triangle_heatmap,
    plot_dl_model_comparison,
    plot_dynamic_price_vs_days_left,
    plot_fare_class_demand,
    plot_price_elasticity_surface,
    plot_revenue_comparison,
)

__all__ = [
    "BOOKING_SNAPSHOT_DTYPE",
    "H5PY_AVAILABLE",
    "MEMMAP_COLUMNS",
    "NUMBA_PARALLEL_AVAILABLE",
    "PYTABLES_AVAILABLE",
    "append_snapshots_hdf5",
    "dataframe_to_structured_array",
    "plot_actual_vs_predicted_demand",
    "plot_booking_curves",
    "plot_booking_pace_heatmap",
    "plot_booking_triangle_heatmap",
    "plot_dl_model_comparison",
    "plot_dynamic_price_vs_days_left",
    "plot_fare_class_demand",
    "plot_price_elasticity_surface",
    "plot_revenue_comparison",
    "prepare_simulation_inputs",
    "query_and_process_hdf5_chunks",
    "read_memmap_in_chunks",
    "run_parallel_pricing_simulator",
    "save_snapshots_hdf5",
    "save_snapshots_memmap",
    "summarize_structured_array",
]
