"""End-to-end integration pipeline orchestrating Units I through V."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from .config import (
    METRICS_DIR,
    PLOTS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    RAW_DATA_DIR,
    REPORTS_DIR,
    SYNTHETIC_DATA_DIR,
    ensure_directories,
)
from .data_generator import generate_all_datasets
from .unit1 import (
    BookingManager,
    OverbookingLimitError,
    Passenger,
    RevenueManager,
    export_processed_reservations,
    extract_sample_booking_curves,
    parse_airline_reservations_csv,
    parse_hotel_reservations_json,
    populate_booking_manager_from_records,
    run_unit1_pandas_pipeline,
)
from .unit2 import (
    fit_elasticity_glm,
    save_elasticity_outputs,
    save_validation_outputs,
    validate_demand_predictions,
)
from .unit3 import (
    benchmark_vectorize_vs_baseline,
    build_dynamic_bid_price_matrix,
    compute_fare_momentum_with_strides,
    run_emsr_b_across_fleet,
)
from .unit4 import (
    append_snapshots_hdf5,
    dataframe_to_structured_array,
    plot_actual_vs_predicted_demand,
    plot_booking_curves,
    plot_booking_pace_heatmap,
    plot_booking_triangle_heatmap,
    plot_dl_model_comparison,
    plot_dynamic_price_vs_days_left,
    plot_fare_class_demand,
    plot_price_elasticity_surface,
    plot_revenue_comparison,
    query_and_process_hdf5_chunks,
    read_memmap_in_chunks,
    run_parallel_pricing_simulator,
    save_snapshots_hdf5,
    save_snapshots_memmap,
    summarize_structured_array,
)
from .unit5 import (
    build_model_comparison_dataframe,
    prepare_multitask_datasets,
    run_fastai_tabular_demo,
    run_pyspark_pipeline,
    train_and_evaluate_keras,
    train_and_evaluate_pytorch,
)


def _ensure_datasets_exist(force_regenerate: bool = False) -> Dict[str, Path]:
    required = [
        SYNTHETIC_DATA_DIR / "flights_snapshots.csv",
        SYNTHETIC_DATA_DIR / "hotel_bookings.csv",
        SYNTHETIC_DATA_DIR / "clickstream_searches.csv",
        RAW_DATA_DIR / "airline_reservations.csv",
        RAW_DATA_DIR / "hotel_reservations.json",
    ]
    if force_regenerate or not all(p.exists() for p in required):
        print("[Data] Generating synthetic airline, hotel, and clickstream datasets...")
        return generate_all_datasets(seed=RANDOM_SEED)
    return {
        "flights_snapshots": SYNTHETIC_DATA_DIR / "flights_snapshots.csv",
        "hotel_bookings": SYNTHETIC_DATA_DIR / "hotel_bookings.csv",
        "clickstream_searches": SYNTHETIC_DATA_DIR / "clickstream_searches.csv",
        "airline_csv": RAW_DATA_DIR / "airline_reservations.csv",
        "hotel_json": RAW_DATA_DIR / "hotel_reservations.json",
    }


def run_unit1() -> Dict[str, object]:
    """Execute Unit I: OOP booking engine, OverbookingLimitError, File I/O, Pandas triangles."""
    print("\n=== UNIT I: OOP, File I/O, Exceptions & Booking-Pace Triangles ===")
    _ensure_datasets_exist()

    airline_df, airline_report = parse_airline_reservations_csv(RAW_DATA_DIR / "airline_reservations.csv")
    hotel_df, hotel_report = parse_hotel_reservations_json(RAW_DATA_DIR / "hotel_reservations.json")
    exported = export_processed_reservations(airline_df, hotel_df)

    manager: BookingManager = populate_booking_manager_from_records(airline_df, hotel_df)

    # Explicit valid vs invalid overbooking demonstration
    first_flight_id = str(airline_df["flight_id"].iloc[0])
    target_flight = manager.inventories[first_flight_id]
    remaining_allowable = target_flight.available_with_overbooking()
    test_pax = Passenger("PAX-DEMO-999", "Aarav Deshmukh", "aarav.d@example.in", loyalty_tier="Gold")

    overbooking_demo = {"flight_id": first_flight_id, "max_allowable_cap": target_flight.max_bookable_capacity()}
    if remaining_allowable >= 1:
        ok_valid, _, msg_valid = manager.try_create_reservation(
            reservation_id="AIR-DEMO-VALID",
            passenger=test_pax,
            unit_id=first_flight_id,
            units=1,
            booking_date=pd.to_datetime(airline_df["booking_date"].iloc[0]).date(),
            days_left=5,
            cabin_or_room="Economy",
            fare_class_code="M",
        )
        overbooking_demo["valid_booking_accepted"] = ok_valid
        overbooking_demo["valid_status"] = msg_valid

    excess_seats = target_flight.available_with_overbooking() + 5
    overbooking_caught = False
    overbooking_error_msg = ""
    try:
        manager.create_reservation(
            reservation_id="AIR-DEMO-OVERBOOK",
            passenger=test_pax,
            unit_id=first_flight_id,
            units=excess_seats,
            booking_date=pd.to_datetime(airline_df["booking_date"].iloc[0]).date(),
            days_left=2,
            cabin_or_room="Economy",
            fare_class_code="Y",
        )
    except OverbookingLimitError as exc:
        overbooking_caught = True
        overbooking_error_msg = str(exc)

    overbooking_demo["invalid_booking_caught"] = overbooking_caught
    overbooking_demo["exception_message"] = overbooking_error_msg

    snapshots_df = pd.read_csv(SYNTHETIC_DATA_DIR / "flights_snapshots.csv")
    aligned_res, triangles = run_unit1_pandas_pipeline(snapshots_df, airline_df)

    rev_mgr = RevenueManager(manager)
    for cid, curve in extract_sample_booking_curves(snapshots_df).items():
        rev_mgr.register_curve(curve)

    portfolio = rev_mgr.portfolio_summary()
    plot_booking_curves(snapshots_df, PLOTS_DIR)
    plot_booking_pace_heatmap(triangles["route_pace_matrix"], PLOTS_DIR)
    plot_booking_triangle_heatmap(triangles["booking_triangle"], PLOTS_DIR)

    print(
        f"  Parsed {airline_report.valid_rows} airline CSV rows (repaired {airline_report.missing_fields_repaired}) "
        f"and {hotel_report.valid_rows} hotel JSON rows."
    )
    print(f"  OverbookingLimitError verified: {overbooking_caught}")
    print(f"  Portfolio booked units: {portfolio['total_booked_units']} | Revenue: INR {portfolio['total_revenue']:,.2f}")

    return {
        "airline_parse": airline_report.__dict__,
        "hotel_parse": hotel_report.__dict__,
        "exported_files": {k: str(v) for k, v in exported.items()},
        "overbooking_demo": overbooking_demo,
        "portfolio_summary": portfolio,
        "aligned_rows": len(aligned_res),
        "triangles": triangles,
    }


def run_unit2() -> Dict[str, object]:
    """Execute Unit II: Patsy log-log spline GLM elasticity and Scikit-learn validation."""
    print("\n=== UNIT II: Patsy, Statsmodels GLM & Scikit-learn Validation ===")
    _ensure_datasets_exist()
    snapshots_df = pd.read_csv(SYNTHETIC_DATA_DIR / "flights_snapshots.csv")

    elasticity_res = fit_elasticity_glm(snapshots_df)
    saved_glm = save_elasticity_outputs(elasticity_res)

    val_res = validate_demand_predictions(snapshots_df)
    saved_val = save_validation_outputs(val_res)

    plot_price_elasticity_surface(elasticity_res.elasticity_grid, PLOTS_DIR)
    plot_actual_vs_predicted_demand(val_res.predictions_df, PLOTS_DIR)

    mean_by_cabin = (
        elasticity_res.elasticity_grid.groupby("cabin")["price_elasticity"].mean().round(3).to_dict()
    )
    print(f"  Mean Estimated Price Elasticity by Cabin: {mean_by_cabin}")
    print(
        f"  Held-Out GLM -> Log R2: {val_res.glm_metrics['log_r2']} | "
        f"Count RMSE: {val_res.glm_metrics['count_rmse']} | Count MAE: {val_res.glm_metrics['count_mae']}"
    )

    return {
        "n_observations": elasticity_res.n_observations,
        "n_invalid_filtered": elasticity_res.n_invalid_filtered,
        "mean_elasticity_by_cabin": mean_by_cabin,
        "elasticity_grid": elasticity_res.elasticity_grid,
        "glm_metrics": val_res.glm_metrics,
        "ridge_metrics": val_res.ridge_metrics,
        "saved_files": {**saved_glm, **saved_val},
    }


def run_unit3() -> Dict[str, object]:
    """Execute Unit III: Advanced NumPy, EMSR-b, Bid-Price Matrices, and Numba @vectorize."""
    print("\n=== UNIT III: Advanced NumPy, EMSR-b, Bid-Price Matrix & Numba ===")
    _ensure_datasets_exist()
    snapshots_df = pd.read_csv(SYNTHETIC_DATA_DIR / "flights_snapshots.csv")

    # Strided rolling fare momentum matrix (flights x sorted days_left)
    pivot_fares = (
        snapshots_df[snapshots_df["fare_class"] == "M"]
        .pivot(index="flight_id", columns="days_left", values="fare")
    )
    pivot_fares = pivot_fares[sorted(pivot_fares.columns, reverse=True)].dropna()
    stride_summary = compute_fare_momentum_with_strides(pivot_fares.to_numpy(), window_size=3)

    emsr_out = run_emsr_b_across_fleet(snapshots_df, max_flights=12)
    bid_out = build_dynamic_bid_price_matrix(emsr_out["flight_results"])
    numba_bench = benchmark_vectorize_vs_baseline()

    plot_fare_class_demand(snapshots_df, PLOTS_DIR)

    print(
        f"  EMSR-b computed across {len(emsr_out['flight_results'])} flights | "
        f"Bid-price tensor shape: {bid_out.bid_price_tensor.shape}"
    )
    print(
        f"  Stride window shape: {stride_summary['window_shape']} | "
        f"Numba available: {numba_bench['numba_available']} | "
        f"Speedup vs Python loop: {numba_bench['speedup_vs_python_baseline']}x"
    )

    return {
        "stride_source_shape": stride_summary["source_shape"],
        "stride_window_shape": stride_summary["window_shape"],
        "emsr_summary_df": emsr_out["summary_table"],
        "emsr_summary_csv": emsr_out["summary_csv"],
        "bid_tensor_shape": list(bid_out.bid_price_tensor.shape),
        "bid_acceptance_rate": round(float(bid_out.acceptance_mask.mean()), 4),
        "numba_benchmark": numba_bench,
    }


def run_unit4(
    elasticity_grid: Optional[pd.DataFrame] = None,
    emsr_summary_df: Optional[pd.DataFrame] = None,
) -> Dict[str, object]:
    """Execute Unit IV: Structured arrays, memmap, HDF5, parallel simulator, and plots."""
    print("\n=== UNIT IV: Structured Arrays, Memmap, HDF5, Parallel Simulator & Plots ===")
    _ensure_datasets_exist()
    snapshots_df = pd.read_csv(SYNTHETIC_DATA_DIR / "flights_snapshots.csv")
    hotel_df = pd.read_csv(SYNTHETIC_DATA_DIR / "hotel_bookings.csv")

    # A. Structured Array
    struct_arr = dataframe_to_structured_array(snapshots_df)
    struct_summary = summarize_structured_array(struct_arr)

    # B. Memmap
    memmap_meta = save_snapshots_memmap(snapshots_df)
    memmap_read = read_memmap_in_chunks(
        memmap_path=Path(str(memmap_meta["memmap_path"])),
        shape=tuple(memmap_meta["shape"]),  # type: ignore[arg-type]
    )

    # C. HDF5 (if h5py or PyTables is available)
    hdf5_info: Dict[str, object]
    try:
        h5_save = save_snapshots_hdf5(snapshots_df.iloc[:-20])
        new_rows_total = append_snapshots_hdf5(snapshots_df.iloc[-20:])
        h5_query = query_and_process_hdf5_chunks(target_route="NAG-BOM")
        hdf5_info = {"available": True, "save": h5_save, "rows_after_append": new_rows_total, "query": h5_query}
    except RuntimeError as exc:
        hdf5_info = {"available": False, "reason": str(exc)}

    # D. Parallel Dynamic-Pricing Simulator
    sim_out = run_parallel_pricing_simulator(snapshots_df, hotel_df, elasticity_grid=elasticity_grid)

    # E. Visualizations
    if emsr_summary_df is None:
        emsr_csv = METRICS_DIR / "unit3_emsr_b_summary.csv"
        emsr_summary_df = pd.read_csv(emsr_csv) if emsr_csv.exists() else pd.DataFrame()

    plot_dynamic_price_vs_days_left(snapshots_df, sim_out["results_df"], PLOTS_DIR)
    plot_revenue_comparison(emsr_summary_df, sim_out["results_df"], PLOTS_DIR)

    print(
        f"  Structured array bytes: {struct_summary['total_bytes']:,} | "
        f"Memmap chunks: {memmap_read['chunks_processed']} | HDF5 available: {hdf5_info['available']}"
    )
    print(
        f"  Simulator ({sim_out['assets_simulated']} assets, Numba parallel={sim_out['numba_parallel_available']}): "
        f"Lift = {sim_out['overall_revenue_lift_pct']}%"
    )

    return {
        "structured_array": struct_summary,
        "memmap": {**memmap_meta, **memmap_read},
        "hdf5": hdf5_info,
        "simulator": {k: v for k, v in sim_out.items() if k != "results_df"},
    }


def run_unit5() -> Dict[str, object]:
    """Execute Unit V: PySpark clickstream + Catalyst plans, Keras, PyTorch, and FastAI."""
    print("\n=== UNIT V: PySpark, Catalyst Plans, Keras, PyTorch & FastAI ===")
    _ensure_datasets_exist()
    clickstream_df = pd.read_csv(SYNTHETIC_DATA_DIR / "clickstream_searches.csv")

    spark_res = run_pyspark_pipeline(SYNTHETIC_DATA_DIR)
    dl_data = prepare_multitask_datasets(clickstream_df)

    keras_res = train_and_evaluate_keras(dl_data)
    pytorch_res = train_and_evaluate_pytorch(dl_data)
    fastai_res = run_fastai_tabular_demo(clickstream_df)

    comp_df = build_model_comparison_dataframe(
        {"Keras": keras_res, "PyTorch": pytorch_res, "FastAI": fastai_res}
    )
    if not comp_df.empty:
        plot_dl_model_comparison(comp_df, PLOTS_DIR)

    print(f"  PySpark available/succeeded: {spark_res.get('available')}")
    if not spark_res.get("available"):
        print(f"    -> Note: {spark_res.get('reason')}")
    print(f"  Keras available: {keras_res.get('available')} | PyTorch available: {pytorch_res.get('available')} | FastAI available: {fastai_res.get('available')}")

    return {
        "spark": {k: v for k, v in spark_res.items() if k != "route_summary"},
        "keras": keras_res,
        "pytorch": pytorch_res,
        "fastai": fastai_res,
        "comparison_rows": len(comp_df),
    }


def run_full_pipeline(force_regenerate: bool = False) -> Dict[str, object]:
    """Run all five units end-to-end and write consolidated JSON & Markdown summary."""
    ensure_directories()
    _ensure_datasets_exist(force_regenerate=force_regenerate)

    u1 = run_unit1()
    u2 = run_unit2()
    u3 = run_unit3()
    u4 = run_unit4(
        elasticity_grid=u2.get("elasticity_grid"),  # type: ignore[arg-type]
        emsr_summary_df=u3.get("emsr_summary_df"),  # type: ignore[arg-type]
    )
    u5 = run_unit5()

    summary_payload = {
        "unit1": {k: v for k, v in u1.items() if k != "triangles"},
        "unit2": {k: v for k, v in u2.items() if k != "elasticity_grid"},
        "unit3": {k: v for k, v in u3.items() if k != "emsr_summary_df"},
        "unit4": u4,
        "unit5": u5,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_json_path = REPORTS_DIR / "pipeline_execution_summary.json"
    summary_json_path.write_text(json.dumps(summary_payload, indent=2, default=str), encoding="utf-8")

    summary_md_path = REPORTS_DIR / "revenue_management_summary.md"
    summary_md_path.write_text(_format_markdown_report(summary_payload), encoding="utf-8")

    print(f"\n[Complete] Consolidated summary saved to: {summary_json_path}")
    print(f"[Complete] Executive report saved to:   {summary_md_path}")
    return summary_payload


def _format_markdown_report(summary: Dict[str, object]) -> str:
    """Format a concise Markdown report strictly from measured pipeline outputs."""
    u1 = summary["unit1"]  # type: ignore[index]
    u2 = summary["unit2"]  # type: ignore[index]
    u3 = summary["unit3"]  # type: ignore[index]
    u4 = summary["unit4"]  # type: ignore[index]
    u5 = summary["unit5"]  # type: ignore[index]

    lines = [
        "# Revenue Management Pipeline Execution Report",
        "",
        "## Unit I: Booking Engine & Data Ingestion",
        f"- Airline CSV valid rows: `{u1['airline_parse']['valid_rows']}` (repaired `{u1['airline_parse']['missing_fields_repaired']}`)",
        f"- Hotel JSON valid rows: `{u1['hotel_parse']['valid_rows']}` (repaired `{u1['hotel_parse']['missing_fields_repaired']}`)",
        f"- OverbookingLimitError caught in validation test: `{u1['overbooking_demo']['invalid_booking_caught']}`",
        f"- Portfolio booked units: `{u1['portfolio_summary']['total_booked_units']}` | Total revenue: `INR {u1['portfolio_summary']['total_revenue']:,.2f}`",
        "",
        "## Unit II: Price Elasticity & Demand Validation",
        f"- Observations modeled: `{u2['n_observations']}` (filtered `{u2['n_invalid_filtered']}` invalid rows)",
        f"- Mean Price Elasticity by Cabin: `{u2['mean_elasticity_by_cabin']}`",
        f"- Held-Out GLM Metrics: `{u2['glm_metrics']}`",
        f"- Held-Out Ridge Metrics: `{u2['ridge_metrics']}`",
        "",
        "## Unit III: EMSR-b & Numba Acceleration",
        f"- Bid-Price Tensor Shape: `{u3['bid_tensor_shape']}` | Acceptance Rate: `{u3['bid_acceptance_rate']}`",
        f"- Numba Available: `{u3['numba_benchmark']['numba_available']}` | Speedup vs Python loop: `{u3['numba_benchmark']['speedup_vs_python_baseline']}x`",
        "",
        "## Unit IV: Storage & Parallel Pricing Simulator",
        f"- Structured Array Bytes: `{u4['structured_array']['total_bytes']}` | Memmap Chunks: `{u4['memmap']['chunks_processed']}`",
        f"- HDF5 Available: `{u4['hdf5']['available']}`",
        f"- Simulator Assets: `{u4['simulator']['assets_simulated']}` | Revenue Lift: `{u4['simulator']['overall_revenue_lift_pct']}%`",
        "",
        "## Unit V: PySpark & Deep Learning",
        f"- PySpark Available/Executed: `{u5['spark'].get('available')}`",
        f"- Keras Available: `{u5['keras'].get('available')}` | PyTorch Available: `{u5['pytorch'].get('available')}` | FastAI Available: `{u5['fastai'].get('available')}`",
    ]
    if u5["pytorch"].get("available"):
        lines.append(f"- PyTorch Regression: `{u5['pytorch']['regression_metrics']}`")
        lines.append(f"- PyTorch Classification: `{u5['pytorch']['classification_metrics']}`")
    if u5["keras"].get("available"):
        lines.append(f"- Keras Regression: `{u5['keras']['regression_metrics']}`")
        lines.append(f"- Keras Classification: `{u5['keras']['classification_metrics']}`")
    if u5["fastai"].get("available"):
        lines.append(f"- FastAI Classification: `{u5['fastai']['classification_metrics']}`")
    lines.append("")
    return "\n".join(lines)
