# Assignment 15 Requirement Mapping

This document maps every requirement in Assignment 15 (Units I–V) to its Python module, class/function implementation, generated output, and automated test.

## Unit I – OOP, File I/O, Exceptions & Pandas

| Assignment Requirement | Python File | Class / Function | Output / Test |
|---|---|---|---|
| OOP classes (`Flight`, `Hotel`, `Passenger`, `Reservation`, `FareClass`, `BookingManager`, `BookingCurve`, `RevenueManager`) | `src/revenue_management/unit1/models.py` | `InventoryUnit`, `Flight`, `Hotel`, `Passenger`, `Reservation`, `FareClass`, `BookingManager`, `BookingCurve`, `RevenueManager` | `tests/test_unit1.py::test_flight_and_hotel_polymorphism_and_overbooking` |
| Constructors, encapsulation, inheritance, polymorphism, overriding, relationships | `src/revenue_management/unit1/models.py` | `InventoryUnit` base (`_booked_units`, `_physical_capacity`), overridden `calculate_dynamic_rate()` & `describe_inventory()` in `Flight` / `Hotel` | `tests/test_unit1.py::test_flight_and_hotel_polymorphism_and_overbooking` |
| Custom `OverbookingLimitError` & valid/invalid scenarios | `src/revenue_management/unit1/exceptions.py`, `src/revenue_management/unit1/models.py`, `src/revenue_management/pipeline.py` | `OverbookingLimitError`, `InventoryUnit.validate_booking()`, `BookingManager.try_create_reservation()`, `run_unit1()` | `results/reports/pipeline_execution_summary.json`, `tests/test_unit1.py` |
| CSV & JSON parsing, missing fields, malformed files, export | `src/revenue_management/unit1/reservation_parser.py` | `parse_airline_reservations_csv()`, `parse_hotel_reservations_json()`, `export_processed_reservations()` | `data/processed/processed_airline_reservations.csv`, `data/processed/processed_hotel_reservations.json`, `tests/test_unit1.py::test_csv_and_json_parsing_and_malformed_handling` |
| Pandas cleaning, filtering, sorting, GroupBy, merge, `pd.merge_asof()` | `src/revenue_management/unit1/booking_curves.py` | `clean_and_prepare_snapshots()`, `align_reservations_with_historical_pace()` | `data/processed/aligned_reservations.csv`, `tests/test_unit1.py::test_pandas_merge_asof_and_booking_pace_triangles` |
| Booking-pace triangles, chained GroupBy, heatmaps | `src/revenue_management/unit1/booking_curves.py`, `src/revenue_management/unit4/visualization.py` | `build_booking_pace_triangles()`, `plot_booking_pace_heatmap()`, `plot_booking_triangle_heatmap()` | `data/processed/booking_triangle.csv`, `results/plots/02_booking_pace_heatmap.png`, `results/plots/03_booking_triangle_heatmap.png` |

## Unit II – Patsy, Statsmodels & Scikit-learn

| Assignment Requirement | Python File | Class / Function | Output / Test |
|---|---|---|---|
| Patsy formula `np.log(bookings) ~ np.log(fare) * C(cabin) * bs(days_left, df=4)` & invalid filtering | `src/revenue_management/unit2/elasticity.py` | `ELASTICITY_FORMULA`, `prepare_elasticity_dataset()`, `fit_elasticity_glm()` | `results/reports/unit2_glm_summary.txt`, `tests/test_unit2.py::test_invalid_observations_filtered_before_log` |
| Statsmodels GLM, coefficients, SEs, p-values, 95% CIs, interaction elasticity | `src/revenue_management/unit2/elasticity.py` | `fit_elasticity_glm()`, `compute_interaction_elasticities()`, `save_elasticity_outputs()` | `results/metrics/unit2_glm_coefficients.csv`, `results/metrics/unit2_elasticity_grid.csv`, `results/plots/04_price_elasticity_surface.png` |
| Scikit-learn train/test split without leakage, MAE/MSE/RMSE/R², comparison chart | `src/revenue_management/unit2/demand_validation.py`, `src/revenue_management/unit4/visualization.py` | `validate_demand_predictions()`, `save_validation_outputs()`, `plot_actual_vs_predicted_demand()` | `results/metrics/unit2_validation_metrics.json`, `results/metrics/unit2_demand_predictions.csv`, `results/plots/08_actual_vs_predicted_demand.png`, `tests/test_unit2.py::test_elasticity_glm_and_sklearn_validation` |

## Unit III – Advanced NumPy, Strides, Ufuncs & Numba

| Assignment Requirement | Python File | Class / Function | Output / Test |
|---|---|---|---|
| Multidimensional arrays, indexing, strides (`sliding_window_view`), ufuncs | `src/revenue_management/unit3/numpy_engine.py` | `compute_fare_momentum_with_strides()` | `tests/test_unit3.py::test_numpy_strides_and_reduceat` |
| Dynamic bid-price matrix using NumPy broadcasting | `src/revenue_management/unit3/bid_price.py` | `BidPriceMatrixResult`, `build_dynamic_bid_price_matrix()` | `results/metrics/unit3_bid_price_matrix.csv`, `tests/test_unit3.py::test_emsr_b_and_bid_price_matrix` |
| EMSR-b algorithm (protection levels, booking limits, weighted fares, `np.maximum.reduceat()`) | `src/revenue_management/unit3/emsr_b.py`, `src/revenue_management/unit3/numpy_engine.py` | `compute_emsr_b_for_flight()`, `run_emsr_b_across_fleet()`, `compute_grouped_cabin_max_with_reduceat()` | `results/metrics/unit3_emsr_b_summary.csv`, `tests/test_unit3.py::test_emsr_b_and_bid_price_matrix` |
| Numba `@vectorize` acceleration & warm-up-adjusted timing benchmark | `src/revenue_management/unit3/numpy_engine.py` | `numba_expected_revenue_ufunc()`, `benchmark_vectorize_vs_baseline()` | `results/reports/pipeline_execution_summary.json`, `tests/test_unit3.py::test_numba_vectorize_benchmark` |

## Unit IV – Structured Arrays, HDF5, Memmap, `@njit(parallel=True)` & Visualization

| Assignment Requirement | Python File | Class / Function | Output / Test |
|---|---|---|---|
| NumPy structured arrays & field operations | `src/revenue_management/unit4/structured_data.py` | `BOOKING_SNAPSHOT_DTYPE`, `dataframe_to_structured_array()`, `summarize_structured_array()` | `tests/test_unit4.py::test_structured_array_and_memmap` |
| `np.memmap` out-of-core write & chunked retrieval | `src/revenue_management/unit4/storage.py` | `save_snapshots_memmap()`, `read_memmap_in_chunks()` | `data/processed/booking_snapshots.memmap`, `tests/test_unit4.py::test_structured_array_and_memmap` |
| Chunked compressed HDF5 save, append, query | `src/revenue_management/unit4/storage.py` | `save_snapshots_hdf5()`, `append_snapshots_hdf5()`, `query_and_process_hdf5_chunks()` | `data/processed/booking_snapshots.h5`, `tests/test_unit4.py::test_hdf5_chunked_storage_and_append` |
| `@njit(parallel=True)` pricing simulator for flights and hotels | `src/revenue_management/unit4/simulator.py` | `_simulate_kernel_numba()`, `prepare_simulation_inputs()`, `run_parallel_pricing_simulator()` | `results/metrics/unit4_simulator_results.csv`, `tests/test_unit4.py::test_parallel_pricing_simulator` |
| Matplotlib & Seaborn charts saved in `results/plots/` | `src/revenue_management/unit4/visualization.py` | `plot_booking_curves()` .. `plot_dl_model_comparison()` | `results/plots/01_booking_curves.png` .. `09_dl_model_comparison.png` |

## Unit V – PySpark & Deep Learning

| Assignment Requirement | Python File | Class / Function | Output / Test |
|---|---|---|---|
| PySpark 5-source ingestion, cleaning, joins, route & customer behavior | `src/revenue_management/unit5/spark_pipeline.py` | `run_pyspark_pipeline()` | `results/metrics/unit5_spark_route_summary.csv`, `results/metrics/unit5_spark_customer_behavior.csv`, `tests/test_unit5.py::test_pyspark_skewed_join_and_catalyst_plans` |
| Catalyst query plans (`explain(mode="formatted")`), skewed route join, AQE & salting | `src/revenue_management/unit5/spark_pipeline.py` | `run_pyspark_pipeline()`, `_capture_explain()` | `results/reports/unit5_catalyst_plans.txt`, `tests/test_unit5.py::test_pyspark_skewed_join_and_catalyst_plans` |
| Multi-task Keras model (regression + classification, saving) | `src/revenue_management/unit5/keras_model.py` | `train_and_evaluate_keras()` | `models/keras_multitask_revenue.keras`, `tests/test_unit5.py::test_keras_multitask_training` |
| Equivalent PyTorch multi-task model (`nn.Module`, training/val loop, saving) | `src/revenue_management/unit5/pytorch_model.py` | `MultiTaskRevenueNet`, `train_and_evaluate_pytorch()` | `models/pytorch_multitask_revenue.pt`, `tests/test_unit5.py::test_pytorch_multitask_training` |
| Keras vs PyTorch comparison metrics & graph | `src/revenue_management/unit5/common.py`, `src/revenue_management/unit4/visualization.py` | `evaluate_multitask_predictions()`, `build_model_comparison_dataframe()`, `plot_dl_model_comparison()` | `results/metrics/unit5_model_comparison.csv`, `results/plots/09_dl_model_comparison.png` |
| FastAI supplementary tabular learning | `src/revenue_management/unit5/fastai_model.py` | `run_fastai_tabular_demo()` | `results/metrics/unit5_model_comparison.csv`, `tests/test_unit5.py::test_fastai_and_comparison_builder` |
