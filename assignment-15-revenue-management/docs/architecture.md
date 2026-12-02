# System Architecture

## Overview

The **Dynamic Airline & Hospitality Revenue Management & Price Elasticity System** connects five functional units into a unified Python pipeline (`src/revenue_management/`). All five units share deterministic synthetic data produced by `data_generator.py` and run either individually (`python run.py --unit <1..5>`) or sequentially (`python run.py`).

```text
Synthetic Data Generator (data_generator.py)
   ├── data/raw/ (CSV airline reservations, JSON hotel reservations)
   └── data/synthetic/ (flight snapshots, hotel bookings, clickstream/search/booking/cancel logs)
          │
          ▼
[Unit I] OOP Inventory, Exceptions & Pandas Booking-Pace Engine
   ├── models.py (InventoryUnit -> Flight / Hotel, FareClass, Passenger, Reservation, BookingManager, BookingCurve, RevenueManager)
   ├── exceptions.py (OverbookingLimitError, InvalidReservationError)
   ├── reservation_parser.py (CSV/JSON validation, imputation, export)
   └── booking_curves.py (pd.merge_asof alignment, chained GroupBy triangles)
          │
          ▼
[Unit II] Price Elasticity & Demand Validation
   ├── elasticity.py (Patsy log-log spline formula + Statsmodels Gaussian GLM + exact interaction elasticity)
   └── demand_validation.py (Flight-grouped GroupShuffleSplit, GLM & Ridge MAE/MSE/RMSE/R²)
          │
          ▼
[Unit III] Airline Inventory Optimization & High-Speed NumPy/Numba
   ├── numpy_engine.py (stride sliding_window_view, np.maximum.reduceat, Numba @vectorize benchmark)
   ├── emsr_b.py (Belobaba EMSR-b protection levels, booking limits, survival bid-price curve)
   └── bid_price.py (4D broadcasted bid-price & acceptance tensors)
          │
          ▼
[Unit IV] Out-of-Core Storage, Parallel Simulator & Visualization
   ├── structured_data.py (typed NumPy structured arrays & field slicing)
   ├── storage.py (chunked np.memmap + chunked/compressed/resizable HDF5)
   ├── simulator.py (Numba @njit(parallel=True) grid-search pricing simulator for flights & hotels)
   └── visualization.py (Matplotlib/Seaborn plots saved to results/plots/)
          │
          ▼
[Unit V] Big Data Clickstream & Multi-Task Deep Learning
   ├── spark_pipeline.py (PySpark 5-log funnel + Catalyst skewed-join AQE/salting plans)
   ├── common.py (leakage-free StandardScaler + OneHotEncoder train/val/test pipeline)
   ├── keras_model.py (multi-task shared-trunk neural network)
   ├── pytorch_model.py (equivalent PyTorch nn.Module with MSE + BCEWithLogitsLoss)
   └── fastai_model.py (supplementary FastAI TabularLearner)
```

## Key Design Decisions

1. **Polymorphic Inventory Base (`InventoryUnit`)**: Both `Flight` and `Hotel` sell time-perishable capacity with overbooking tolerance (`max_bookable_capacity()`), so they share capacity validation and override `calculate_dynamic_rate()` and `describe_inventory()` with domain-specific pricing curves.
2. **Leakage-Free Validation Splits**: Unit II uses `GroupShuffleSplit` grouped by `flight_id` so snapshots of the same flight never appear in both training and test folds, and Unit V fits `ColumnTransformer` strictly on the training split.
3. **Graceful Optional Runtime Isolation**: Optional heavy runtimes (`h5py`, `numba`, `pyspark`, `tensorflow`/`keras`, `torch`, `fastai`) report their availability explicitly rather than crashing independent units if a package lacks prebuilt wheels for the host Python ABI.
