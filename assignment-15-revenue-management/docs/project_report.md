# Academic Project Report

**Project Title:** Dynamic Airline & Hospitality Revenue Management & Price Elasticity System  
**Institution:** Ramdeobaba University, Nagpur  
**Department:** CSE (Honors in AIML)  
**Subject:** Advanced Python for Machine Learning — Assignment 15  

---

## 1. Executive Summary

This project implements an integrated five-unit revenue management pipeline for Indian domestic airline corridors anchored around Nagpur (`NAG-DEL`, `NAG-BOM`, `DEL-BOM`, `BLR-DEL`, `BOM-GOI`, `HYD-BLR`) and six hospitality properties. All datasets are synthetically generated with fixed random seed `42` to preserve realistic causal links among ticket prices, booking lead time (`days_left`), search intent, inventory capacity, and cancellation behaviour without external APIs.

## 2. Implementation Summary by Unit

### Unit I – Object-Oriented Inventory, Exceptions, File I/O & Pandas
- Implemented `InventoryUnit` base class inherited by `Flight` and `Hotel`, demonstrating encapsulation (`_booked_units`, `_physical_capacity`), polymorphism, and method overriding (`calculate_dynamic_rate()`, `describe_inventory()`).
- Implemented custom `OverbookingLimitError` enforcing capacity plus configured overbooking buffers (e.g., 8% on flights, 6% on hotels). Valid bookings succeed while excess requests (`186` seats on `RM-114` with `181` remaining overbooking capacity) raise informative domain exceptions.
- Parsed `180` airline CSV reservations (repairing `10` missing email/fare fields) and `120` hotel JSON reservations (repairing `9` missing fields), aligned them with historical booking snapshots using `pd.merge_asof()`, and constructed booking-pace triangles via chained `groupby` aggregations.

### Unit II – Price Elasticity & Demand Validation
- Fitted the Patsy log-log B-spline GLM (`np.log(bookings) ~ np.log(fare) * C(cabin) * bs(days_left, df=4)`) across `3,696` valid booking observations using `sm.families.Gaussian()`.
- Computed exact marginal elasticities across all cabin and lead-time interaction terms via design-matrix finite differences ($\Delta X \beta$) and extracted 95% confidence intervals.
- Measured mean elasticities confirm expected economic sensitivity: **Economy** (`-1.345`), **Premium Economy** (`-1.023`), and **Business** (`-0.620`). Price sensitivity declines monotonically as departure nears (e.g., Economy shifts from `-1.6723` at `60` days left to `-1.1637` at `1` day left).
- Validated out-of-sample demand predictions using `GroupShuffleSplit` grouped by `flight_id` (`2,772` train / `924` test rows) to eliminate snapshot leakage. Held-out GLM achieved **Log R² = `0.9066`**, **Count MAE = `3.5422`**, **Count RMSE = `5.3605`**, outperforming a Ridge regression baseline (**Log R² = `0.8941`**).

### Unit III – Advanced NumPy, EMSR-b & Numba Acceleration
- Used `sliding_window_view` over strided 2D fare matrices `(48, 11) -> (48, 9, 3)` to track rolling 3-checkpoint fare momentum.
- Implemented Belobaba's EMSR-b algorithm across 12 representative flights (2 per route) using cumulative demand means, independent variance pooling, demand-weighted average fares, and nested protection levels/booking limits validated against physical capacity.
- Applied `np.maximum.reduceat()` across contiguous cabin groups (`Business`, `Premium Economy`, `Economy`) to compute cabin-level marginal seat price envelopes, and broadcasted a 4D bid-price tensor `(12, 7, 11, 5)` yielding a `20.52%` acceptance rate across grid points.
- Benchmarked `@vectorize` ufunc vs pure Python loop over `200,000` pricing scenarios after JIT warm-up (`0.000080s`): Numba (`0.004149s`) achieved a **`53.16x` speedup** over the Python baseline (`0.181501s`) and `2.75x` over NumPy vectorization (`0.011405s`) with zero numerical discrepancy (`max_abs_diff = 0.0`).

### Unit IV – Structured Arrays, Out-of-Core Storage, Parallel Simulator & Visualization
- Converted `3,696` historical snapshots into a typed NumPy structured array (`244` bytes/record, `901,824` bytes total) supporting field-level filtering and route revenue summation.
- Persisted numeric matrices in chunked `np.memmap` (`236,544` bytes, processed in `8` out-of-core chunks totaling `107,260` bookings).
- Implemented chunked/compressed/resizable HDF5 helpers in `storage.py` (`h5py` + `tables`); noted environmental limitation on Windows Python `3.15.2` (Section 4).
- Executed a Numba `@njit(parallel=True)` grid-search pricing simulator across `5,208` combined airline (`3,696`) and hotel (`1,512`) inventory states in **`0.000544s`** (after `0.9938s` compile warm-up), achieving a **`16.19%` expected revenue lift** (`INR 304,181,215.26` dynamic vs `INR 261,789,351.45` static baseline).
- Saved nine Matplotlib/Seaborn plots to `results/plots/`.

### Unit V – PySpark Catalyst Optimization & Multi-Task Deep Learning
- Ingested all five log tables (`8,000` clickstream, `8,000` flight searches, `1,500` hotel searches, `2,400` bookings, `596` cancellations) in PySpark `4.3.0` on Java `26.0.1`.
- Compared three Catalyst query plans for a skewed route-key join (`DEL-BOM`: `2,756` searches vs `HYD-BLR`: `407`): unoptimized `SortMergeJoin`, Catalyst AQE + `BroadcastHashJoin`, and 4-bucket explicit key salting (`concat_ws('_', route, salt)`). All three verified exact row-count parity (`8,000` joined rows).
- Trained comparable shared-trunk multi-task neural networks on leakage-free standardized/one-hot splits:
  - **Keras 3 (`torch` backend):** Demand `MAE = 1.2016`, `RMSE = 1.4999`, `R² = 0.8651`; Cancellation `Accuracy = 0.7087`, `Precision = 0.6940`, `Recall = 0.7734`, `F1 = 0.7316`, `ROC-AUC = 0.7825`.
  - **PyTorch (`nn.Module`):** Demand `MAE = 1.1392`, `RMSE = 1.4319`, `R² = 0.8770`; Cancellation `Accuracy = 0.6869`, `Precision = 0.6636`, `Recall = 0.7905`, `F1 = 0.7215`, `ROC-AUC = 0.7662`.
  - **FastAI (`TabularLearner` supplementary):** Cancellation `Accuracy = 0.6913`, `Precision = 0.7287`, `Recall = 0.6706`, `F1 = 0.6984`, `ROC-AUC = 0.7661`.

## 3. Challenges & Solutions

1. **Python `3.15.2` Wheel Availability & HDF5/TensorFlow Constraints:** Prebuilt `cp315-win_amd64` wheels were unavailable on PyPI for `tensorflow` and `h5py` (sdist compilation failed due to missing system `hdf5.dll` and MSVC toolchain). Resolved by running Keras 3 on the `torch` backend (`keras 3.15.1` + `torch 2.15.0`) with JSON+NPZ model persistence fallback, while keeping chunked `h5py`/PyTables implementations tested via explicit environment guards.
2. **Elasticity Confounding in Synthetic Data:** Initial route popularity scaled positively with base fares, creating cross-route confounding that attenuated estimated price elasticity. Decoupling cabin reference fares from route volume and widening promotional price shocks restored unbiased negative elasticities (`-1.345` Economy vs `-0.620` Business).
3. **EMSR-b Unconstrained Checkpoint Aggregation:** Summing snapshot counts across 11 checkpoints overstated single-flight demand (`>1,800` requests for 210 seats), closing all economy buckets. Normalizing checkpoint averages to realistic `~1.12x` load factor yielded well-calibrated nested protection levels across all seven fare classes.
4. **Windows PySpark Loopback & `PYSPARK_PYTHON`:** Explicitly binding `PYSPARK_PYTHON` and `PYSPARK_DRIVER_PYTHON` to `.venv\Scripts\python.exe` and auto-detecting `JAVA_HOME` prevented worker mismatches on Windows.
