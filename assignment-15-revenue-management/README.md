# Dynamic Airline & Hospitality Revenue Management & Price Elasticity System

**Institution:** Ramdeobaba University, Nagpur  
**Department:** CSE (Honors in AIML)  
**Name:** Agam bafna 
**Subject:** Advanced Python for Machine Learning — Assignment 15  

---

## 1. Project Introduction

Airlines and hotels sell perishable inventory—an unsold seat at flight departure or an empty room on check-in night loses its revenue permanently. This project builds an end-to-end **Revenue Management and Price Elasticity System** in Python covering booking ingestion, object-oriented capacity and overbooking control, statistical elasticity estimation, EMSR-b seat protection, Numba-accelerated dynamic pricing simulation, PySpark clickstream log processing, and multi-task deep learning.

## 2. Problem Statement

Travel operators must continuously answer three operational questions:
1. How sensitive are different customer segments (`Economy`, `Premium Economy`, `Business`) to price changes as the departure date approaches?
2. How many seats should be protected for higher-yielding late bookings versus opened to discounted fare classes?
3. How can large-scale search clickstreams and historical booking curves inform real-time pricing and cancellation risk predictions?

## 3. Objectives

- Model flights, hotels, passengers, fare classes, booking curves, and reservations using clean object-oriented design with custom capacity exceptions.
- Parse messy CSV/JSON booking feeds and build booking-pace triangles with Pandas `merge_asof()` and chained `groupby` operations.
- Estimate cabin- and lead-time-varying price elasticity via Patsy spline interactions and Statsmodels GLM, validated without leakage in Scikit-learn.
- Implement EMSR-b protection levels, 4D broadcasted bid-price matrices, strided rolling views, `np.maximum.reduceat()`, and Numba `@vectorize` acceleration.
- Build out-of-core `np.memmap` and HDF5 storage alongside a `@njit(parallel=True)` dynamic-pricing simulator and visualization suite.
- Process skewed clickstream logs in PySpark with Catalyst plan comparisons and train multi-task demand/cancellation neural networks in Keras, PyTorch, and FastAI.

## 4. Technologies Used

| Domain | Libraries |
|---|---|
| Core & OOP | Python 3.15.2, `dataclasses`, `csv`, `json`, `pathlib` |
| Data Wrangling | `pandas`, `numpy` |
| Econometrics & ML Validation | `patsy`, `statsmodels`, `scipy`, `scikit-learn` |
| High-Performance Computing | `numba` (`@vectorize`, `@njit(parallel=True)`), `np.memmap`, `h5py` *(see Section 15)* |
| Visualization | `matplotlib`, `seaborn` |
| Big Data & Deep Learning | `pyspark` (Java 26), `torch`, `keras` (3.x `torch` backend), `fastai` |
| Testing | `pytest` |

## 5. System Architecture

Detailed architecture diagrams and module responsibilities are documented in [`docs/architecture.md`](docs/architecture.md), and every assignment requirement is mapped to code/tests in [`docs/assignment_mapping.md`](docs/assignment_mapping.md).

## 6. Installation Instructions

### Windows PowerShell Setup

```powershell
# 1. Create and activate project virtual environment
& "C:\Users\agamb\AppData\Local\Python\bin\python.exe" -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install core scientific, optimization, and testing dependencies
pip install numpy pandas scipy statsmodels patsy scikit-learn matplotlib seaborn numba pytest

# 3. Install PyTorch, FastAI, and PySpark
pip install torch fastai pyspark

# 4. Install standalone Keras 3 dependencies (runs on KERAS_BACKEND=torch)
pip install absl-py namex optree ml-dtypes
pip install --no-deps keras
```

> **Note on Python 3.15 ABI Compatibility:** On Windows Python 3.15.2, `tensorflow` and `h5py` currently lack prebuilt `cp315-win_amd64` wheels (and compiling `h5py` from source requires local `hdf5.dll` + MSVC Build Tools). Keras 3 executes via `KERAS_BACKEND=torch` and falls back to JSON+NPZ persistence when `h5py` is absent. For PySpark, Java (`C:\Program Files\Java\jdk-26.0.1`) is auto-configured by `spark_pipeline.py` if `JAVA_HOME` is unset.

## 7. Synthetic Dataset Explanation

`src/revenue_management/data_generator.py` creates deterministic (`RANDOM_SEED = 42`), explicitly labeled (`is_synthetic=True`) datasets across six Indian corridors (`NAG-DEL`, `NAG-BOM`, `DEL-BOM`, `BLR-DEL`, `BOM-GOI`, `HYD-BLR`) and six hotel properties:
- `data/synthetic/flights_snapshots.csv` (`3,696` rows): Fare-class booking snapshots across `60 -> 1` days left, with cabin- and lead-time-dependent elasticities and independent promotional price shocks.
- `data/synthetic/hotel_bookings.csv` (`1,512` rows): Property, room type (`Standard`, `Deluxe`, `Suite`), check-in dates, rates, reservations, and cancellations.
- `data/raw/airline_reservations.csv` (`180` rows) & `data/raw/hotel_reservations.json` (`120` rows): Raw booking feeds containing intentional missing fields to test cleaning/imputation.
- `data/synthetic/clickstream_searches.csv` (`8,000` rows), `flight_searches.csv` (`8,000`), `hotel_searches.csv` (`1,500`), `booking_logs.csv` (`2,400`), `cancellation_logs.csv` (`596`): Multi-source funnel logs with skewed route weights (`DEL-BOM` & `NAG-BOM` carry ~60% of search volume) and observable cancellation risk signals.

## 8. Directory Structure

```text
assignment-15-revenue-management/
├── data/
│   ├── raw/                  # Raw CSV airline & JSON hotel reservations
│   ├── processed/            # Cleaned reservations, booking triangles, memmap files
│   └── synthetic/            # Generated snapshots, hotel & clickstream logs
├── docs/
│   ├── architecture.md       # System design and data flow
│   ├── assignment_mapping.md # Rubric-to-code/test traceability matrix
│   ├── methodology.md        # Econometric, EMSR-b, and DL formulas
│   └── project_report.md     # Academic summary report
├── models/                   # Saved PyTorch (.pt) and Keras (.json + .npz) models
├── notebooks/
│   └── 01_end_to_end_walkthrough.ipynb
├── results/
│   ├── metrics/              # CSV/JSON model metrics, elasticity grids, EMSR-b tables
│   ├── plots/                # 9 Matplotlib/Seaborn charts
│   └── reports/              # GLM summary, Catalyst plans, execution report
├── src/revenue_management/
│   ├── config.py
│   ├── data_generator.py
│   ├── pipeline.py
│   ├── unit1/                # OOP models, exceptions, parsers, booking_curves
│   ├── unit2/                # elasticity (Patsy/GLM), demand_validation (sklearn)
│   ├── unit3/                # numpy_engine, emsr_b, bid_price
│   ├── unit4/                # structured_data, storage, simulator, visualization
│   └── unit5/                # spark_pipeline, common, keras_model, pytorch_model, fastai_model
├── tests/                    # Pytest unit & integration tests (test_unit1..5.py)
├── .env.example
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── run.py
```

## 9. Execution Instructions

```powershell
# Run complete end-to-end 5-unit pipeline
.\.venv\Scripts\python.exe run.py

# Regenerate synthetic data and run full pipeline
.\.venv\Scripts\python.exe run.py --generate-data

# Run a single unit independently (1 to 5)
.\.venv\Scripts\python.exe run.py --unit 1
.\.venv\Scripts\python.exe run.py --unit 2
.\.venv\Scripts\python.exe run.py --unit 3
.\.venv\Scripts\python.exe run.py --unit 4
.\.venv\Scripts\python.exe run.py --unit 5

# Run automated test suite
.\.venv\Scripts\python.exe -m pytest
```

## 10. Explanation of All Five Units

- **Unit I:** Builds the OOP domain (`InventoryUnit`, `Flight`, `Hotel`, `FareClass`, `Passenger`, `Reservation`, `BookingManager`, `BookingCurve`, `RevenueManager`), enforces `OverbookingLimitError`, parses & cleans CSV/JSON files, aligns reservations using `pd.merge_asof()`, and creates booking triangles.
- **Unit II:** Fits the log-log spline GLM, extracts parameter confidence intervals and marginal interaction elasticities, and validates out-of-sample predictions grouped by `flight_id` to prevent leakage.
- **Unit III:** Uses strided `sliding_window_view` fare momentum, Belobaba EMSR-b seat protection, `np.maximum.reduceat()` cabin envelopes, 4D broadcasted bid-price tensors, and a warm-up-adjusted Numba `@vectorize` benchmark.
- **Unit IV:** Converts snapshots to typed structured arrays, stores/reads chunked `np.memmap` arrays (plus HDF5 interfaces), runs a `@njit(parallel=True)` flight/hotel pricing simulator, and saves nine visualizations.
- **Unit V:** Processes 5 log tables in PySpark, inspects Catalyst physical plans for skewed route joins (`SortMergeJoin` vs `BroadcastHashJoin` vs 4-bucket key salting), and trains Keras, PyTorch, and FastAI models.

## 11. Important Algorithms

1. **Belobaba EMSR-b:** Pools upper fare classes $0 \dots k$ into an aggregate Gaussian demand $\mathcal{N}(\bar{\mu}_k, \bar{\sigma}_k^2)$ with weighted average fare $\bar{f}_k$ to compute nested seat protection levels against class $k+1$.
2. **Grid-Search Dynamic Pricing Simulator:** Evaluates candidate multipliers `[0.72 .. 1.44]` bounded by `[min_price, max_price]` in parallel using Numba `prange` to maximize expected revenue under estimated elasticity and booking-pace pressure.
3. **Key Salting for Skewed Joins:** Appends random bucket prefixes (`0..3`) to skewed `route` keys on the fact stream and explodes the dimension table across matching buckets.

## 12. Mathematical Formulas

See [`docs/methodology.md`](docs/methodology.md) for full derivations of:
- Log-log B-spline elasticity formula and interaction derivative $\Delta X \beta$.
- EMSR-b protection level equation $y_k^* = \bar{\mu}_k + \bar{\sigma}_k \Phi^{-1}(1 - f_{k+1}/\bar{f}_k)$.
- Multi-task neural objective $\mathcal{L} = \text{MSE}(\hat{y}_{\text{demand}}, y_{\text{demand}}) + w \cdot \text{BCE}(\hat{y}_{\text{cancel}}, y_{\text{cancel}})$.

## 13. Generated Outputs

- **Charts (`results/plots/`):** `01_booking_curves.png` through `09_dl_model_comparison.png`.
- **Reports (`results/reports/`):** `unit2_glm_summary.txt`, `unit5_catalyst_plans.txt`, `pipeline_execution_summary.json`, `revenue_management_summary.md`.
- **Metrics (`results/metrics/`):** `unit2_glm_coefficients.csv`, `unit2_elasticity_grid.csv`, `unit2_validation_metrics.json`, `unit3_emsr_b_summary.csv`, `unit3_bid_price_matrix.csv`, `unit4_simulator_results.csv`, `unit5_spark_route_summary.csv`, `unit5_model_comparison.csv`.

## 14. Measured Model Evaluation

- **Unit II Held-Out Demand Validation (`924` test rows grouped by `flight_id`):**
  - GLM: `Log R² = 0.9066`, `Count MAE = 3.5422`, `Count RMSE = 5.3605`, `Count R² = 0.8748`
  - Ridge: `Log R² = 0.8941`, `Count MAE = 3.6902`, `Count RMSE = 5.4222`, `Count R² = 0.8719`
- **Unit III & IV Speedups:**
  - Numba `@vectorize` (`200,000` elements): `53.16x` faster than Python loop baseline.
  - Numba `@njit(parallel=True)` (`5,208` flight + hotel states): `0.000544s` execution, `+16.19%` expected revenue lift over static base pricing.
- **Unit V Multi-Task Neural Models (`1,600` test rows):**
  - **Keras 3 (`torch` backend):** Demand `MAE = 1.2016`, `RMSE = 1.4999`, `R² = 0.8651`; Cancellation `Acc = 0.7087`, `F1 = 0.7316`, `ROC-AUC = 0.7825`
  - **PyTorch (`nn.Module`):** Demand `MAE = 1.1392`, `RMSE = 1.4319`, `R² = 0.8770`; Cancellation `Acc = 0.6869`, `F1 = 0.7215`, `ROC-AUC = 0.7662`
  - **FastAI (`TabularLearner`):** Cancellation `Acc = 0.6913`, `Precision = 0.7287`, `Recall = 0.6706`, `F1 = 0.6984`, `ROC-AUC = 0.7661`

## 15. Limitations

1. **Synthetic Data Assumptions:** All relationships and bookings are simulated rather than calibrated on proprietary GDS/PSS airline feeds.
2. **Python 3.15 Native Wheel Gaps:** `h5py` and `tensorflow` currently lack `cp315-win_amd64` binary wheels on PyPI and require `hdf5.dll` + C/C++ toolchains to build from source; therefore, the HDF5 runtime path is guarded and tested conditionally (`test_hdf5_chunked_storage_and_append` skips when `h5py`/`tables` is absent), while Keras runs via its official `torch` backend.
3. **EMSR-b Independence Assumption:** Standard EMSR-b assumes fare-class demand distributions are independent and approximately normal, ignoring buy-up behaviour.

## 16. Future Scope

- Incorporate customer choice modelling (Multinomial Logit buy-up/recapture) into EMSR-b.
- Add `h5py` / `tensorflow` execution inside a Python 3.12 container or when `cp315` wheels are published.
- Deploy a REST pricing API or interactive dashboard on top of the saved simulator and PyTorch/Keras models.
