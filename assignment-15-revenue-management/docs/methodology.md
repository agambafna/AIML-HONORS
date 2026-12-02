# Technical Methodology

## 1. Booking-Pace Triangles and `pd.merge_asof()` (Unit I)

Airline revenue analysts track bookings by **departure date** across fixed checkpoints of **days left before departure** (`60, 45, 30, 21, 14, 10, 7, 5, 3, 2, 1`).
- In `booking_curves.py`, `build_booking_pace_triangles()` aggregates flight snapshots via chained `groupby` calls (`route, cabin, departure_date, days_left` -> `route, cabin, days_left`) and pivots `cumulative_bookings` by `(departure_date x days_left)`.
- `align_reservations_with_historical_pace()` uses `pd.merge_asof(..., on="days_left", by=["route", "cabin"], direction="nearest")` to match incoming reservations to the closest historical pace benchmark even when an exact `days_left` checkpoint is absent.

## 2. Log-Log Spline Price Elasticity Model (Unit II)

We estimate price elasticity using Patsy and Statsmodels GLM:

```python
np.log(bookings) ~ np.log(fare) * C(cabin) * bs(days_left, df=4)
```

- **Why Gaussian GLM on `np.log(bookings)`**: After log-transforming strictly positive booking counts (`bookings > 0`, `fare > 0`), conditional errors in log demand are approximately symmetric and homoscedastic, making `sm.families.Gaussian()` with identity link appropriate and directly giving log-elasticity coefficients with confidence intervals (`conf_int()`).
- **Why B-splines (`bs(days_left, df=4)`) and 3-way interactions**: Booking intensity is non-linear across lead time, and price sensitivity drops as departure approaches (`days_left -> 1`)—especially in Business compared to Economy.
- **Exact Marginal Elasticity under Interactions**: Because `np.log(fare)` enters linearly within each `(cabin, days_left)` cell, the partial derivative $\varepsilon(\text{cabin}, d) = \frac{\partial \widehat{\log(\text{bookings})}}{\partial \log(\text{fare})}$ equals the design-matrix difference $\Delta X \beta$ where $\Delta X = X(\text{fare}\cdot e) - X(\text{fare})$, and its standard error is $\sqrt{\Delta X \Sigma_{\beta} \Delta X^T}$.

## 3. EMSR-b Seat Protection and Bid-Price Matrices (Unit III)

For nested fare classes $j = 0, \dots, m-1$ ordered strictly from highest fare ($f_0$) to lowest ($f_{m-1}$) with independent normal demands $D_j \sim \mathcal{N}(\mu_j, \sigma_j^2)$:

1. Aggregate demand mean and standard deviation for classes $0 \dots k$:
   $$\bar{\mu}_k = \sum_{j=0}^{k} \mu_j, \qquad \bar{\sigma}_k = \sqrt{\sum_{j=0}^{k} \sigma_j^2}$$
2. Demand-weighted average fare:
   $$\bar{f}_k = \frac{\sum_{j=0}^{k} \mu_j f_j}{\bar{\mu}_k}$$
3. Optimal protection level $y_k$ against class $k+1$ solves $\bar{f}_k \cdot P(\bar{D}_k > y_k) = f_{k+1}$:
   $$y_k^* = \bar{\mu}_k + \bar{\sigma}_k \cdot \Phi^{-1}\left(1 - \frac{f_{k+1}}{\bar{f}_k}\right)$$
   clamped to be non-decreasing and bounded by physical `aircraft_capacity`.
4. Booking limit for class $j$: $BL_0 = C$, and $BL_j = \max(0, C - y_{j-1})$.
5. **Grouped Maximum (`np.maximum.reduceat`)**: Computes the peak marginal seat value within each cabin boundary (`Business`, `Premium Economy`, `Economy`) over the `(m x C)` expected marginal revenue matrix.
6. **4D Bid-Price Tensor**: Uses NumPy broadcasting across `(flights, fare_classes, days_left, remaining_capacity)` to test booking acceptance (`fare >= bid_price`).

## 4. Memmap, HDF5, and Parallel Pricing Simulator (Unit IV)

- **`np.memmap`**: Writes numeric snapshot arrays in 512-row chunks and aggregates total revenue from disk slices without materializing the full table in RAM.
- **HDF5**: Uses chunked, gzip/zlib-compressed, resizable datasets so new booking snapshots can be appended (`resize` / `append`) and queried per route in chunks.
- **Parallel Simulator (`@njit(parallel=True)`)**: Iterates across independent flight and hotel inventory items using `prange`, performing a bounded price-grid search over `[min_price, max_price]` maximizing expected revenue $p \cdot \min(\text{avail}, \hat{D}(p))$ under estimated cabin/room elasticities and booking pace deviations.

## 5. PySpark Catalyst Plans and Multi-Task Deep Learning (Unit V)

- **Catalyst Skewed-Join Optimization**: Route traffic in `clickstream_searches.csv` is heavily skewed toward `DEL-BOM` and `NAG-BOM`. We compare (1) baseline `SortMergeJoin` with AQE & broadcast disabled, (2) Catalyst AQE (`spark.sql.adaptive.enabled=true`, `spark.sql.adaptive.skewJoin.enabled=true`) + broadcast threshold, and (3) explicit 4-bucket key salting (`concat_ws('_', route, salt)`) with right-side explosion.
- **Multi-Task Neural Network (Keras & PyTorch)**: Shares a `64 -> BatchNorm -> Dropout(0.15) -> 32` ReLU trunk across two heads:
  - Linear regression head for `booking_demand` trained with MSE loss.
  - Sigmoid/logit classification head for `is_cancelled` trained with Binary Cross-Entropy (`loss = MSE + 4.0 * BCE`).
