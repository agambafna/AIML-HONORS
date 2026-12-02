# Revenue Management Pipeline Execution Report

## Unit I: Booking Engine & Data Ingestion
- Airline CSV valid rows: `180` (repaired `10`)
- Hotel JSON valid rows: `120` (repaired `9`)
- OverbookingLimitError caught in validation test: `True`
- Portfolio booked units: `387` | Total revenue: `INR 3,945,761.66`

## Unit II: Price Elasticity & Demand Validation
- Observations modeled: `3696` (filtered `0` invalid rows)
- Mean Price Elasticity by Cabin: `{'Business': -0.62, 'Economy': -1.345, 'Premium Economy': -1.023}`
- Held-Out GLM Metrics: `{'log_mae': 0.129, 'log_mse': 0.0267, 'log_rmse': 0.1633, 'log_r2': 0.9066, 'count_mae': 3.5422, 'count_mse': 28.7353, 'count_rmse': 5.3605, 'count_r2': 0.8748}`
- Held-Out Ridge Metrics: `{'log_mae': 0.1371, 'log_mse': 0.0303, 'log_rmse': 0.174, 'log_r2': 0.8941, 'count_mae': 3.6902, 'count_mse': 29.3999, 'count_rmse': 5.4222, 'count_r2': 0.8719}`

## Unit III: EMSR-b & Numba Acceleration
- Bid-Price Tensor Shape: `[12, 7, 11, 5]` | Acceptance Rate: `0.2052`
- Numba Available: `True` | Speedup vs Python loop: `47.12x`

## Unit IV: Storage & Parallel Pricing Simulator
- Structured Array Bytes: `901824` | Memmap Chunks: `8`
- HDF5 Available: `False`
- Simulator Assets: `5208` | Revenue Lift: `16.19%`

## Unit V: PySpark & Deep Learning
- PySpark Available/Executed: `True`
- Keras Available: `True` | PyTorch Available: `True` | FastAI Available: `True`
- PyTorch Regression: `{'MAE': 1.1392, 'RMSE': 1.4319, 'R2': 0.877}`
- PyTorch Classification: `{'Accuracy': 0.6869, 'Precision': 0.6636, 'Recall': 0.7905, 'F1': 0.7215, 'ROC_AUC': 0.7662}`
- Keras Regression: `{'MAE': 1.2016, 'RMSE': 1.4999, 'R2': 0.8651}`
- Keras Classification: `{'Accuracy': 0.7087, 'Precision': 0.694, 'Recall': 0.7734, 'F1': 0.7316, 'ROC_AUC': 0.7825}`
- FastAI Classification: `{'Accuracy': 0.6913, 'Precision': 0.7287, 'Recall': 0.6706, 'F1': 0.6984, 'ROC_AUC': 0.7661}`
