"""Automated tests for Unit V: PySpark Catalyst plans, Keras, PyTorch, and FastAI."""

from __future__ import annotations

import pandas as pd
import pytest

from revenue_management.config import SYNTHETIC_DATA_DIR
from revenue_management.data_generator import ensure_synthetic_datasets
from revenue_management.unit5 import (
    FASTAI_AVAILABLE,
    PYSPARK_AVAILABLE,
    PYTORCH_AVAILABLE,
    build_model_comparison_dataframe,
    prepare_multitask_datasets,
    run_fastai_tabular_demo,
    run_pyspark_pipeline,
    train_and_evaluate_keras,
    train_and_evaluate_pytorch,
)
from revenue_management.unit5.keras_model import KERAS_AVAILABLE


def test_multitask_data_prep() -> None:
    paths = ensure_synthetic_datasets(seed=42)
    df = pd.read_csv(paths["clickstream_searches"])
    prepared = prepare_multitask_datasets(df)
    assert prepared.X_train.shape[0] > prepared.X_test.shape[0] > 0
    assert prepared.X_train.shape[1] == prepared.X_test.shape[1]
    assert len(prepared.y_demand_test) == len(prepared.y_cancel_test)


def test_pyspark_skewed_join_and_catalyst_plans() -> None:
    if not PYSPARK_AVAILABLE:
        pytest.skip("PySpark not installed in active environment.")
    ensure_synthetic_datasets(seed=42)
    res = run_pyspark_pipeline(SYNTHETIC_DATA_DIR)
    if not res.get("available"):
        pytest.skip(f"PySpark runtime unavailable: {res.get('reason')}")
    assert res["join_counts_match"] is True
    assert res["clickstream_rows"] > 0


def test_pytorch_multitask_training() -> None:
    if not PYTORCH_AVAILABLE:
        pytest.skip("PyTorch not installed in active environment.")
    paths = ensure_synthetic_datasets(seed=42)
    df = pd.read_csv(paths["clickstream_searches"])
    prepared = prepare_multitask_datasets(df)

    res = train_and_evaluate_pytorch(prepared, epochs=8, batch_size=128)
    assert res["available"] is True
    assert res["regression_metrics"]["R2"] > 0.2
    assert 0.5 <= res["classification_metrics"]["ROC_AUC"] <= 1.0


def test_keras_multitask_training() -> None:
    if not KERAS_AVAILABLE:
        pytest.skip("Keras/TensorFlow not installed in active environment.")
    paths = ensure_synthetic_datasets(seed=42)
    df = pd.read_csv(paths["clickstream_searches"])
    prepared = prepare_multitask_datasets(df)

    res = train_and_evaluate_keras(prepared, epochs=8, batch_size=128)
    assert res["available"] is True
    assert res["regression_metrics"]["R2"] > 0.2


def test_fastai_and_comparison_builder() -> None:
    if not FASTAI_AVAILABLE:
        pytest.skip("FastAI not installed in active environment.")
    paths = ensure_synthetic_datasets(seed=42)
    df = pd.read_csv(paths["clickstream_searches"])
    fastai_res = run_fastai_tabular_demo(df.head(1200), epochs=2)
    assert fastai_res["available"] is True

    comp_df = build_model_comparison_dataframe({"FastAI": fastai_res})
    assert not comp_df.empty
