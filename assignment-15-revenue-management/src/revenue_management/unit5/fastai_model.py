"""Supplementary FastAI tabular learning demonstration for cancellation risk."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from ..config import RANDOM_SEED
from .common import CATEGORICAL_FEATURES, NUMERIC_FEATURES

try:
    from fastai.tabular.all import (
        Categorify,
        CategoryBlock,
        FillMissing,
        Normalize,
        RandomSplitter,
        TabularDataLoaders,
        accuracy,
        tabular_learner,
    )

    FASTAI_AVAILABLE = True
except ImportError:  # pragma: no cover - environment-dependent
    FASTAI_AVAILABLE = False


def run_fastai_tabular_demo(clickstream_df: pd.DataFrame, epochs: int = 5) -> Dict[str, object]:
    """Train a supplementary FastAI TabularLearner for cancellation prediction."""
    if not FASTAI_AVAILABLE:
        return {
            "available": False,
            "model_name": "FastAI",
            "reason": "FastAI is not installed in the active environment.",
        }

    cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES + ["is_cancelled"]
    df = clickstream_df[cols].dropna().reset_index(drop=True).copy()
    df["is_cancelled"] = df["is_cancelled"].astype(int)

    splits = RandomSplitter(valid_pct=0.20, seed=RANDOM_SEED)(range(len(df)))
    dls = TabularDataLoaders.from_df(
        df,
        cat_names=list(CATEGORICAL_FEATURES),
        cont_names=list(NUMERIC_FEATURES),
        y_names="is_cancelled",
        y_block=CategoryBlock(),
        procs=[Categorify, FillMissing, Normalize],
        splits=splits,
        bs=64,
    )

    learn = tabular_learner(dls, layers=[64, 32], metrics=accuracy)
    with learn.no_bar(), learn.no_logging():
        learn.fit_one_cycle(epochs, lr_max=1e-3)
        probs, targets = learn.get_preds(ds_idx=1)

    prob_pos = probs[:, 1].numpy() if probs.ndim == 2 and probs.shape[1] >= 2 else probs.ravel().numpy()
    y_true = targets.numpy().ravel().astype(int)
    y_pred = (prob_pos >= 0.5).astype(int)

    try:
        roc_auc = float(roc_auc_score(y_true, prob_pos))
    except ValueError:
        roc_auc = 0.0

    return {
        "available": True,
        "model_name": "FastAI",
        "epochs": epochs,
        "classification_metrics": {
            "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "F1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "ROC_AUC": round(roc_auc, 4),
        },
        "regression_metrics": {},
    }
