"""Unit V: PySpark clickstream analytics, Catalyst plans, Keras, PyTorch, and FastAI."""

from .common import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    PreparedMultiTaskData,
    build_model_comparison_dataframe,
    evaluate_multitask_predictions,
    prepare_multitask_datasets,
)
from .fastai_model import FASTAI_AVAILABLE, run_fastai_tabular_demo
from .keras_model import (
    KERAS_AVAILABLE,
    KERAS_BACKEND_NAME,
    TENSORFLOW_AVAILABLE,
    train_and_evaluate_keras,
)
from .pytorch_model import PYTORCH_AVAILABLE, train_and_evaluate_pytorch
from .spark_pipeline import PYSPARK_AVAILABLE, run_pyspark_pipeline

__all__ = [
    "CATEGORICAL_FEATURES",
    "FASTAI_AVAILABLE",
    "KERAS_AVAILABLE",
    "KERAS_BACKEND_NAME",
    "NUMERIC_FEATURES",
    "PYSPARK_AVAILABLE",
    "PYTORCH_AVAILABLE",
    "TENSORFLOW_AVAILABLE",
    "PreparedMultiTaskData",
    "build_model_comparison_dataframe",
    "evaluate_multitask_predictions",
    "prepare_multitask_datasets",
    "run_fastai_tabular_demo",
    "run_pyspark_pipeline",
    "train_and_evaluate_keras",
    "train_and_evaluate_pytorch",
]
