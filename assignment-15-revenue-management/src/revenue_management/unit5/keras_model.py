"""Keras multi-task neural network for demand regression and cancellation classification."""

from __future__ import annotations

import os
from typing import Dict

import numpy as np

from ..config import MODELS_DIR, RANDOM_SEED
from .common import PreparedMultiTaskData, evaluate_multitask_predictions

KERAS_BACKEND_NAME = "unavailable"
KERAS_AVAILABLE = False
TENSORFLOW_AVAILABLE = False

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    TENSORFLOW_AVAILABLE = True
    KERAS_AVAILABLE = True
    KERAS_BACKEND_NAME = "tensorflow"
except ImportError:  # pragma: no cover - fallback to Keras 3 with PyTorch backend
    try:
        os.environ.setdefault("KERAS_BACKEND", "torch")
        import keras
        from keras import layers

        KERAS_AVAILABLE = True
        KERAS_BACKEND_NAME = f"keras3-{keras.backend.backend()}"
    except ImportError:
        KERAS_AVAILABLE = False


def train_and_evaluate_keras(
    data: PreparedMultiTaskData,
    epochs: int = 25,
    batch_size: int = 64,
) -> Dict[str, object]:
    """Train a shared-trunk multi-task Keras neural network and evaluate on held-out data."""
    if not KERAS_AVAILABLE:
        return {
            "available": False,
            "model_name": "Keras",
            "reason": "Neither TensorFlow nor standalone Keras 3 is installed in this environment.",
        }

    if TENSORFLOW_AVAILABLE:
        tf.keras.utils.set_random_seed(RANDOM_SEED)
    else:
        keras.utils.set_random_seed(RANDOM_SEED)

    input_dim = data.X_train.shape[1]

    inputs = keras.Input(shape=(input_dim,), name="search_features")
    x = layers.Dense(64, activation="relu", name="shared_dense_1")(inputs)
    x = layers.BatchNormalization(name="shared_bn")(x)
    x = layers.Dropout(0.15, name="shared_dropout")(x)
    x = layers.Dense(32, activation="relu", name="shared_dense_2")(x)

    demand_output = layers.Dense(1, activation="linear", name="demand_output")(x)
    cancel_output = layers.Dense(1, activation="sigmoid", name="cancel_output")(x)

    model = keras.Model(inputs=inputs, outputs=[demand_output, cancel_output], name="multitask_revenue_net")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss={"demand_output": "mse", "cancel_output": "binary_crossentropy"},
        loss_weights={"demand_output": 1.0, "cancel_output": 8.0},
        metrics={"demand_output": ["mae"], "cancel_output": ["accuracy"]},
    )

    history = model.fit(
        data.X_train,
        {"demand_output": data.y_demand_train, "cancel_output": data.y_cancel_train},
        validation_data=(
            data.X_val,
            {"demand_output": data.y_demand_val, "cancel_output": data.y_cancel_val},
        ),
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
    )

    pred_demand, pred_cancel_prob = model.predict(data.X_test, verbose=0)
    pred_demand = np.asarray(pred_demand).ravel()
    pred_cancel_prob = np.asarray(pred_cancel_prob).ravel()

    reg_metrics, cls_metrics = evaluate_multitask_predictions(
        data.y_demand_test, pred_demand, data.y_cancel_test, pred_cancel_prob
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "keras_multitask_revenue.keras"
    save_format = "keras_v3"
    try:
        model.save(model_path)
        saved_artifact = str(model_path)
    except ImportError:
        if model_path.exists():
            model_path.unlink()
        # Fallback when h5py is unavailable on Python 3.15 Windows: save architecture + weights
        arch_path = MODELS_DIR / "keras_multitask_architecture.json"
        weights_path = MODELS_DIR / "keras_multitask_weights.npz"
        arch_path.write_text(model.to_json(), encoding="utf-8")
        weights = model.get_weights()
        np.savez(weights_path, **{f"w_{idx}": w for idx, w in enumerate(weights)})
        save_format = "json+npz (h5py unavailable)"
        saved_artifact = f"{arch_path} + {weights_path}"

    return {
        "available": True,
        "model_name": "Keras",
        "backend": KERAS_BACKEND_NAME,
        "epochs": epochs,
        "final_train_loss": round(float(history.history["loss"][-1]), 4),
        "final_val_loss": round(float(history.history["val_loss"][-1]), 4),
        "regression_metrics": reg_metrics,
        "classification_metrics": cls_metrics,
        "save_format": save_format,
        "model_path": saved_artifact,
    }
