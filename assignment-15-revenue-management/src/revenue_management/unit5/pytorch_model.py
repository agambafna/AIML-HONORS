"""PyTorch multi-task neural network for demand regression and cancellation classification."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from ..config import MODELS_DIR, RANDOM_SEED
from .common import PreparedMultiTaskData, evaluate_multitask_predictions

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    PYTORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - environment-dependent
    PYTORCH_AVAILABLE = False


if PYTORCH_AVAILABLE:

    class MultiTaskRevenueNet(nn.Module):
        """Equivalent PyTorch architecture matching the shared-trunk Keras model."""

        def __init__(self, input_dim: int) -> None:
            super().__init__()
            self.shared = nn.Sequential(
                nn.Linear(input_dim, 64),
                nn.ReLU(),
                nn.BatchNorm1d(64),
                nn.Dropout(0.15),
                nn.Linear(64, 32),
                nn.ReLU(),
            )
            self.demand_head = nn.Linear(32, 1)
            self.cancel_head = nn.Linear(32, 1)

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            shared_repr = self.shared(x)
            demand = self.demand_head(shared_repr).squeeze(-1)
            cancel_logit = self.cancel_head(shared_repr).squeeze(-1)
            return demand, cancel_logit


def train_and_evaluate_pytorch(
    data: PreparedMultiTaskData,
    epochs: int = 25,
    batch_size: int = 64,
) -> Dict[str, object]:
    """Train PyTorch multi-task neural network with explicit train/validation loops."""
    if not PYTORCH_AVAILABLE:
        return {
            "available": False,
            "model_name": "PyTorch",
            "reason": "PyTorch (torch) is not installed in the active Python 3.15 environment.",
        }

    torch.manual_seed(RANDOM_SEED)
    device = torch.device("cpu")

    train_ds = TensorDataset(
        torch.tensor(data.X_train, dtype=torch.float32),
        torch.tensor(data.y_demand_train, dtype=torch.float32),
        torch.tensor(data.y_cancel_train, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    X_val_t = torch.tensor(data.X_val, dtype=torch.float32, device=device)
    yd_val_t = torch.tensor(data.y_demand_val, dtype=torch.float32, device=device)
    yc_val_t = torch.tensor(data.y_cancel_val, dtype=torch.float32, device=device)
    X_test_t = torch.tensor(data.X_test, dtype=torch.float32, device=device)

    model = MultiTaskRevenueNet(input_dim=data.X_train.shape[1]).to(device)
    mse_loss_fn = nn.MSELoss()
    pos_count = float(np.sum(data.y_cancel_train))
    neg_count = float(len(data.y_cancel_train) - pos_count)
    pos_weight = torch.tensor([max(1.0, neg_count / max(1.0, pos_count))], dtype=torch.float32, device=device)
    bce_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    last_train_loss = 0.0
    last_val_loss = 0.0

    for _ in range(epochs):
        model.train()
        running_loss = 0.0
        for bx, by_d, by_c in train_loader:
            bx, by_d, by_c = bx.to(device), by_d.to(device), by_c.to(device)
            optimizer.zero_grad()
            pred_d, pred_c_logit = model(bx)
            loss = mse_loss_fn(pred_d, by_d) + 4.0 * bce_loss_fn(pred_c_logit, by_c)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * bx.size(0)
        last_train_loss = running_loss / len(train_ds)

        model.eval()
        with torch.no_grad():
            val_d, val_c_logit = model(X_val_t)
            val_loss = mse_loss_fn(val_d, yd_val_t) + 4.0 * bce_loss_fn(val_c_logit, yc_val_t)
            last_val_loss = float(val_loss.item())

    model.eval()
    with torch.no_grad():
        test_d, test_c_logit = model(X_test_t)
        pred_demand = test_d.cpu().numpy()
        pred_cancel_prob = torch.sigmoid(test_c_logit).cpu().numpy()

    reg_metrics, cls_metrics = evaluate_multitask_predictions(
        data.y_demand_test,
        np.asarray(pred_demand),
        data.y_cancel_test,
        np.asarray(pred_cancel_prob),
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "pytorch_multitask_revenue.pt"
    torch.save(model.state_dict(), model_path)

    return {
        "available": True,
        "model_name": "PyTorch",
        "epochs": epochs,
        "final_train_loss": round(last_train_loss, 4),
        "final_val_loss": round(last_val_loss, 4),
        "regression_metrics": reg_metrics,
        "classification_metrics": cls_metrics,
        "model_path": str(model_path),
    }
