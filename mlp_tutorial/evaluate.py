"""Step 5 & Step 6 — predictions, metrics and model summary."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from mlp_tutorial.model import MLP
from mlp_tutorial.train import TrainHistory


@torch.no_grad()
def predict(model: MLP, X: torch.Tensor) -> np.ndarray:
    model.eval()
    return model(X).argmax(dim=1).cpu().numpy()


def evaluate_model(
    model: MLP, X: torch.Tensor, y: torch.Tensor, class_names: list[str] | None = None
) -> dict:
    """Return accuracy, a text classification report and a confusion matrix."""
    y_true = y.cpu().numpy()
    y_pred = predict(model, X)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "report": classification_report(y_true, y_pred, target_names=class_names, digits=2, zero_division=0),
        "report_dict": classification_report(
            y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "y_pred": y_pred,
    }


def model_summary(model: MLP, history: TrainHistory) -> str:
    """Equivalent of printing sklearn's n_layers_, n_outputs_, activation, n_iter_."""
    lines = [
        "MLP Structure:",
        f"Number of layers: {model.n_layers}",
        f"Hidden layer sizes: {model.hidden_layer_sizes}",
        f"Number of outputs: {model.n_outputs}",
        f"Activation function: {model.activation}",
        "Output activation function: softmax",
        f"Trainable parameters: {model.n_parameters}",
        f"Number of epochs: {history.n_epochs}",
        f"Converged (early stopping): {history.converged}",
        "",
        "PyTorch module:",
        str(model),
    ]
    return "\n".join(lines)
