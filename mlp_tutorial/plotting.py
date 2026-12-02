"""Step 7 — learning-curve and result plots."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mlp_tutorial.train import TrainHistory


def _finish(fig: plt.Figure, save_path: Path | None) -> plt.Figure:
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_learning_curve(
    history: TrainHistory, title: str = "MLP Classifier Learning Curve", save_path: Path | None = None
) -> plt.Figure:
    """Training loss per epoch (left) and accuracy per epoch (right)."""
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.5))
    epochs = np.arange(1, history.n_epochs + 1)

    ax_loss.plot(epochs, history.loss, label="Training loss")
    ax_loss.set(title=title, xlabel="Epochs", ylabel="Loss")
    ax_loss.grid(alpha=0.3)
    ax_loss.legend()

    ax_acc.plot(epochs, history.train_accuracy, label="Train accuracy")
    if history.test_accuracy:
        ax_acc.plot(epochs, history.test_accuracy, label="Test accuracy", linestyle="--")
    ax_acc.set(title="Accuracy during training", xlabel="Epochs", ylabel="Accuracy", ylim=(0, 1.05))
    ax_acc.grid(alpha=0.3)
    ax_acc.legend(loc="lower right")
    return _finish(fig, save_path)


def plot_loss_curves(
    histories: Mapping[str, TrainHistory],
    title: str,
    legend_title: str | None = None,
    log_y: bool = False,
    save_path: Path | None = None,
) -> plt.Figure:
    """Overlay the training-loss curves of several runs."""
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for label, history in histories.items():
        ax.plot(np.arange(1, history.n_epochs + 1), history.loss, label=label)
    ax.set(title=title, xlabel="Epochs", ylabel="Training loss")
    if log_y:
        ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.legend(title=legend_title, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    return _finish(fig, save_path)


def plot_confusion_matrix(
    cm: np.ndarray, class_names: list[str], title: str = "Confusion matrix", save_path: Path | None = None
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set(
        xticks=range(len(class_names)),
        yticks=range(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="True label",
        title=title,
    )
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    return _finish(fig, save_path)
