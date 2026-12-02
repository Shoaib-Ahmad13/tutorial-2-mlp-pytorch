"""Step 4 — training loop.

The defaults mirror scikit-learn's ``MLPClassifier`` so the PyTorch results
can be compared with the tutorial handout:

* optimiser: Adam (``learning_rate_init=0.001``)
* batch size: ``min(200, n_samples)`` -> full batch for Iris (105 samples)
* L2 penalty ``alpha=1e-4`` on the weights (not the biases)
* early stopping on the training loss: stop when the loss has not improved
  by at least ``tol=1e-4`` for ``n_iter_no_change=10`` consecutive epochs
* ``max_iter=1000`` epochs at most
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn

from mlp_tutorial.model import MLP


@dataclass
class TrainConfig:
    learning_rate: float = 1e-3
    max_epochs: int = 1000
    batch_size: int | None = None  # None -> min(200, n_samples), like sklearn
    alpha: float = 1e-4  # L2 regularisation strength
    tol: float = 1e-4
    n_iter_no_change: int = 10
    early_stopping: bool = True
    seed: int = 42


@dataclass
class TrainHistory:
    loss: list[float] = field(default_factory=list)
    train_accuracy: list[float] = field(default_factory=list)
    test_accuracy: list[float] = field(default_factory=list)
    converged: bool = False

    @property
    def n_epochs(self) -> int:
        return len(self.loss)


def _l2_penalty(model: MLP) -> torch.Tensor:
    return sum((layer.weight**2).sum() for layer in model.linear_layers)


@torch.no_grad()
def _accuracy(model: MLP, X: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    return (model(X).argmax(dim=1) == y).float().mean().item()


def train_model(
    model: MLP,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    config: TrainConfig | None = None,
    X_test: torch.Tensor | None = None,
    y_test: torch.Tensor | None = None,
) -> TrainHistory:
    """Train ``model`` in place and return its per-epoch history.

    ``X_test``/``y_test`` are optional and used only to *record* test accuracy
    for plotting; they never influence training or early stopping.
    """
    cfg = config or TrainConfig()
    n_samples = X_train.shape[0]
    batch_size = cfg.batch_size or min(200, n_samples)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    generator = torch.Generator().manual_seed(cfg.seed)

    history = TrainHistory()
    best_loss = float("inf")
    epochs_without_improvement = 0

    for _ in range(cfg.max_epochs):
        model.train()
        permutation = torch.randperm(n_samples, generator=generator)
        epoch_loss = 0.0

        for start in range(0, n_samples, batch_size):
            idx = permutation[start : start + batch_size]
            xb, yb = X_train[idx], y_train[idx]

            logits = model(xb)  # forward pass
            loss = criterion(logits, yb) + cfg.alpha * 0.5 * _l2_penalty(model) / len(idx)

            optimizer.zero_grad()
            loss.backward()  # backpropagation
            optimizer.step()  # weight update

            epoch_loss += loss.item() * len(idx)

        epoch_loss /= n_samples
        history.loss.append(epoch_loss)
        history.train_accuracy.append(_accuracy(model, X_train, y_train))
        if X_test is not None and y_test is not None:
            history.test_accuracy.append(_accuracy(model, X_test, y_test))

        if cfg.early_stopping:
            if epoch_loss > best_loss - cfg.tol:
                epochs_without_improvement += 1
            else:
                epochs_without_improvement = 0
            best_loss = min(best_loss, epoch_loss)
            if epochs_without_improvement > cfg.n_iter_no_change:
                history.converged = True
                break

    return history
