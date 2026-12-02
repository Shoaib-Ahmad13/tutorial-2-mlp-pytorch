"""Step 4 — the Multi-Layer Perceptron as a PyTorch ``nn.Module``."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "logistic": nn.Sigmoid,
    "sigmoid": nn.Sigmoid,
    "identity": nn.Identity,
}


class MLP(nn.Module):
    """Fully connected feed-forward network.

    ``MLP(4, (10, 10), 3)`` is the PyTorch equivalent of
    ``MLPClassifier(hidden_layer_sizes=(10, 10))`` on Iris:

        input(4) -> Linear -> ReLU -> Linear -> ReLU -> Linear -> logits(3)

    The network outputs raw scores (logits). Softmax is applied inside
    ``nn.CrossEntropyLoss`` during training and in ``predict_proba``.
    """

    def __init__(
        self,
        n_inputs: int,
        hidden_layer_sizes: Sequence[int],
        n_outputs: int,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        if activation not in _ACTIVATIONS:
            raise ValueError(f"Unknown activation {activation!r}; choose from {list(_ACTIVATIONS)}")

        self.hidden_layer_sizes = tuple(hidden_layer_sizes)
        self.activation = activation
        self.n_outputs = n_outputs

        layers: list[nn.Module] = []
        in_features = n_inputs
        for width in self.hidden_layer_sizes:
            layers += [nn.Linear(in_features, width), _ACTIVATIONS[activation]()]
            in_features = width
        layers.append(nn.Linear(in_features, n_outputs))
        self.net = nn.Sequential(*layers)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Glorot-uniform initialisation, matching scikit-learn's MLP.

        Weights and biases ~ U(-b, b) with b = sqrt(6 / (fan_in + fan_out))
        (scaled by sqrt(2) for the logistic activation, as sklearn does).
        """
        factor = 2.0 if self.activation in ("logistic", "sigmoid") else 6.0
        for layer in self.linear_layers:
            fan_out, fan_in = layer.weight.shape
            bound = (factor / (fan_in + fan_out)) ** 0.5
            nn.init.uniform_(layer.weight, -bound, bound)
            nn.init.uniform_(layer.bias, -bound, bound)

    @property
    def linear_layers(self) -> list[nn.Linear]:
        return [m for m in self.net if isinstance(m, nn.Linear)]

    @property
    def n_layers(self) -> int:
        """Total layers counted like sklearn: input + hidden + output."""
        return len(self.hidden_layer_sizes) + 2

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        return torch.softmax(self(x), dim=1)
