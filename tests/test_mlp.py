"""Basic sanity tests. Run with:  pytest -q"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mlp_tutorial import MLP, TrainConfig, evaluate_model, load_iris_data, set_seed, train_model  # noqa: E402


def test_data_split_and_scaling():
    data = load_iris_data()
    assert data.X_train.shape == (105, 4)
    assert data.X_test.shape == (45, 4)
    assert torch.allclose(data.X_train.mean(0), torch.zeros(4), atol=1e-5)
    assert torch.allclose(data.X_train.std(0, unbiased=False), torch.ones(4), atol=1e-5)


def test_model_shapes_and_layer_count():
    model = MLP(4, (10, 10), 3)
    assert model(torch.randn(7, 4)).shape == (7, 3)
    assert model.n_layers == 4  # input + 2 hidden + output, like sklearn
    assert model.n_parameters == 4 * 10 + 10 + 10 * 10 + 10 + 10 * 3 + 3


def test_training_is_reproducible_and_accurate():
    data = load_iris_data()
    results = []
    for _ in range(2):
        set_seed(42)
        model = MLP(data.n_features, (10, 10), data.n_classes)
        history = train_model(model, data.X_train, data.y_train, TrainConfig(seed=42))
        results.append((history.loss[-1], evaluate_model(model, data.X_test, data.y_test)["accuracy"]))
    assert results[0] == results[1]
    assert results[0][1] >= 0.95
    assert history.loss[-1] < history.loss[0]


def test_autograd_matches_manual_backprop():
    X = torch.tensor([[0.5], [0.1]])
    W1 = torch.tensor([[0.4, 0.1], [0.3, 0.2]], requires_grad=True)
    b1 = torch.tensor([[0.1], [0.2]], requires_grad=True)
    W2 = torch.tensor([[0.3, 0.5]], requires_grad=True)
    b2 = torch.tensor([[0.1]], requires_grad=True)
    A1 = torch.sigmoid(W1 @ X + b1)
    A2 = torch.sigmoid(W2 @ A1 + b2)
    (-torch.log(A2)).sum().backward()

    with torch.no_grad():
        dZ2 = A2 - 1.0
        dZ1 = (W2.T @ dZ2) * A1 * (1 - A1)
        assert torch.allclose(W2.grad, dZ2 @ A1.T, atol=1e-6)
        assert torch.allclose(W1.grad, dZ1 @ X.T, atol=1e-6)
        assert torch.allclose(b1.grad, dZ1, atol=1e-6)
