"""Step 2 & Step 3 — load, split and scale the Iris dataset."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class IrisData:
    """Scaled train/test tensors plus metadata about the dataset."""

    X_train: torch.Tensor
    X_test: torch.Tensor
    y_train: torch.Tensor
    y_test: torch.Tensor
    feature_names: list[str]
    class_names: list[str]
    scaler: StandardScaler

    @property
    def n_features(self) -> int:
        return self.X_train.shape[1]

    @property
    def n_classes(self) -> int:
        return len(self.class_names)


def load_iris_data(test_size: float = 0.3, random_state: int = 42) -> IrisData:
    """Load Iris, split 70/30 and standardise features to mean 0, std 1.

    The scaler is fitted on the training set only and then applied to the
    test set, so no information from the test set leaks into training.
    """
    iris = load_iris()
    X, y = iris.data, iris.target  # features (150, 4), labels (150,)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)  # fit on train, transform
    X_test_scaled = scaler.transform(X_test)  # same scaling for test

    return IrisData(
        X_train=torch.tensor(X_train_scaled, dtype=torch.float32),
        X_test=torch.tensor(X_test_scaled, dtype=torch.float32),
        y_train=torch.tensor(y_train, dtype=torch.long),
        y_test=torch.tensor(y_test, dtype=torch.long),
        feature_names=list(iris.feature_names),
        class_names=[str(c) for c in np.asarray(iris.target_names)],
        scaler=scaler,
    )
