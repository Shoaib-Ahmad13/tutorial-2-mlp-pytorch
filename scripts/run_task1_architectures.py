"""Task 1: vary the number of hidden layers and neurons.

Every architecture is trained with 5 different random seeds because the Iris
test set has only 45 samples (one mistake = 2.2 % accuracy). Reporting the
mean ± std is therefore more trustworthy than a single run.

Usage:
    python scripts/run_task1_architectures.py
"""

import csv

import numpy as np

import _bootstrap  # noqa: F401

from mlp_tutorial import MLP, TrainConfig, evaluate_model, load_iris_data, set_seed, train_model
from mlp_tutorial.plotting import plot_loss_curves
from mlp_tutorial.utils import FIGURES_DIR, RESULTS_DIR, ensure_dirs

ARCHITECTURES: list[tuple[int, ...]] = [
    (5,),
    (10,),
    (50,),
    (5, 5),
    (10, 10),  # tutorial baseline
    (50, 50),
    (100, 100),
    (10, 10, 10),
    (50, 50, 50),
    (10, 10, 10, 10, 10),
]
SEEDS = [42, 43, 44, 45, 46]
LEARNING_RATE = 1e-3


def run() -> list[dict]:
    data = load_iris_data(test_size=0.3, random_state=42)  # fixed split for fair comparison
    rows, curves = [], {}

    for arch in ARCHITECTURES:
        accs, epochs, losses = [], [], []
        for seed in SEEDS:
            set_seed(seed)
            model = MLP(data.n_features, arch, data.n_classes)
            hist = train_model(model, data.X_train, data.y_train,
                               TrainConfig(learning_rate=LEARNING_RATE, seed=seed))
            accs.append(evaluate_model(model, data.X_test, data.y_test)["accuracy"])
            epochs.append(hist.n_epochs)
            losses.append(hist.loss[-1])
            if seed == SEEDS[0]:
                curves[str(arch)] = hist

        row = {
            "hidden_layers": str(arch),
            "n_hidden_layers": len(arch),
            "parameters": MLP(data.n_features, arch, data.n_classes).n_parameters,
            "test_acc_mean": np.mean(accs),
            "test_acc_std": np.std(accs),
            "test_acc_min": np.min(accs),
            "epochs_mean": np.mean(epochs),
            "final_loss_mean": np.mean(losses),
        }
        rows.append(row)
        print(f"{row['hidden_layers']:<22} params={row['parameters']:>6}  "
              f"acc={row['test_acc_mean']:.3f}±{row['test_acc_std']:.3f}  "
              f"epochs={row['epochs_mean']:.0f}  final_loss={row['final_loss_mean']:.4f}")

    # Figures: one panel per depth group so the curves stay readable
    plot_loss_curves({k: v for k, v in curves.items() if k.count(",") == 1 and k.endswith(",)")},
                     "Task 1a — one hidden layer: effect of width", "Hidden layers",
                     save_path=FIGURES_DIR / "task1_width_one_layer.png")
    plot_loss_curves({k: curves[k] for k in ["(5, 5)", "(10, 10)", "(50, 50)", "(100, 100)"]},
                     "Task 1b — two hidden layers: effect of width", "Hidden layers",
                     save_path=FIGURES_DIR / "task1_width_two_layers.png")
    plot_loss_curves({k: curves[k] for k in ["(10,)", "(10, 10)", "(10, 10, 10)", "(10, 10, 10, 10, 10)"]},
                     "Task 1c — 10 neurons per layer: effect of depth", "Hidden layers",
                     save_path=FIGURES_DIR / "task1_depth.png")
    return rows


def save(rows: list[dict]) -> None:
    with open(RESULTS_DIR / "task1_architectures.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "| Hidden layers | Parameters | Test accuracy (mean ± std, 5 seeds) | Worst seed | Epochs (mean) | Final train loss |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(f"| `{r['hidden_layers']}` | {r['parameters']} | {r['test_acc_mean']:.3f} ± {r['test_acc_std']:.3f} "
                     f"| {r['test_acc_min']:.3f} | {r['epochs_mean']:.0f} | {r['final_loss_mean']:.4f} |")
    (RESULTS_DIR / "task1_architectures.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    ensure_dirs()
    save(run())
    print(f"\nSaved table to {RESULTS_DIR} and figures to {FIGURES_DIR}")
