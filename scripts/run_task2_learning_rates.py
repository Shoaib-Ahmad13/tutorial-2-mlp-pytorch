"""Task 2: change the learning rate and observe its effect on convergence.

The architecture is fixed at the tutorial baseline (10, 10). Each learning
rate is trained with 5 seeds; the loss curves are plotted for seed 42.

Usage:
    python scripts/run_task2_learning_rates.py
"""

import csv

import numpy as np

import _bootstrap  # noqa: F401

from mlp_tutorial import MLP, TrainConfig, evaluate_model, load_iris_data, set_seed, train_model
from mlp_tutorial.plotting import plot_loss_curves
from mlp_tutorial.utils import FIGURES_DIR, RESULTS_DIR, ensure_dirs

LEARNING_RATES = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
HIDDEN_LAYERS = (10, 10)
SEEDS = [42, 43, 44, 45, 46]
MAX_EPOCHS = 1000


def run() -> list[dict]:
    data = load_iris_data(test_size=0.3, random_state=42)
    rows, curves = [], {}

    for lr in LEARNING_RATES:
        accs, epochs, losses, converged = [], [], [], []
        for seed in SEEDS:
            set_seed(seed)
            model = MLP(data.n_features, HIDDEN_LAYERS, data.n_classes)
            hist = train_model(model, data.X_train, data.y_train,
                               TrainConfig(learning_rate=lr, max_epochs=MAX_EPOCHS, seed=seed))
            accs.append(evaluate_model(model, data.X_test, data.y_test)["accuracy"])
            epochs.append(hist.n_epochs)
            losses.append(hist.loss[-1])
            converged.append(hist.converged)
            if seed == SEEDS[0]:
                curves[f"lr = {lr:g}"] = hist

        row = {
            "learning_rate": lr,
            "test_acc_mean": np.mean(accs),
            "test_acc_std": np.std(accs),
            "epochs_mean": np.mean(epochs),
            "converged_runs": f"{sum(converged)}/{len(SEEDS)}",
            "final_loss_mean": np.mean(losses),
        }
        rows.append(row)
        print(f"lr={lr:<7g} acc={row['test_acc_mean']:.3f}±{row['test_acc_std']:.3f}  "
              f"epochs={row['epochs_mean']:.0f}  converged={row['converged_runs']}  "
              f"final_loss={row['final_loss_mean']:.4f}")

    plot_loss_curves(curves, "Task 2 — effect of learning rate on the loss curve (MLP (10, 10))",
                     "Learning rate", log_y=True,
                     save_path=FIGURES_DIR / "task2_learning_rates.png")
    plot_loss_curves({k: curves[k] for k in ["lr = 0.001", "lr = 0.01", "lr = 0.1", "lr = 1"]},
                     "Task 2 — selected learning rates (linear scale)", "Learning rate",
                     save_path=FIGURES_DIR / "task2_learning_rates_selected.png")
    return rows


def save(rows: list[dict]) -> None:
    with open(RESULTS_DIR / "task2_learning_rates.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "| Learning rate | Test accuracy (mean ± std, 5 seeds) | Epochs (mean) | Converged before 1000 epochs | Final train loss |",
        "|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(f"| {r['learning_rate']:g} | {r['test_acc_mean']:.3f} ± {r['test_acc_std']:.3f} "
                     f"| {r['epochs_mean']:.0f} | {r['converged_runs']} | {r['final_loss_mean']:.4f} |")
    (RESULTS_DIR / "task2_learning_rates.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    ensure_dirs()
    save(run())
    print(f"\nSaved table to {RESULTS_DIR} and figures to {FIGURES_DIR}")
