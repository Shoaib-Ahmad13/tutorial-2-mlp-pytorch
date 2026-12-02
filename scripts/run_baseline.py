"""Tutorial Steps 1-7: train the baseline (10, 10) MLP on Iris and evaluate it.

Usage:
    python scripts/run_baseline.py
"""

import json

import _bootstrap  # noqa: F401

from mlp_tutorial import MLP, TrainConfig, evaluate_model, load_iris_data, set_seed, train_model
from mlp_tutorial.evaluate import model_summary
from mlp_tutorial.plotting import plot_confusion_matrix, plot_learning_curve
from mlp_tutorial.utils import FIGURES_DIR, RESULTS_DIR, ensure_dirs

SEED = 42
HIDDEN_LAYERS = (10, 10)
LEARNING_RATE = 1e-3


def main() -> None:
    ensure_dirs()
    set_seed(SEED)

    # Step 2 & 3 — load, split (70/30) and standardise the data
    data = load_iris_data(test_size=0.3, random_state=SEED)
    print(f"Train samples: {len(data.y_train)} | Test samples: {len(data.y_test)}")
    print(f"Classes: {data.class_names}")
    print(f"Scaled train mean (≈0): {data.X_train.mean(0).numpy().round(3)}")
    print(f"Scaled train std  (≈1): {data.X_train.std(0, unbiased=False).numpy().round(3)}\n")

    # Step 4 — create and train the MLP: two hidden layers of 10 neurons
    model = MLP(data.n_features, HIDDEN_LAYERS, data.n_classes, activation="relu")
    config = TrainConfig(learning_rate=LEARNING_RATE, max_epochs=1000, seed=SEED)
    history = train_model(model, data.X_train, data.y_train, config, data.X_test, data.y_test)

    # Step 5 — predictions and evaluation
    results = evaluate_model(model, data.X_test, data.y_test, data.class_names)
    print(f"Accuracy: {results['accuracy']:.2f}")
    print("Classification Report:\n", results["report"])

    # Step 6 — model structure and training information
    summary = model_summary(model, history)
    print(summary)

    # Step 7 — learning curve
    plot_learning_curve(history, save_path=FIGURES_DIR / "baseline_learning_curve.png")
    plot_confusion_matrix(
        results["confusion_matrix"], data.class_names,
        title="Baseline MLP (10, 10) — test set",
        save_path=FIGURES_DIR / "baseline_confusion_matrix.png",
    )

    # Save outputs for the report
    (RESULTS_DIR / "baseline_report.txt").write_text(
        f"Accuracy: {results['accuracy']:.4f}\n\nClassification Report:\n{results['report']}\n\n{summary}\n"
    )
    (RESULTS_DIR / "baseline_metrics.json").write_text(json.dumps({
        "hidden_layer_sizes": list(HIDDEN_LAYERS),
        "learning_rate": LEARNING_RATE,
        "seed": SEED,
        "epochs": history.n_epochs,
        "converged": history.converged,
        "final_training_loss": round(history.loss[-1], 4),
        "test_accuracy": round(results["accuracy"], 4),
        "classification_report": results["report_dict"],
    }, indent=2))
    print(f"\nSaved figures to {FIGURES_DIR} and reports to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
