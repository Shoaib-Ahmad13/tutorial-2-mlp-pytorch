# Tutorial 2 — MLP Classifier in PyTorch

A Multi-Layer Perceptron (MLP) classifier for the **Iris** dataset, implemented in **PyTorch**.
The handout uses scikit-learn's `MLPClassifier`; this repository rebuilds the same model and training
procedure in PyTorch, completes both tasks, and verifies the handout's backpropagation example with autograd.

**Objectives covered:** training an MLP · scaling the data · training the model · visualising the learning curve ·
understanding the training process (forward pass, backpropagation, gradient descent).

---

## Repository structure

```
tutorial-2-mlp-pytorch/
├── mlp_tutorial/                   # Reusable Python package
│   ├── data.py                     # Step 2–3: load Iris, 70/30 split, StandardScaler
│   ├── model.py                    # Step 4: MLP as a torch.nn.Module
│   ├── train.py                    # Step 4: training loop (Adam, L2, early stopping)
│   ├── evaluate.py                 # Step 5–6: accuracy, classification report, model summary
│   ├── plotting.py                 # Step 7: learning curves, confusion matrix
│   └── utils.py                    # seeding and output paths
├── scripts/
│   ├── run_baseline.py             # Steps 1–7 end to end
│   ├── run_task1_architectures.py  # Task 1: hidden layers / neurons
│   ├── run_task2_learning_rates.py # Task 2: learning rates
│   └── run_manual_backprop.py      # Mathematics section: manual backprop vs autograd
├── notebooks/
│   └── Tutorial_2_MLP_PyTorch.ipynb  # Full walkthrough with outputs and written answers
├── results/                        # Generated reports, tables (.md/.csv) and figures
├── tests/test_mlp.py               # Sanity tests (pytest)
├── requirements.txt
└── README.md
```

## Getting started

```bash
git clone <your-repo-url>
cd tutorial-2-mlp-pytorch
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run everything:

```bash
python scripts/run_baseline.py
python scripts/run_task1_architectures.py
python scripts/run_task2_learning_rates.py
python scripts/run_manual_backprop.py
pytest -q
```

Or open `notebooks/Tutorial_2_MLP_PyTorch.ipynb` (run from inside the `notebooks/` folder).
All runs are CPU-only and finish in under a minute.

---

## Implementation

| Handout (scikit-learn) | This repo (PyTorch) |
|---|---|
| `train_test_split(test_size=0.3, random_state=42)` | same (`mlp_tutorial/data.py`) |
| `StandardScaler` fitted on train, applied to test | same |
| `MLPClassifier(hidden_layer_sizes=(10, 10))`, ReLU | `MLP(4, (10, 10), 3)` = `Linear→ReLU→Linear→ReLU→Linear` |
| softmax output, log-loss | logits + `nn.CrossEntropyLoss` (softmax built in) |
| `solver='adam'`, `learning_rate_init=0.001` | `torch.optim.Adam(lr=0.001)` |
| `alpha=1e-4` L2 penalty | L2 term added to the loss (weights only) |
| `batch_size=min(200, n)` | full batch (105 samples) |
| early stop: `tol=1e-4`, `n_iter_no_change=10`, `max_iter=1000` | same rule, implemented in `train.py` |
| `random_state=42` | `set_seed(42)` (Python, NumPy, PyTorch) |
| Glorot-uniform initialisation | same, in `MLP.reset_parameters()` |

## Results — Steps 1–7 (baseline `(10, 10)`, lr = 0.001)

| Metric | Value |
|---|---|
| Test accuracy | **1.00** (45 / 45) |
| Precision / recall / F1 (all classes) | 1.00 |
| Number of layers | 4 (input, 2 hidden, output) |
| Outputs / output activation | 3 / softmax |
| Hidden activation | ReLU |
| Trainable parameters | 193 |
| Epochs until early stop | 629 (handout's sklearn run: 609) |

![Baseline learning curve](results/figures/baseline_learning_curve.png)

Full report: [`results/baseline_report.txt`](results/baseline_report.txt)

---

## Task 1 — Different numbers of hidden layers and neurons

Each architecture was trained with 5 seeds (42–46) because the test set has only 45 samples (one error = 2.2 %).

| Hidden layers | Parameters | Test accuracy (mean ± std) | Worst seed | Epochs (mean) | Final train loss |
|---|---:|---:|---:|---:|---:|
| `(5,)` | 43 | 0.978 ± 0.024 | 0.933 | 988 | 0.1431 |
| `(10,)` | 83 | 1.000 ± 0.000 | 1.000 | 992 | 0.1066 |
| `(50,)` | 403 | 1.000 ± 0.000 | 1.000 | 569 | 0.0726 |
| `(5, 5)` | 73 | 0.933 ± 0.123 | 0.689 | 839 | 0.1729 |
| `(10, 10)` | 193 | 1.000 ± 0.000 | 1.000 | 621 | 0.0700 |
| `(50, 50)` | 2953 | 1.000 ± 0.000 | 1.000 | 311 | 0.0476 |
| `(100, 100)` | 10903 | 1.000 ± 0.000 | 1.000 | 462 | 0.0101 |
| `(10, 10, 10)` | 303 | 0.996 ± 0.009 | 0.978 | 496 | 0.0560 |
| `(50, 50, 50)` | 5503 | 1.000 ± 0.000 | 1.000 | 351 | 0.0055 |
| `(10, 10, 10, 10, 10)` | 523 | 1.000 ± 0.000 | 1.000 | 500 | 0.0338 |

| Width (1 layer) | Width (2 layers) | Depth (10 neurons/layer) |
|---|---|---|
| ![](results/figures/task1_width_one_layer.png) | ![](results/figures/task1_width_two_layers.png) | ![](results/figures/task1_depth.png) |

**How does increasing the number of layers or neurons affect the accuracy and learning curve?**

- **Accuracy:** very small networks are unreliable. `(5, 5)` fell to 68.9 % on one seed because, with only five
  ReLU units per layer, a few "dead" neurons leave too little capacity. From about 10 neurons per layer upwards,
  test accuracy is 100 % on nearly every seed. Iris is an easy, almost linearly separable problem, so extra capacity
  cannot improve accuracy further.
- **Learning curve:** wider and deeper networks bring the training loss **lower and in fewer epochs**
  (`(10,)` needs ~990 epochs, `(50, 50)` ~310). Deeper networks often show a short plateau at the start before
  the loss drops sharply.
- **Cost:** the parameter count rises from 43 to over 10 000. The near-zero training loss of the largest models
  suggests they would overfit more easily on noisier data.

**What configuration gives the best performance?**
Several configurations reach 100 % on all seeds. The best trade-off is a **moderate network, `(10, 10)` or `(50, 50)`**:
perfect and stable accuracy, quick convergence and few parameters. Larger networks only add parameters and training time.

---

## Task 2 — Changing the learning rate

Architecture fixed at `(10, 10)`, 5 seeds per learning rate, max 1000 epochs.

| Learning rate | Test accuracy (mean ± std) | Epochs (mean) | Converged before 1000 epochs | Final train loss |
|---:|---:|---:|---:|---:|
| 0.0001 | 0.787 ± 0.117 | 1000 | 0/5 | 0.6206 |
| 0.0003 | 0.956 ± 0.047 | 1000 | 0/5 | 0.2076 |
| 0.001 | 1.000 ± 0.000 | 621 | 5/5 | 0.0700 |
| 0.003 | 1.000 ± 0.000 | 293 | 5/5 | 0.0527 |
| **0.01** | **1.000 ± 0.000** | **168** | 5/5 | 0.0409 |
| 0.03 | 1.000 ± 0.000 | 112 | 5/5 | 0.0373 |
| 0.1 | 0.996 ± 0.009 | 77 | 5/5 | 0.0406 |
| 0.3 | 0.982 ± 0.026 | 104 | 5/5 | 0.0542 |
| 1.0 | 0.720 ± 0.041 | 27 | 5/5 | 0.9886 |

![Learning rates](results/figures/task2_learning_rates.png)

**How does changing the learning rate affect the loss curve and the number of epochs?**

- **Too small (0.0001–0.0003):** the loss falls slowly and smoothly and never converges within 1000 epochs;
  the model is under-trained, so accuracy drops.
- **Moderate (0.001–0.03):** smooth curves reaching a low loss; going from 0.001 to 0.03 cuts the epochs needed
  from ~620 to ~110.
- **Large (0.1–0.3):** very few epochs, but the curve becomes jagged because steps overshoot the minimum,
  and accuracy is less consistent across seeds.
- **Too large (1.0):** the loss spikes in the first epochs and then oscillates at a high value; training stops
  after ~27 epochs at a poor solution (72 % accuracy). The optimiser has diverged.

In short: a higher learning rate means fewer epochs but less stability; a lower one is stable but slow.

**What learning rate provides the best balance?**
**About 0.01** (good range 0.003–0.03): it converges in ~170 epochs (about 4× faster than 0.001), the loss curve
stays smooth, and test accuracy is 100 % on every seed.

---

## Mathematics of the MLP — backpropagation check

`scripts/run_manual_backprop.py` reproduces the handout's 2-2-1 sigmoid network (X = [0.5, 0.1], y = 1),
computes every gradient by hand with the chain rule, and confirms that **PyTorch autograd gives identical values**.
It also performs one gradient-descent step (loss 0.4487 → 0.4268) and compares sigmoid and ReLU derivatives to
show the vanishing-gradient problem (sigmoid' ≤ 0.25, so ten sigmoid layers shrink the gradient by up to ~10⁻⁶).

Notes on the handout's worked example (the method is correct; these are arithmetic slips):

- Z₁[2] = 0.3·0.5 + 0.2·0.1 + 0.2 = **0.37** (the handout shows 0.38).
- Z₂ = 0.3·0.576 + 0.5·0.594 + 0.1 = **0.5698** even with the handout's own A₁ (the handout shows 0.5402), so
  later values change slightly: A₂ ≈ 0.6385, L ≈ 0.4487.
- ∂L/∂W₁ = ∂L/∂Z₁ · Xᵀ is a **2×2 matrix** (one gradient per weight), not the 2-vector shown.

Full output: [`results/manual_backprop.txt`](results/manual_backprop.txt)

---

## Conclusion

- A PyTorch `(10, 10)` MLP with standardised inputs reaches 100 % test accuracy on Iris, matching the handout's scikit-learn result.
- Network size matters mainly at the small end; above ~10 neurons per layer Iris is solved, and bigger models only converge in fewer epochs.
- The learning rate controls the speed/stability trade-off; ≈ 0.01 is the best balance here.
- Backpropagation is the chain rule applied layer by layer, and autograd reproduces the manual gradients exactly.

## Reproducibility

Results were produced with Python 3.13, PyTorch 2.x (CPU), scikit-learn 1.x and seed 42 (seeds 42–46 for the tasks).
Exact numbers can vary slightly with other library versions or hardware.
