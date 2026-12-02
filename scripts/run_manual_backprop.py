"""Mathematics of the MLP: the 2-2-1 worked example, by hand and with autograd.

Network: 2 inputs -> 2 sigmoid hidden neurons -> 1 sigmoid output, BCE loss.
The forward and backward passes are computed step by step with explicit
tensor maths (as in the handout) and then checked against PyTorch autograd.

Usage:
    python scripts/run_manual_backprop.py
"""

import numpy as np
import torch

import _bootstrap  # noqa: F401

from mlp_tutorial.utils import RESULTS_DIR, ensure_dirs

torch.set_printoptions(precision=4, sci_mode=False)


def fmt(t: torch.Tensor) -> str:
    """Pretty-print a tensor rounded to 4 decimals on one line."""
    return np.array2string(t.detach().numpy(), precision=4, suppress_small=True).replace("\n", "")


def main() -> str:
    out: list[str] = []
    log = out.append

    # 1.1 Inputs and 1.2 weights (values from the handout)
    X = torch.tensor([[0.5], [0.1]])  # (2, 1)
    W1 = torch.tensor([[0.4, 0.1], [0.3, 0.2]], requires_grad=True)  # (2, 2)
    b1 = torch.tensor([[0.1], [0.2]], requires_grad=True)  # (2, 1)
    W2 = torch.tensor([[0.3, 0.5]], requires_grad=True)  # (1, 2)
    b2 = torch.tensor([[0.1]], requires_grad=True)  # (1, 1)
    y = torch.tensor([[1.0]])

    # ---------------- 1. Forward pass ----------------
    log("1. FORWARD PASS")
    Z1 = W1 @ X + b1
    A1 = torch.sigmoid(Z1)
    Z2 = W2 @ A1 + b2
    A2 = torch.sigmoid(Z2)
    L = -(y * torch.log(A2) + (1 - y) * torch.log(1 - A2))
    log(f"Z1 = W1·X + b1          = {fmt(Z1)}")
    log(f"A1 = sigmoid(Z1)        = {fmt(A1)}")
    log(f"Z2 = W2·A1 + b2         = {fmt(Z2)}")
    log(f"A2 = sigmoid(Z2)        = {fmt(A2)}")
    log(f"L  = BCE(A2, y=1)       = {L.item():.4f}")

    # ---------------- 2. Backward pass (by hand) ----------------
    with torch.no_grad():
        log("\n2. BACKWARD PASS (manual chain rule)")
        dL_dA2 = -(y / A2) + (1 - y) / (1 - A2)
        dA2_dZ2 = A2 * (1 - A2)
        dL_dZ2 = dL_dA2 * dA2_dZ2  # simplifies to A2 - y
        dL_dW2 = dL_dZ2 @ A1.T  # (1, 2)
        dL_db2 = dL_dZ2
        log(f"dL/dA2  = -y/A2 + (1-y)/(1-A2) = {fmt(dL_dA2)}")
        log(f"dA2/dZ2 = A2(1-A2)             = {fmt(dA2_dZ2)}")
        log(f"dL/dZ2  = dL/dA2 · dA2/dZ2     = {fmt(dL_dZ2)}   (= A2 - y)")
        log(f"dL/dW2  = dL/dZ2 · A1ᵀ         = {fmt(dL_dW2)}")
        log(f"dL/db2  = dL/dZ2               = {fmt(dL_db2)}")

        dL_dA1 = W2.T @ dL_dZ2  # (2, 1)
        dA1_dZ1 = A1 * (1 - A1)
        dL_dZ1 = dL_dA1 * dA1_dZ1  # element-wise
        dL_dW1 = dL_dZ1 @ X.T  # (2, 2) outer product
        dL_db1 = dL_dZ1
        log(f"dL/dA1  = W2ᵀ · dL/dZ2         = {fmt(dL_dA1)}")
        log(f"dA1/dZ1 = A1(1-A1)             = {fmt(dA1_dZ1)}")
        log(f"dL/dZ1  = dL/dA1 ⊙ dA1/dZ1     = {fmt(dL_dZ1)}")
        log(f"dL/dW1  = dL/dZ1 · Xᵀ          = {fmt(dL_dW1)}   (2x2, one entry per weight)")
        log(f"dL/db1  = dL/dZ1               = {fmt(dL_db1)}")

    # ---------------- 3. Check with autograd ----------------
    L.backward()
    log("\n3. AUTOGRAD CHECK (PyTorch loss.backward())")
    checks = {"W2": (dL_dW2, W2.grad), "b2": (dL_db2, b2.grad),
              "W1": (dL_dW1, W1.grad), "b1": (dL_db1, b1.grad)}
    for name, (manual, auto) in checks.items():
        ok = torch.allclose(manual, auto, atol=1e-6)
        log(f"dL/d{name}: autograd = {fmt(auto)}  match manual: {ok}")
        assert ok, f"Gradient mismatch for {name}"

    # ---------------- 4. One gradient-descent update ----------------
    lr = 0.1
    with torch.no_grad():
        for p in (W1, b1, W2, b2):
            p -= lr * p.grad
        A2_new = torch.sigmoid(W2 @ torch.sigmoid(W1 @ X + b1) + b2)
        L_new = -torch.log(A2_new)
    log(f"\n4. ONE UPDATE STEP (learning rate {lr})")
    log(f"Loss before: {L.item():.4f}  ->  loss after: {L_new.item():.4f}  (decreased: {L_new.item() < L.item()})")

    # ---------------- 5. Vanishing gradient: sigmoid vs ReLU ----------------
    log("\n5. SIGMOID vs ReLU DERIVATIVE (why ReLU is preferred in hidden layers)")
    z = torch.tensor([-6.0, -2.0, 0.0, 2.0, 6.0])
    log(f"z            = {z.tolist()}")
    log(f"sigmoid'(z)  = {fmt(torch.sigmoid(z) * (1 - torch.sigmoid(z)))}   (max 0.25)")
    log(f"relu'(z)     = {fmt((z > 0).float())}   (exactly 1 for z > 0)")
    log("Each sigmoid layer multiplies the backpropagated gradient by at most 0.25,")
    log(f"so after 10 sigmoid layers it is scaled by at most 0.25^10 = {0.25**10:.2e}.")

    log("\nNOTES on the handout's worked example (the method is right; two arithmetic slips):")
    log("  * Z1[2] = 0.3·0.5 + 0.2·0.1 + 0.2 = 0.37 (handout shows 0.38).")
    log("  * Z2 = 0.3·0.576 + 0.5·0.594 + 0.1 = 0.5698 even with the handout's own A1 (handout shows 0.5402);")
    log("    the later handout numbers (A2 = 0.6319, L = 0.458, ...) carry this slip forward.")
    log("  * dL/dW1 is a 2x2 matrix, dL/dZ1 · Xᵀ (one gradient per weight), not the 2-vector dL/dZ1.")

    text = "\n".join(out)
    print(text)
    return text


if __name__ == "__main__":
    ensure_dirs()
    (RESULTS_DIR / "manual_backprop.txt").write_text(main() + "\n")
