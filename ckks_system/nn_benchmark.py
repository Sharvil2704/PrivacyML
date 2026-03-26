"""
Neural Network Encrypted Inference — CKKS vs TFHE-rs
====================================================

1. Generate synthetic financial data with binary labels
2. Train a 13→16→8→1 MLP in numpy
3. Run plaintext inference (baseline)
4. Run CKKS encrypted inference (polynomial activations)
5. Export weights as JSON for TFHE-rs benchmark
6. Compare accuracy and speed

Run:
  python3 nn_benchmark.py
"""

import json
import math
import time
from typing import Any

import numpy as np
import tenseal as ts
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

console = Console()

# ── Config ────────────────────────────────────────────────────────────────────

N_TRAIN       = 10_000
N_TEST        = 500
N_FEATURES    = 13
ARCH          = [13, 16, 8, 1]  # input → hidden → hidden → output
LR            = 0.01
EPOCHS        = 200
BATCH_SIZE    = 256
SEED          = 42

# CKKS — need depth 5 for 3 linear layers + 2 activations
POLY_DEGREE   = 16_384
COEFF_BITS    = [60, 40, 40, 40, 40, 40, 60]  # depth = 5
SCALE         = 2**40


# ── Data Generation ──────────────────────────────────────────────────────────

def generate_data(n, seed=42):
    rng = np.random.default_rng(seed)
    X = np.zeros((n, N_FEATURES))
    # Same distributions as our CKKS benchmark
    X[:, 0]  = rng.normal(50000, 30000, n)      # balance
    X[:, 1]  = rng.uniform(5000, 100000, n)      # credit_limit
    X[:, 2]  = rng.normal(6000, 3000, n)         # monthly_income
    X[:, 3]  = rng.uniform(0, 1, n)              # debt_ratio
    X[:, 4]  = rng.uniform(1, 20, n)             # num_accounts
    X[:, 5]  = rng.normal(700, 80, n)            # credit_score
    X[:, 6]  = rng.normal(200000, 150000, n)     # loan_amount
    X[:, 7]  = rng.uniform(2, 25, n)             # interest_rate
    X[:, 8]  = rng.normal(1500, 800, n)          # monthly_payment
    X[:, 9]  = rng.uniform(0, 40, n)             # years_employed
    X[:, 10] = rng.uniform(18, 80, n)            # age
    X[:, 11] = rng.uniform(0, 5, n)              # num_dependents
    X[:, 12] = rng.normal(30000, 25000, n)       # savings

    # Label: high risk if debt_ratio > 0.5 AND credit_score < 650 AND low savings
    risk_score = (
        0.4 * (X[:, 3] > 0.5).astype(float) +
        0.3 * (X[:, 5] < 650).astype(float) +
        0.2 * (X[:, 12] < 10000).astype(float) +
        0.1 * (X[:, 7] > 15).astype(float) +
        rng.normal(0, 0.1, n)
    )
    y = (risk_score > 0.5).astype(float).reshape(-1, 1)
    return X, y


def normalize(X, mu=None, sigma=None):
    if mu is None:
        mu = X.mean(axis=0)
        sigma = X.std(axis=0) + 1e-8
    return (X - mu) / sigma, mu, sigma


# ── Simple MLP (numpy) ───────────────────────────────────────────────────────

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

def relu(x):
    return np.maximum(0, x)

def relu_deriv(x):
    return (x > 0).astype(float)

def square_act(x):
    """Polynomial activation compatible with CKKS (just x²)."""
    return x * x

def square_act_deriv(x):
    return 2 * x


class MLP:
    def __init__(self, arch, seed=42):
        rng = np.random.default_rng(seed)
        self.weights = []
        self.biases = []
        for i in range(len(arch) - 1):
            # He initialization
            scale = np.sqrt(2.0 / arch[i])
            W = rng.normal(0, scale, (arch[i], arch[i + 1]))
            b = np.zeros((1, arch[i + 1]))
            self.weights.append(W)
            self.biases.append(b)

    def forward(self, X, use_square=False):
        """Forward pass. use_square=True for CKKS-compatible activation."""
        self.activations = [X]
        self.pre_activations = []
        h = X
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            z = h @ W + b
            self.pre_activations.append(z)
            if i < len(self.weights) - 1:  # hidden layers
                if use_square:
                    h = square_act(z)
                else:
                    h = relu(z)
            else:  # output layer
                h = sigmoid(z)
            self.activations.append(h)
        return h

    def backward(self, y, lr, use_square=False):
        m = y.shape[0]
        output = self.activations[-1]
        delta = output - y  # BCE gradient for sigmoid output

        for i in reversed(range(len(self.weights))):
            dW = self.activations[i].T @ delta / m
            db = delta.mean(axis=0, keepdims=True)

            if i > 0:
                delta = delta @ self.weights[i].T
                if use_square:
                    delta *= square_act_deriv(self.pre_activations[i - 1])
                else:
                    delta *= relu_deriv(self.pre_activations[i - 1])

            self.weights[i] -= lr * dW
            self.biases[i] -= lr * db

    def predict(self, X, use_square=False):
        return (self.forward(X, use_square=use_square) > 0.5).astype(float)

    def accuracy(self, X, y, use_square=False):
        preds = self.predict(X, use_square=use_square)
        return (preds == y).mean()

    def export_weights(self):
        """Export weights as JSON-serializable dicts."""
        return {
            "arch": ARCH,
            "weights": [W.tolist() for W in self.weights],
            "biases": [b.tolist() for b in self.biases],
        }


# ── CKKS Encrypted Inference ────────────────────────────────────────────────

def ckks_encrypted_inference(ctx, model, X_sample, slot_count):
    """
    Run encrypted inference on individual samples.
    Encrypt inputs → linear layers with plaintext weights → square activation.
    """
    results = []
    timings = {
        "encrypt_ms": [],
        "layer1_ms": [],
        "act1_ms": [],
        "layer2_ms": [],
        "act2_ms": [],
        "layer3_ms": [],
        "decrypt_ms": [],
        "total_ms": [],
    }

    W1, W2, W3 = model.weights
    b1, b2, b3 = model.biases

    for idx in range(len(X_sample)):
        x = X_sample[idx]
        t_total = time.perf_counter()

        # ── Encrypt input features (13 separate ciphertexts) ─────────────
        t0 = time.perf_counter()
        enc_x = [ts.ckks_vector(ctx, [float(v)]) for v in x]
        timings["encrypt_ms"].append((time.perf_counter() - t0) * 1000)

        # ── Layer 1: 13 → 16 ────────────────────────────────────────────
        t0 = time.perf_counter()
        layer1_out = []
        for j in range(W1.shape[1]):
            acc = enc_x[0] * float(W1[0, j])
            for i in range(1, W1.shape[0]):
                acc += enc_x[i] * float(W1[i, j])
            acc += float(b1[0, j])
            layer1_out.append(acc)
        timings["layer1_ms"].append((time.perf_counter() - t0) * 1000)

        # ── Square activation ────────────────────────────────────────────
        t0 = time.perf_counter()
        layer1_act = [v * v for v in layer1_out]
        timings["act1_ms"].append((time.perf_counter() - t0) * 1000)

        # ── Layer 2: 16 → 8 ─────────────────────────────────────────────
        t0 = time.perf_counter()
        layer2_out = []
        for j in range(W2.shape[1]):
            acc = layer1_act[0] * float(W2[0, j])
            for i in range(1, W2.shape[0]):
                acc += layer1_act[i] * float(W2[i, j])
            acc += float(b2[0, j])
            layer2_out.append(acc)
        timings["layer2_ms"].append((time.perf_counter() - t0) * 1000)

        # ── Square activation ────────────────────────────────────────────
        t0 = time.perf_counter()
        layer2_act = [v * v for v in layer2_out]
        timings["act2_ms"].append((time.perf_counter() - t0) * 1000)

        # ── Layer 3: 8 → 1 ──────────────────────────────────────────────
        t0 = time.perf_counter()
        acc = layer2_act[0] * float(W3[0, 0])
        for i in range(1, W3.shape[0]):
            acc += layer2_act[i] * float(W3[i, 0])
        acc += float(b3[0, 0])
        timings["layer3_ms"].append((time.perf_counter() - t0) * 1000)

        # ── Decrypt output ───────────────────────────────────────────────
        t0 = time.perf_counter()
        dec_val = acc.decrypt()[0]
        timings["decrypt_ms"].append((time.perf_counter() - t0) * 1000)

        timings["total_ms"].append((time.perf_counter() - t_total) * 1000)
        results.append(dec_val)

    return results, timings


# ── Helpers ──────────────────────────────────────────────────────────────────

def section(title):
    console.rule(f"[bold cyan]{title}[/bold cyan]")

def kv(title, data):
    t = Table(title=title, box=box.SIMPLE_HEAD)
    t.add_column("Key", style="dim", no_wrap=True)
    t.add_column("Value", style="green")
    for k, v in data.items():
        t.add_row(str(k), str(v))
    console.print(t)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    console.print(Panel.fit(
        "[bold white]Neural Network — CKKS Encrypted Inference Benchmark[/bold white]\n"
        f"[dim]Architecture: {' → '.join(map(str, ARCH))} | "
        f"Activation: x² (CKKS-compatible)[/dim]",
        border_style="cyan",
    ))

    # ── 1. Generate data ─────────────────────────────────────────────────
    section("1 · Dataset")
    X_train, y_train = generate_data(N_TRAIN, seed=SEED)
    X_test, y_test = generate_data(N_TEST, seed=SEED + 1)
    X_train_n, mu, sigma = normalize(X_train)
    X_test_n, _, _ = normalize(X_test, mu, sigma)

    console.print(f"  Train: {N_TRAIN} samples, Test: {N_TEST} samples")
    console.print(f"  Features: {N_FEATURES}, Label balance: "
                  f"{y_train.mean():.2%} positive")

    # ── 2. Train MLP ─────────────────────────────────────────────────────
    section("2 · Train MLP (square activation, numpy)")
    model = MLP(ARCH, seed=SEED)

    t0 = time.perf_counter()
    for epoch in range(EPOCHS):
        # Mini-batch SGD
        perm = np.random.permutation(N_TRAIN)
        for start in range(0, N_TRAIN, BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            model.forward(X_train_n[idx], use_square=True)
            model.backward(y_train[idx], lr=LR, use_square=True)

        if (epoch + 1) % 50 == 0:
            acc = model.accuracy(X_test_n, y_test, use_square=True)
            loss_out = model.forward(X_test_n, use_square=True)
            loss = -np.mean(y_test * np.log(loss_out + 1e-8) +
                           (1 - y_test) * np.log(1 - loss_out + 1e-8))
            console.print(f"  Epoch {epoch+1:>4d}: acc={acc:.4f}  loss={loss:.4f}")

    train_s = time.perf_counter() - t0
    final_acc = model.accuracy(X_test_n, y_test, use_square=True)
    console.print(f"  Training time: {train_s:.2f}s")
    console.print(f"  Final test accuracy: [bold green]{final_acc:.4f}[/bold green]")

    # ── 3. Plaintext inference baseline ──────────────────────────────────
    section("3 · Plaintext Inference Baseline")
    n_infer = 20  # samples for encrypted benchmark
    X_infer = X_test_n[:n_infer]
    y_infer = y_test[:n_infer]

    t0 = time.perf_counter()
    plain_out = model.forward(X_infer, use_square=True)
    plain_ms = (time.perf_counter() - t0) * 1000
    plain_preds = (plain_out > 0.5).astype(float)
    plain_acc = (plain_preds == y_infer).mean()

    console.print(f"  {n_infer} samples in {plain_ms:.3f} ms "
                  f"({plain_ms/n_infer:.4f} ms/sample)")
    console.print(f"  Accuracy: {plain_acc:.4f}")

    # ── 4. CKKS Context ─────────────────────────────────────────────────
    section("4 · CKKS Context (depth=5 for 3-layer network)")
    t0 = time.perf_counter()
    ctx = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=POLY_DEGREE,
        coeff_mod_bit_sizes=COEFF_BITS,
    )
    ctx.global_scale = SCALE
    ctx.generate_galois_keys()
    slot_count = POLY_DEGREE // 2
    ctx_ms = (time.perf_counter() - t0) * 1000
    console.print(f"  poly={POLY_DEGREE}  depth={len(COEFF_BITS)-2}  "
                  f"scale=2^40  [{ctx_ms:.0f} ms]")

    # ── 5. CKKS encrypted inference ──────────────────────────────────────
    section(f"5 · CKKS Encrypted Inference ({n_infer} samples)")
    console.print(f"  Architecture: {' → '.join(map(str, ARCH))}")
    console.print(f"  Activation: x² (polynomial, CKKS-native)")
    console.print(f"  Weights: plaintext | Inputs: encrypted")

    enc_results, timings = ckks_encrypted_inference(
        ctx, model, X_infer, slot_count
    )

    # Compare with plaintext
    enc_preds = np.array([1.0 if sigmoid(v) > 0.5 else 0.0 for v in enc_results])
    enc_acc = (enc_preds == y_infer.flatten()).mean()

    # Output agreement with plaintext inference
    agreement = sum(
        1 for ep, pp in zip(enc_preds, plain_preds.flatten())
        if ep == pp
    ) / len(enc_preds)

    # Timing stats
    avg_timings = {k: np.mean(v) for k, v in timings.items()}
    p95_total = np.percentile(timings["total_ms"], 95)

    kv("CKKS Encrypted Inference", {
        "samples":           n_infer,
        "mean_total_ms":     f"{avg_timings['total_ms']:.1f}",
        "p95_total_ms":      f"{p95_total:.1f}",
        "mean_encrypt_ms":   f"{avg_timings['encrypt_ms']:.1f}",
        "mean_layer1_ms":    f"{avg_timings['layer1_ms']:.1f}",
        "mean_act1_ms":      f"{avg_timings['act1_ms']:.1f}",
        "mean_layer2_ms":    f"{avg_timings['layer2_ms']:.1f}",
        "mean_act2_ms":      f"{avg_timings['act2_ms']:.1f}",
        "mean_layer3_ms":    f"{avg_timings['layer3_ms']:.1f}",
        "mean_decrypt_ms":   f"{avg_timings['decrypt_ms']:.1f}",
        "encrypted_acc":     f"{enc_acc:.4f}",
        "plaintext_acc":     f"{plain_acc:.4f}",
        "enc/plain_agree":   f"{agreement:.2%}",
    })

    # ── 6. Export weights for TFHE-rs ────────────────────────────────────
    section("6 · Export Weights for TFHE-rs")
    export = model.export_weights()
    export["normalization"] = {"mu": mu.tolist(), "sigma": sigma.tolist()}
    export["test_inputs"] = X_infer.tolist()
    export["test_labels"] = y_infer.flatten().tolist()
    export["plain_outputs"] = plain_out.flatten().tolist()

    weights_path = "../tfhe_benchmark/weights.json"
    with open(weights_path, "w") as f:
        json.dump(export, f)
    console.print(f"  Saved to {weights_path}")
    console.print(f"  Architecture: {ARCH}")
    console.print(f"  Weight shapes: {[W.shape for W in model.weights]}")

    # ── 7. Summary ───────────────────────────────────────────────────────
    section("7 · Summary (CKKS side)")

    total_ops = (13*16 + 16 + 16*8 + 8 + 8*1)  # muls + activations per sample
    console.print(f"  Ops per inference:    {total_ops} encrypted operations")
    console.print(f"  CKKS time/sample:     [bold green]{avg_timings['total_ms']:.1f} ms[/bold green]")
    console.print(f"  Plaintext time/sample: {plain_ms/n_infer:.4f} ms")
    if plain_ms > 0:
        slowdown = avg_timings['total_ms'] / (plain_ms / n_infer)
        console.print(f"  Encrypted slowdown:   {slowdown:.0f}x vs plaintext")
    console.print(f"\n  [dim]Now run: cd ../tfhe_benchmark && "
                  f"cargo run --release[/dim]")
    console.print(f"  [dim]to get TFHE-rs numbers for comparison.[/dim]")

    console.print(Panel.fit(
        f"[bold green]CKKS encrypted inference complete[/bold green]\n"
        f"[dim]{n_infer} samples @ {avg_timings['total_ms']:.1f} ms/sample\n"
        f"Accuracy: {enc_acc:.2%} (vs {plain_acc:.2%} plaintext)\n"
        f"Agreement with plaintext: {agreement:.2%}[/dim]",
        border_style="green",
    ))


if __name__ == "__main__":
    main()
