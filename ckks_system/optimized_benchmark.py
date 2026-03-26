#!/usr/bin/env python3
"""
Three Optimizations Benchmark
==============================

1. Feature Pruning         — drop low-weight features before encryption
2. Quantization-Aware Training — train model on quantized features
3. Adaptive Bit Allocation — important features get more bits, weak ones fewer

Compares all combinations against baselines on 250K rows × 80 features.

Run:
  python3 optimized_benchmark.py
"""

import gc
import math
import time
from typing import Any

import numpy as np
import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

import tenseal as ts
from ckks_store import build_context
from compressed_store import CompressedCKKSStore

console = Console()

# ── Config ────────────────────────────────────────────────────────────────────

SEED       = 42
N_FEATURES = 80
N_ROWS     = 250_000
POLY_DEG   = 16_384
N_WORKERS  = 4

_rng = np.random.default_rng(SEED)
TRUE_W = _rng.standard_normal(N_FEATURES) * 0.01


# ── Data ──────────────────────────────────────────────────────────────────────

def make_data(batch_idx: int, n_rows: int = N_ROWS):
    rng = np.random.default_rng(SEED * 10_000 + batch_idx)
    X = rng.standard_normal((n_rows, N_FEATURES))
    X[:, :20]   *= 100
    X[:, 20:40] *= 10_000
    X[:, 40:60] *= 1_000_000
    X[:, 60:]   *= 10
    y = ((X @ TRUE_W + rng.standard_normal(n_rows) * 0.3) > 0).astype(int)
    return X, y


def to_df(X, col_names=None):
    if col_names is None:
        col_names = [f"f{i:03d}" for i in range(X.shape[1])]
    d = {col_names[i]: X[:, i] for i in range(X.shape[1])}
    d["record_id"] = [f"R-{i:08d}" for i in range(X.shape[0])]
    return pd.DataFrame(d)


def section(t):
    console.rule(f"[bold cyan]{t}[/bold cyan]")


def kv(title, d):
    t = Table(title=title, box=box.SIMPLE_HEAD)
    t.add_column("Metric", style="dim", no_wrap=True)
    t.add_column("Value", style="green")
    for k, v in d.items():
        t.add_row(str(k), str(v))
    console.print(t)


# ══════════════════════════════════════════════════════════════════════════════

def run_encrypted_inference(model, X_infer, y_infer, ctx, slot_count,
                            col_names, quant_bits=6, bit_allocation=None,
                            label=""):
    """Encrypt → decrypt → predict.  Returns stats dict."""
    df = to_df(X_infer, col_names)

    store = CompressedCKKSStore(
        ctx, slot_count=slot_count, quant_bits=quant_bits,
        bit_allocation=bit_allocation,
    )

    t0 = time.perf_counter()
    store.compress_and_encrypt(df)
    enc_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    X_dec = store.decrypt_to_array(parallel=True, n_workers=N_WORKERS)
    dec_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    probs = model.predict_proba(X_dec)[:, 1]
    pred_s = time.perf_counter() - t0

    preds = (probs > 0.5).astype(int)
    total_s = enc_s + dec_s + pred_s

    st = store.stats
    del store, df, X_dec
    gc.collect()

    return {
        "label":       label,
        "features":    X_infer.shape[1],
        "quant_bits":  quant_bits,
        "adaptive":    bit_allocation is not None,
        "cts":         st["total_ciphertexts"],
        "enc_MB":      st["total_MB"],
        "ppr":         st["packs_per_row"],
        "encrypt_s":   round(enc_s, 3),
        "decrypt_s":   round(dec_s, 3),
        "predict_s":   round(pred_s, 4),
        "total_s":     round(total_s, 3),
        "accuracy":    round(accuracy_score(y_infer, preds), 4),
        "auc":         round(roc_auc_score(y_infer, probs), 4),
    }


# ══════════════════════════════════════════════════════════════════════════════

def main():
    console.print(Panel.fit(
        "[bold]Optimization Benchmark: Pruning + Quant-Aware Training + Adaptive Bits[/bold]\n"
        f"[dim]{N_ROWS:,} rows × {N_FEATURES} features[/dim]",
        border_style="cyan",
    ))

    # ── Setup ─────────────────────────────────────────────────────────────────
    section("1 · Setup")
    ctx, slot_count = build_context(poly_modulus_degree=POLY_DEG)
    console.print(f"  CKKS slots={slot_count:,}")

    X_train, y_train = make_data(batch_idx=0)
    X_infer, y_infer = make_data(batch_idx=99)
    all_col_names = [f"f{i:03d}" for i in range(N_FEATURES)]

    # ── Train standard model (float64 baseline) ──────────────────────────────
    section("2 · Standard Model (trained on float64)")
    model_std = LogisticRegression(max_iter=500, solver="lbfgs", n_jobs=-1)
    model_std.fit(X_train, y_train)
    raw_probs = model_std.predict_proba(X_infer)[:, 1]
    raw_preds = (raw_probs > 0.5).astype(int)
    raw_acc = accuracy_score(y_infer, raw_preds)
    console.print(f"  Raw accuracy: {raw_acc:.4f}  "
                  f"AUC: {roc_auc_score(y_infer, raw_probs):.4f}")

    weights = np.abs(model_std.coef_[0])
    console.print(f"  Weight range: [{weights.min():.6f}, {weights.max():.6f}]  "
                  f"mean: {weights.mean():.6f}")

    # ══════════════════════════════════════════════════════════════════════════
    #  OPTIMIZATION 1: Feature Pruning
    # ══════════════════════════════════════════════════════════════════════════
    section("3 · Optimization 1 — Feature Pruning")

    # Rank features by absolute weight
    weight_rank = np.argsort(weights)[::-1]  # descending
    console.print("  Feature importance (top 10 / bottom 10):")
    for i in range(10):
        idx = weight_rank[i]
        console.print(f"    #{i+1:2d}  f{idx:03d}  |w|={weights[idx]:.6f}")
    console.print("    ...")
    for i in range(N_FEATURES - 5, N_FEATURES):
        idx = weight_rank[i]
        console.print(f"    #{i+1:2d}  f{idx:03d}  |w|={weights[idx]:.6f}")

    # Try different keep percentages
    prune_results = []
    for keep_pct in [100, 75, 50, 30, 20]:
        n_keep = max(1, int(N_FEATURES * keep_pct / 100))
        keep_idx = weight_rank[:n_keep]
        keep_cols = [all_col_names[i] for i in keep_idx]

        # Retrain on pruned features
        model_pruned = LogisticRegression(max_iter=500, solver="lbfgs", n_jobs=-1)
        model_pruned.fit(X_train[:, keep_idx], y_train)

        # Raw pruned accuracy
        raw_p = model_pruned.predict_proba(X_infer[:, keep_idx])[:, 1]
        raw_pruned_acc = accuracy_score(y_infer, (raw_p > 0.5).astype(int))

        # Encrypted inference on pruned features
        r = run_encrypted_inference(
            model_pruned, X_infer[:, keep_idx], y_infer,
            ctx, slot_count, keep_cols, quant_bits=6,
            label=f"prune-{keep_pct}%",
        )
        r["raw_pruned_acc"] = round(raw_pruned_acc, 4)
        r["n_kept"] = n_keep
        r["keep_pct"] = keep_pct
        prune_results.append(r)

        console.print(f"  keep={keep_pct:3d}% ({n_keep:2d} feat) → "
                      f"CTs={r['cts']:3d}  {r['enc_MB']:5.0f}MB  "
                      f"total={r['total_s']:.1f}s  "
                      f"acc={r['accuracy']:.4f} (raw_pruned={raw_pruned_acc:.4f})")

    # ══════════════════════════════════════════════════════════════════════════
    #  OPTIMIZATION 2: Quantization-Aware Training
    # ══════════════════════════════════════════════════════════════════════════
    section("4 · Optimization 2 — Quantization-Aware Training")

    qat_results = []
    for qb in [4, 6, 8]:
        console.print(f"\n  Training on {qb}-bit quantized features...")

        # Quantize training data the same way the store will
        X_train_q = _quantize_array(X_train, qb)
        X_infer_q_reference = _quantize_array(X_infer, qb)

        model_qat = LogisticRegression(max_iter=500, solver="lbfgs", n_jobs=-1)
        model_qat.fit(X_train_q, y_train)

        # Raw accuracy on quantized inference data (upper bound for encrypted)
        raw_q_probs = model_qat.predict_proba(X_infer_q_reference)[:, 1]
        raw_q_acc = accuracy_score(y_infer, (raw_q_probs > 0.5).astype(int))

        # Standard model on same encrypted data (for comparison)
        r_std = run_encrypted_inference(
            model_std, X_infer, y_infer,
            ctx, slot_count, all_col_names, quant_bits=qb,
            label=f"std-model-{qb}b",
        )

        # QAT model on encrypted data
        r_qat = run_encrypted_inference(
            model_qat, X_infer, y_infer,
            ctx, slot_count, all_col_names, quant_bits=qb,
            label=f"qat-model-{qb}b",
        )
        r_qat["raw_quant_acc"] = round(raw_q_acc, 4)

        qat_results.append({
            "bits": qb,
            "std_acc": r_std["accuracy"],
            "qat_acc": r_qat["accuracy"],
            "raw_quant_acc": round(raw_q_acc, 4),
            "delta": round(r_qat["accuracy"] - r_std["accuracy"], 4),
            "cts": r_qat["cts"],
            "enc_MB": r_qat["enc_MB"],
            "total_s": r_qat["total_s"],
        })

        console.print(f"    {qb}-bit: std_model={r_std['accuracy']:.4f}  "
                      f"qat_model={r_qat['accuracy']:.4f}  "
                      f"delta={r_qat['accuracy'] - r_std['accuracy']:+.4f}  "
                      f"raw_on_quant={raw_q_acc:.4f}")

    # ══════════════════════════════════════════════════════════════════════════
    #  OPTIMIZATION 3: Adaptive Bit Allocation
    # ══════════════════════════════════════════════════════════════════════════
    section("5 · Optimization 3 — Adaptive Per-Column Bit Allocation")

    # Allocate bits proportional to feature importance
    # Strategy: top 25% features → high bits, bottom 25% → low bits, middle → medium
    console.print("  Strategy: allocate bits by |weight| quartile\n"
                  "    Q4 (top 25%)    → 10 bits\n"
                  "    Q3 (50-75%)     → 6 bits\n"
                  "    Q2 (25-50%)     → 4 bits\n"
                  "    Q1 (bottom 25%) → 2 bits\n")

    quartile_bits = {4: 10, 3: 6, 2: 4, 1: 2}
    quartiles = np.digitize(
        weights,
        bins=np.percentile(weights, [25, 50, 75]),
    ) + 1  # 1..4

    bit_alloc = {}
    avg_bits = 0.0
    for i, col in enumerate(all_col_names):
        bits = quartile_bits[quartiles[i]]
        bit_alloc[col] = bits
        avg_bits += bits
    avg_bits /= N_FEATURES

    console.print(f"  Average bits/feature: {avg_bits:.1f}  "
                  f"(vs uniform 6-bit)")

    # Show allocation summary
    for q in [4, 3, 2, 1]:
        count = sum(1 for v in quartiles if v == q)
        bits = quartile_bits[q]
        console.print(f"    Q{q}: {count} features × {bits} bits")

    # Run adaptive with standard model
    r_adapt_std = run_encrypted_inference(
        model_std, X_infer, y_infer,
        ctx, slot_count, all_col_names, quant_bits=6,
        bit_allocation=bit_alloc, label="adaptive-std",
    )
    console.print(f"\n  Adaptive (std model): acc={r_adapt_std['accuracy']:.4f}  "
                  f"CTs={r_adapt_std['cts']}  {r_adapt_std['enc_MB']:.0f}MB  "
                  f"{r_adapt_std['total_s']:.1f}s")

    # Run adaptive with QAT model (trained on adaptive-quantized data)
    console.print("  Training QAT model on adaptive-quantized features...")
    X_train_adapt = _quantize_array_adaptive(X_train, all_col_names, bit_alloc)
    model_adapt_qat = LogisticRegression(max_iter=500, solver="lbfgs", n_jobs=-1)
    model_adapt_qat.fit(X_train_adapt, y_train)

    r_adapt_qat = run_encrypted_inference(
        model_adapt_qat, X_infer, y_infer,
        ctx, slot_count, all_col_names, quant_bits=6,
        bit_allocation=bit_alloc, label="adaptive-qat",
    )
    console.print(f"  Adaptive (QAT model): acc={r_adapt_qat['accuracy']:.4f}  "
                  f"CTs={r_adapt_qat['cts']}  {r_adapt_qat['enc_MB']:.0f}MB  "
                  f"{r_adapt_qat['total_s']:.1f}s")

    # ══════════════════════════════════════════════════════════════════════════
    #  COMBINED: Pruning + QAT + Adaptive bits
    # ══════════════════════════════════════════════════════════════════════════
    section("6 · Combined — All Three Optimizations")

    # Keep top 50% features + adaptive bits on those + QAT
    n_keep = N_FEATURES // 2
    keep_idx = weight_rank[:n_keep]
    keep_cols = [all_col_names[i] for i in keep_idx]

    # Adaptive bits for kept features (all important, so use 6/10 split)
    kept_weights = weights[keep_idx]
    kept_median = np.median(kept_weights)
    combo_alloc = {}
    for j, col in enumerate(keep_cols):
        combo_alloc[col] = 10 if kept_weights[j] >= kept_median else 6

    avg_combo_bits = np.mean(list(combo_alloc.values()))
    console.print(f"  Kept {n_keep} features (top 50% by |weight|)")
    console.print(f"  Adaptive bits: top half → 10b, bottom half → 6b  "
                  f"(avg {avg_combo_bits:.1f})")

    # QAT on pruned + adaptive-quantized
    X_train_combo = _quantize_array_adaptive(
        X_train[:, keep_idx], keep_cols, combo_alloc
    )
    model_combo = LogisticRegression(max_iter=500, solver="lbfgs", n_jobs=-1)
    model_combo.fit(X_train_combo, y_train)

    r_combo = run_encrypted_inference(
        model_combo, X_infer[:, keep_idx], y_infer,
        ctx, slot_count, keep_cols, quant_bits=6,
        bit_allocation=combo_alloc, label="COMBINED",
    )
    console.print(f"\n  Combined: acc={r_combo['accuracy']:.4f}  "
                  f"CTs={r_combo['cts']}  {r_combo['enc_MB']:.0f}MB  "
                  f"total={r_combo['total_s']:.1f}s")

    # ══════════════════════════════════════════════════════════════════════════
    #  FINAL COMPARISON
    # ══════════════════════════════════════════════════════════════════════════
    section("7 · Final Comparison")

    # Baseline: 6-bit uniform, all 80 features, standard model
    r_baseline = run_encrypted_inference(
        model_std, X_infer, y_infer,
        ctx, slot_count, all_col_names, quant_bits=6,
        label="baseline-6b",
    )

    # Also 12-bit baseline for reference
    r_12b = run_encrypted_inference(
        model_std, X_infer, y_infer,
        ctx, slot_count, all_col_names, quant_bits=12,
        label="baseline-12b",
    )

    # Best pruning result
    best_prune = min(prune_results, key=lambda r: r["total_s"]
                     if r["accuracy"] >= raw_acc * 0.98 else 999)

    all_runs = [
        ("12-bit baseline (80 feat, std)",   r_12b),
        ("6-bit baseline (80 feat, std)",    r_baseline),
        (f"Pruned {best_prune['keep_pct']}% (6-bit, retrained)", best_prune),
        ("Adaptive bits (80 feat, std)",     r_adapt_std),
        ("Adaptive bits (80 feat, QAT)",     r_adapt_qat),
        ("COMBINED (prune+adapt+QAT)",       r_combo),
    ]

    t = Table(title="Optimization Results", box=box.DOUBLE_EDGE)
    t.add_column("Configuration", style="bold", no_wrap=True)
    t.add_column("Feat", justify="right")
    t.add_column("CTs", justify="right")
    t.add_column("MB", justify="right")
    t.add_column("Encrypt", justify="right")
    t.add_column("Decrypt", justify="right")
    t.add_column("Total", justify="right")
    t.add_column("Speedup\nvs 12b", justify="right")
    t.add_column("Accuracy", justify="right")

    base_total = r_12b["total_s"]
    for name, r in all_runs:
        spd = base_total / max(r["total_s"], 0.001)
        acc = r["accuracy"]
        acc_s = "green" if acc >= 0.99 else ("yellow" if acc >= 0.95 else "red")

        t.add_row(
            name,
            str(r["features"]),
            str(r["cts"]),
            f"{r['enc_MB']:.0f}",
            f"{r['encrypt_s']:.1f}s",
            f"{r['decrypt_s']:.2f}s",
            f"{r['total_s']:.1f}s",
            f"{spd:.2f}x",
            f"[{acc_s}]{acc:.4f}[/{acc_s}]",
        )
    console.print(t)

    # QAT improvement table
    console.print()
    qt = Table(title="QAT Accuracy Recovery", box=box.SIMPLE_HEAD)
    qt.add_column("Bits", style="bold", justify="center")
    qt.add_column("Standard Model", justify="right")
    qt.add_column("QAT Model", justify="right")
    qt.add_column("Delta", justify="right")
    qt.add_column("Recovery")
    for q in qat_results:
        delta = q["delta"]
        if delta > 0.005:
            vrd = f"[green]+{delta:.4f} RECOVERED[/green]"
        elif delta > 0:
            vrd = f"[yellow]+{delta:.4f} slight[/yellow]"
        else:
            vrd = f"[dim]{delta:+.4f}[/dim]"
        qt.add_row(str(q["bits"]), str(q["std_acc"]), str(q["qat_acc"]),
                    f"{delta:+.4f}", vrd)
    console.print(qt)

    # ── Summary ───────────────────────────────────────────────────────────────
    combo_speedup = base_total / max(r_combo["total_s"], 0.001)
    combo_size_pct = r_combo["enc_MB"] / max(r_12b["enc_MB"], 0.001)

    console.print(Panel.fit(
        f"[bold green]Combined optimization: "
        f"{combo_speedup:.1f}x faster than 12-bit baseline[/bold green]\n"
        f"[dim]"
        f"Features: {N_FEATURES} → {r_combo['features']} (pruned)\n"
        f"CTs: {r_12b['cts']} → {r_combo['cts']}\n"
        f"Size: {r_12b['enc_MB']:.0f} MB → {r_combo['enc_MB']:.0f} MB "
        f"({combo_size_pct:.0%})\n"
        f"Time: {r_12b['total_s']:.1f}s → {r_combo['total_s']:.1f}s\n"
        f"Accuracy: {r_combo['accuracy']:.4f} (raw {raw_acc:.4f})"
        f"[/dim]",
        border_style="green",
    ))

    # Extrapolate to full 8M dataset
    console.print()
    section("8 · Extrapolation to Full 8M Row Dataset (32 batches)")

    ext = Table(title="Projected Full-Dataset Performance", box=box.SIMPLE_HEAD)
    ext.add_column("Config", style="bold")
    ext.add_column("Batch Time", justify="right")
    ext.add_column("Total Time", justify="right")
    ext.add_column("Total Size", justify="right")
    ext.add_column("Accuracy", justify="right")

    for name, r in all_runs:
        total = r["total_s"] * 32
        size_gb = r["enc_MB"] * 32 / 1000
        ext.add_row(
            name.split("(")[0].strip(),
            f"{r['total_s']:.1f}s",
            f"{total:.0f}s ({total/60:.1f}m)",
            f"{size_gb:.1f} GB",
            str(r["accuracy"]),
        )
    console.print(ext)


# ── Quantization helpers ──────────────────────────────────────────────────────

def _quantize_array(X: np.ndarray, bits: int) -> np.ndarray:
    """Quantize each column to `bits` levels, matching CompressedCKKSStore logic."""
    max_level = (1 << bits) - 1
    col_min = X.min(axis=0)
    col_max = X.max(axis=0)
    col_range = col_max - col_min
    col_range[col_range < 1e-12] = 1.0

    normalized = (X - col_min) / col_range
    quantized = np.clip(np.round(normalized * max_level), 0, max_level)
    return col_min + (quantized / max_level) * col_range


def _quantize_array_adaptive(X: np.ndarray, col_names: list[str],
                              bit_alloc: dict[str, int]) -> np.ndarray:
    """Quantize each column with its own bit count from bit_alloc."""
    result = np.empty_like(X)
    for c, col in enumerate(col_names):
        bits = bit_alloc.get(col, 6)
        max_level = (1 << bits) - 1
        cmin = X[:, c].min()
        cmax = X[:, c].max()
        crange = cmax - cmin
        if crange < 1e-12:
            result[:, c] = cmin
        else:
            normalized = (X[:, c] - cmin) / crange
            quantized = np.clip(np.round(normalized * max_level), 0, max_level)
            result[:, c] = cmin + (quantized / max_level) * crange
    return result


if __name__ == "__main__":
    main()
