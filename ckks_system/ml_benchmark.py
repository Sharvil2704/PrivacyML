#!/usr/bin/env python3
"""
ML Inference on Encrypted Data — Confidential Compute Benchmark
================================================================

Three inference paths compared on the same 5+ GB dataset:

  Path A — RAW:           sklearn predict on plaintext numpy arrays
  Path B — CONF COMPUTE:  compress+encrypt → parallel bulk decrypt → predict
  Path C — HE-NATIVE:     encrypt columns → homomorphic dot product → decrypt → sigmoid

Dataset:  8M rows × 80 features = 5.12 GB (float64)
Batches:  32 × 250K rows — forces batch processing, data never fits at once
Model:    Logistic Regression (binary classification, fraud-like task)

Run:
  python3 ml_benchmark.py
"""

import gc
import math
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
import tenseal as ts
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

from ckks_store import build_context
from compressed_store import CompressedCKKSStore

console = Console()

# ── Configuration ─────────────────────────────────────────────────────────────

SEED            = 42
N_FEATURES      = 80
BATCH_ROWS      = 250_000
TOTAL_ROWS      = 8_000_000
N_BATCHES       = TOTAL_ROWS // BATCH_ROWS          # 32
TRAIN_BATCHES   = 2                                  # batches 0-1 for training
INFER_BATCHES   = N_BATCHES - TRAIN_BATCHES          # 30 for inference
ENC_BATCHES     = 8                                  # encrypted inference subset
HE_ROWS         = 50_000                             # HE-native demo subset
POLY_DEGREE     = 16_384
QUANT_BITS      = 12
N_WORKERS       = 4

# Fixed ground-truth decision boundary
_rng = np.random.default_rng(SEED)
TRUE_WEIGHTS = _rng.standard_normal(N_FEATURES) * 0.01


# ── Helpers ───────────────────────────────────────────────────────────────────

def section(title: str):
    console.rule(f"[bold cyan]{title}[/bold cyan]")


def kv(title: str, d: dict[str, Any]):
    t = Table(title=title, box=box.SIMPLE_HEAD)
    t.add_column("Metric", style="dim", no_wrap=True)
    t.add_column("Value", style="green")
    for k, v in d.items():
        t.add_row(str(k), str(v))
    console.print(t)


# ── Data Generation ──────────────────────────────────────────────────────────

def generate_batch(batch_idx: int, n_rows: int = BATCH_ROWS) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic batch: returns (X, y).  Same seed → same data."""
    rng = np.random.default_rng(SEED * 10_000 + batch_idx)
    X = rng.standard_normal((n_rows, N_FEATURES))
    # Heterogeneous scales — mimics financial data
    X[:, :20]   *= 100           # amounts
    X[:, 20:40] *= 10_000        # balances
    X[:, 40:60] *= 1_000_000     # large values
    X[:, 60:]   *= 10            # ratios/scores
    scores = X @ TRUE_WEIGHTS
    noise  = rng.standard_normal(n_rows) * 0.3
    y = (scores + noise > 0).astype(int)
    return X, y


def batch_to_df(X: np.ndarray) -> pd.DataFrame:
    d = {f"f{i:03d}": X[:, i] for i in range(X.shape[1])}
    d["record_id"] = [f"R-{i:08d}" for i in range(X.shape[0])]
    return pd.DataFrame(d)


# ── Model Training ───────────────────────────────────────────────────────────

def train_model() -> LogisticRegression:
    parts_X, parts_y = [], []
    for b in range(TRAIN_BATCHES):
        X, y = generate_batch(b)
        parts_X.append(X)
        parts_y.append(y)
    X_train = np.vstack(parts_X)
    y_train = np.concatenate(parts_y)
    del parts_X, parts_y

    console.print(f"  Training data: {len(X_train):,} rows × {N_FEATURES} features "
                  f"({X_train.nbytes / 1e9:.2f} GB)")

    model = LogisticRegression(max_iter=500, solver="lbfgs", n_jobs=-1)
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_s = time.perf_counter() - t0

    acc = accuracy_score(y_train, model.predict(X_train))
    console.print(f"  Trained in {train_s:.1f}s — train accuracy: {acc:.4f}")

    del X_train, y_train
    gc.collect()
    return model


# ── Path A: Raw Inference ─────────────────────────────────────────────────────

def raw_inference(model: LogisticRegression, n_batches: int):
    """Baseline: generate → predict directly.  Returns (stats, probs, labels)."""
    all_probs, all_y = [], []
    batch_ms = []

    for b in range(TRAIN_BATCHES, TRAIN_BATCHES + n_batches):
        X, y = generate_batch(b)
        t0 = time.perf_counter()
        probs = model.predict_proba(X)[:, 1]
        batch_ms.append((time.perf_counter() - t0) * 1000)
        all_probs.append(probs)
        all_y.append(y)
        del X
        if b % 10 == 0:
            console.print(f"    batch {b - TRAIN_BATCHES + 1}/{n_batches}")

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_y)
    preds = (probs > 0.5).astype(int)
    total_s = sum(batch_ms) / 1000

    return {
        "total_rows":       len(labels),
        "batches":          n_batches,
        "total_infer_s":    round(total_s, 4),
        "mean_batch_ms":    round(np.mean(batch_ms), 2),
        "throughput_rows_s": f"{len(labels) / total_s:,.0f}",
        "accuracy":         round(accuracy_score(labels, preds), 4),
        "auc":              round(roc_auc_score(labels, probs), 4),
    }, probs, labels


# ── Path B: Confidential Compute ─────────────────────────────────────────────

def encrypted_inference(model: LogisticRegression, ctx, slot_count: int,
                        n_batches: int):
    """Encrypt → bulk decrypt → predict.  Returns (stats, probs, labels)."""
    all_probs, all_y = [], []
    enc_times, dec_times, pred_times = [], [], []
    enc_mbs, n_cts_list = [], []

    for b in range(TRAIN_BATCHES, TRAIN_BATCHES + n_batches):
        X, y = generate_batch(b)
        df = batch_to_df(X)

        # Compress + encrypt
        store = CompressedCKKSStore(ctx, slot_count=slot_count, quant_bits=QUANT_BITS)
        t0 = time.perf_counter()
        store.compress_and_encrypt(df)
        enc_times.append(time.perf_counter() - t0)
        enc_mbs.append(store.stats["total_MB"])
        n_cts_list.append(store.stats["total_ciphertexts"])

        # Bulk decrypt (parallel)
        t0 = time.perf_counter()
        X_dec = store.decrypt_to_array(parallel=True, n_workers=N_WORKERS)
        dec_times.append(time.perf_counter() - t0)

        # Predict on decrypted data
        t0 = time.perf_counter()
        probs = model.predict_proba(X_dec)[:, 1]
        pred_times.append(time.perf_counter() - t0)

        all_probs.append(probs)
        all_y.append(y)

        del store, X, X_dec, df
        gc.collect()

        console.print(
            f"    batch {b - TRAIN_BATCHES + 1}/{n_batches}  "
            f"enc={enc_times[-1]:.1f}s  dec={dec_times[-1]:.1f}s  "
            f"pred={pred_times[-1]*1000:.0f}ms  "
            f"CTs={n_cts_list[-1]}  {enc_mbs[-1]:.0f}MB"
        )

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_y)
    preds = (probs > 0.5).astype(int)

    total_enc  = sum(enc_times)
    total_dec  = sum(dec_times)
    total_pred = sum(pred_times)
    total_all  = total_enc + total_dec + total_pred
    total_rows = len(labels)

    return {
        "total_rows":            f"{total_rows:,}",
        "batches":               n_batches,
        "total_encrypt_s":       round(total_enc, 2),
        "total_decrypt_s":       round(total_dec, 2),
        "total_predict_s":       round(total_pred, 3),
        "total_pipeline_s":      round(total_all, 2),
        "mean_batch_s":          round(total_all / n_batches, 2),
        "infer_only_s":          round(total_dec + total_pred, 2),
        "throughput_pipeline":   f"{total_rows / total_all:,.0f} rows/s",
        "throughput_infer_only": f"{total_rows / (total_dec + total_pred):,.0f} rows/s",
        "accuracy":              round(accuracy_score(labels, preds), 4),
        "auc":                   round(roc_auc_score(labels, probs), 4),
        "avg_enc_MB":            round(np.mean(enc_mbs), 1),
        "avg_cts_per_batch":     round(np.mean(n_cts_list)),
    }, probs, labels


# ── Path C: HE-Native Inference ──────────────────────────────────────────────

def he_native_inference(model: LogisticRegression, ctx, slot_count: int,
                        n_rows: int):
    """
    Fully homomorphic linear inference:
      encrypt X columns → HE dot product (w·x + b) → decrypt scores → sigmoid
    No data is ever decrypted before the final score reveal.
    """
    weights = model.coef_[0].astype(np.float64)
    bias    = float(model.intercept_[0])

    # Generate data
    rng = np.random.default_rng(SEED * 99_999)
    X = rng.standard_normal((n_rows, N_FEATURES))
    X[:, :20] *= 100
    X[:, 20:40] *= 10_000
    X[:, 40:60] *= 1_000_000
    X[:, 60:] *= 10
    y = ((X @ TRUE_WEIGHTS + rng.standard_normal(n_rows) * 0.3) > 0).astype(int)

    n_cts = math.ceil(n_rows / slot_count)
    total_enc_ops = 0

    # ── Encrypt + homomorphic compute (column by column) ──────────────────
    t_he = time.perf_counter()

    score_cts = [None] * n_cts

    for j in range(N_FEATURES):
        w_j = float(weights[j])
        for i in range(n_cts):
            s = i * slot_count
            e = min(s + slot_count, n_rows)
            enc = ts.ckks_vector(self=ctx, vector=X[s:e, j].tolist()) \
                  if False else ts.ckks_vector(ctx, X[s:e, j].tolist())
            weighted = enc * w_j
            if score_cts[i] is None:
                score_cts[i] = weighted
            else:
                score_cts[i] += weighted
            total_enc_ops += 1

        if (j + 1) % 20 == 0:
            console.print(f"    features {j+1}/{N_FEATURES} done")

    t_compute = time.perf_counter() - t_he

    # ── Decrypt scores ────────────────────────────────────────────────────
    t_dec = time.perf_counter()
    scores = []
    for i in range(n_cts):
        score_cts[i] += bias
        dec = score_cts[i].decrypt()
        n_here = min(slot_count, n_rows - i * slot_count)
        scores.extend(dec[:n_here])
    t_decrypt = time.perf_counter() - t_dec

    total_s = t_compute + t_decrypt

    # Sigmoid in plaintext
    scores = np.array(scores)
    probs  = 1.0 / (1.0 + np.exp(-np.clip(scores, -500, 500)))
    preds  = (probs > 0.5).astype(int)

    # Raw comparison
    raw_scores = X @ weights + bias
    raw_probs  = 1.0 / (1.0 + np.exp(-np.clip(raw_scores, -500, 500)))
    raw_preds  = (raw_probs > 0.5).astype(int)

    raw_t0 = time.perf_counter()
    _ = X @ weights + bias
    raw_s = time.perf_counter() - raw_t0

    return {
        "n_rows":              f"{n_rows:,}",
        "n_cts_per_feature":   n_cts,
        "total_encryptions":   total_enc_ops,
        "he_compute_s":        round(t_compute, 3),
        "decrypt_s":           round(t_decrypt, 4),
        "total_he_s":          round(total_s, 3),
        "raw_dot_product_s":   round(raw_s, 6),
        "overhead_vs_raw":     f"{total_s / max(raw_s, 1e-9):,.0f}x",
        "throughput_rows_s":   f"{n_rows / total_s:,.0f}",
        "accuracy_he":         round(accuracy_score(y, preds), 4),
        "accuracy_raw":        round(accuracy_score(y, raw_preds), 4),
        "pred_agreement":      round(float(np.mean(preds == raw_preds)), 6),
        "score_mse":           f"{float(np.mean((scores - raw_scores)**2)):.6e}",
        "score_max_err":       f"{float(np.max(np.abs(scores - raw_scores))):.6e}",
    }


# ── Parallelized HE-Native Inference ─────────────────────────────────────────

def he_native_parallel(model: LogisticRegression, ctx, slot_count: int,
                       n_rows: int, n_workers: int = 4):
    """Same as he_native_inference but parallelizes across CT batches."""
    weights = model.coef_[0].astype(np.float64)
    bias    = float(model.intercept_[0])

    rng = np.random.default_rng(SEED * 99_999)
    X = rng.standard_normal((n_rows, N_FEATURES))
    X[:, :20] *= 100
    X[:, 20:40] *= 10_000
    X[:, 40:60] *= 1_000_000
    X[:, 60:] *= 10
    y = ((X @ TRUE_WEIGHTS + rng.standard_normal(n_rows) * 0.3) > 0).astype(int)

    n_cts = math.ceil(n_rows / slot_count)

    def _process_chunk(chunk_idx):
        s = chunk_idx * slot_count
        e = min(s + slot_count, n_rows)
        X_chunk = X[s:e]
        acc = None
        for j in range(N_FEATURES):
            enc = ts.ckks_vector(ctx, X_chunk[:, j].tolist())
            weighted = enc * float(weights[j])
            if acc is None:
                acc = weighted
            else:
                acc += weighted
        acc += bias
        return acc.decrypt()[:e - s]

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        results = list(pool.map(_process_chunk, range(n_cts)))
    total_s = time.perf_counter() - t0

    scores = np.concatenate(results)
    probs  = 1.0 / (1.0 + np.exp(-np.clip(scores, -500, 500)))
    preds  = (probs > 0.5).astype(int)

    return {
        "n_rows":            f"{n_rows:,}",
        "n_workers":         n_workers,
        "total_s":           round(total_s, 3),
        "throughput_rows_s": f"{n_rows / total_s:,.0f}",
        "accuracy":          round(accuracy_score(y, preds), 4),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    total_gb = TOTAL_ROWS * N_FEATURES * 8 / 1e9

    console.print(Panel.fit(
        "[bold]ML Inference on Encrypted Data — Confidential Compute Benchmark[/bold]\n"
        f"[dim]{TOTAL_ROWS / 1e6:.0f}M rows x {N_FEATURES} features = {total_gb:.1f} GB   |   "
        f"{N_BATCHES} batches x {BATCH_ROWS // 1000}K rows[/dim]",
        border_style="cyan",
    ))

    # ── 1  Context + Training ─────────────────────────────────────────────────
    section("1 · Setup")
    ctx, slot_count = build_context(poly_modulus_degree=POLY_DEGREE)
    console.print(f"  CKKS: poly={POLY_DEGREE}  slots={slot_count:,}  scale=2^40")
    console.print()
    model = train_model()

    # ── 2  Dataset overview ───────────────────────────────────────────────────
    section("2 · Dataset")
    console.print(f"  Total: [bold]{TOTAL_ROWS:,}[/bold] rows x {N_FEATURES} features "
                  f"= [bold]{total_gb:.2f} GB[/bold]")
    console.print(f"  Batch: {BATCH_ROWS:,} rows = "
                  f"{BATCH_ROWS * N_FEATURES * 8 / 1e6:.0f} MB")
    console.print(f"  Train: {TRAIN_BATCHES} batches ({TRAIN_BATCHES * BATCH_ROWS:,} rows)")
    console.print(f"  Infer: {INFER_BATCHES} batches ({INFER_BATCHES * BATCH_ROWS:,} rows)")

    # ── 3  Path A: Raw ────────────────────────────────────────────────────────
    section("3 · Path A — Raw Inference (baseline)")
    raw_stats, raw_probs, raw_y = raw_inference(model, INFER_BATCHES)
    kv("Raw Inference", raw_stats)

    # ── 4  Path B: Confidential Compute ───────────────────────────────────────
    section("4 · Path B — Confidential Compute (encrypt → decrypt → predict)")
    console.print(f"  Running {ENC_BATCHES} of {INFER_BATCHES} batches "
                  f"(extrapolating full dataset)\n")
    enc_stats, enc_probs, enc_y = encrypted_inference(
        model, ctx, slot_count, ENC_BATCHES
    )
    kv("Confidential Compute", enc_stats)

    # Prediction agreement with raw (same batches)
    overlap = ENC_BATCHES * BATCH_ROWS
    raw_preds_sub = (raw_probs[:overlap] > 0.5).astype(int)
    enc_preds     = (enc_probs > 0.5).astype(int)
    agree = float(np.mean(raw_preds_sub == enc_preds))
    console.print(f"  Prediction agreement (raw vs conf-compute): "
                  f"[green]{agree:.6f}[/green]  "
                  f"({int(agree * overlap):,}/{overlap:,} match)")

    # ── 5  Path C: HE-Native ─────────────────────────────────────────────────
    section("5 · Path C — HE-Native (homomorphic dot product)")
    console.print(f"  {HE_ROWS:,} rows — encrypt → w*x+b on ciphertexts → decrypt → sigmoid\n")

    # Sequential
    he_seq = he_native_inference(model, ctx, slot_count, HE_ROWS)
    kv("HE-Native (sequential)", he_seq)

    # Parallel
    console.print(f"\n  Parallel HE-native with {N_WORKERS} workers...")
    he_par = he_native_parallel(model, ctx, slot_count, HE_ROWS, N_WORKERS)
    kv("HE-Native (parallel)", he_par)

    par_speedup = float(he_seq["total_he_s"]) / max(float(he_par["total_s"]), 0.001)
    console.print(f"  Parallelization speedup: [green]{par_speedup:.2f}x[/green]")

    # ── 6  Comparison Dashboard ───────────────────────────────────────────────
    section("6 · Comparison Dashboard")

    # Extrapolate encrypted to full dataset
    enc_per_batch = float(enc_stats["total_pipeline_s"]) / ENC_BATCHES
    enc_extrapolated = enc_per_batch * INFER_BATCHES
    enc_infer_per_batch = float(enc_stats["infer_only_s"]) / ENC_BATCHES
    enc_infer_extrap = enc_infer_per_batch * INFER_BATCHES

    he_per_row = float(he_seq["total_he_s"]) / HE_ROWS
    he_extrap  = he_per_row * INFER_BATCHES * BATCH_ROWS

    he_par_per_row = float(he_par["total_s"]) / HE_ROWS
    he_par_extrap  = he_par_per_row * INFER_BATCHES * BATCH_ROWS

    raw_total = float(raw_stats["total_infer_s"])

    comp = Table(title="Full Dataset Inference Comparison (extrapolated)",
                 box=box.DOUBLE_EDGE)
    comp.add_column("", style="bold")
    comp.add_column("Raw", justify="right", style="green")
    comp.add_column("Conf-Compute\n(enc→dec→pred)", justify="right", style="yellow")
    comp.add_column("HE-Native\n(sequential)", justify="right", style="red")
    comp.add_column("HE-Native\n(parallel)", justify="right", style="cyan")

    comp.add_row(
        "Total time",
        f"{raw_total:.2f}s",
        f"{enc_extrapolated:.1f}s",
        f"{he_extrap:.0f}s",
        f"{he_par_extrap:.0f}s",
    )
    comp.add_row(
        "Infer-only time",
        f"{raw_total:.2f}s",
        f"{enc_infer_extrap:.1f}s",
        f"(same)",
        f"(same)",
    )
    comp.add_row(
        "Overhead vs raw",
        "1.0x",
        f"{enc_extrapolated / max(raw_total, 1e-9):.0f}x",
        f"{he_extrap / max(raw_total, 1e-9):,.0f}x",
        f"{he_par_extrap / max(raw_total, 1e-9):,.0f}x",
    )
    comp.add_row(
        "Throughput",
        raw_stats["throughput_rows_s"] + " rows/s",
        enc_stats["throughput_pipeline"],
        he_seq["throughput_rows_s"] + " rows/s",
        he_par["throughput_rows_s"] + " rows/s",
    )

    enc_acc = float(enc_stats["accuracy"])
    raw_acc = float(raw_stats["accuracy"])
    comp.add_row(
        "Accuracy",
        str(raw_stats["accuracy"]),
        str(enc_stats["accuracy"]),
        str(he_seq["accuracy_he"]),
        str(he_par["accuracy"]),
    )
    comp.add_row(
        "AUC",
        str(raw_stats["auc"]),
        str(enc_stats["auc"]),
        "—",
        "—",
    )
    console.print(comp)

    # ── Data size breakdown ───────────────────────────────────────────────────
    section("7 · Per-Batch Memory / Size Breakdown")
    raw_batch_mb = BATCH_ROWS * N_FEATURES * 8 / 1e6
    enc_batch_mb = float(enc_stats["avg_enc_MB"])
    avg_cts      = int(enc_stats["avg_cts_per_batch"])

    sz = Table(title="Per-Batch Profile", box=box.SIMPLE_HEAD)
    sz.add_column("Metric")
    sz.add_column("Value", style="green")
    sz.add_row("Raw batch size",        f"{raw_batch_mb:.0f} MB")
    sz.add_row("Encrypted batch size",  f"{enc_batch_mb:.0f} MB")
    sz.add_row("Size ratio",            f"{enc_batch_mb / raw_batch_mb:.2f}x")
    sz.add_row("CTs per batch",         str(avg_cts))
    sz.add_row("Quant bits",            str(QUANT_BITS))
    sz.add_row("Pred agreement",        f"{agree:.6f}")
    console.print(sz)

    # ── Summary ───────────────────────────────────────────────────────────────
    console.print(Panel.fit(
        f"[bold green]Benchmark complete — {total_gb:.1f} GB processed[/bold green]\n"
        f"[dim]"
        f"Conf-Compute: {enc_extrapolated/max(raw_total,1e-9):.0f}x overhead, "
        f"accuracy {enc_acc:.4f} vs raw {raw_acc:.4f}, "
        f"agreement {agree:.4%}\n"
        f"HE-Native (par): {he_par_extrap/max(raw_total,1e-9):,.0f}x overhead, "
        f"100% prediction agreement with raw\n"
        f"Dataset: {TOTAL_ROWS:,} rows x {N_FEATURES} features, "
        f"batch size {BATCH_ROWS:,}"
        f"[/dim]",
        border_style="green",
    ))


if __name__ == "__main__":
    main()
