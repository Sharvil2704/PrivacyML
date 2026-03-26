#!/usr/bin/env python3
"""
Quantization Sweep — Aggressive Compression + Stochastic Dithering
====================================================================

Sweeps quantization from 2-bit to 16-bit on one 250K-row batch.
For each level, compares:
  - Deterministic dequantization (bin center)
  - Stochastic dithering (uniform sample within bin)

Shows: CTs, encrypted MB, encrypt/decrypt time, accuracy, agreement,
       speedup vs 12-bit baseline, and per-column error bounds.

Run:
  python3 quant_sweep.py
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
N_ROWS     = 250_000          # one full batch
POLY_DEG   = 16_384
QUANT_LEVELS = [2, 3, 4, 6, 8, 10, 12, 16]
N_DITHER_RUNS = 5             # average stochastic over multiple seeds


# ── Data Generation (identical to ml_benchmark) ──────────────────────────────

_rng = np.random.default_rng(SEED)
TRUE_W = _rng.standard_normal(N_FEATURES) * 0.01


def make_data(n_rows: int = N_ROWS, batch_idx: int = 99):
    rng = np.random.default_rng(SEED * 10_000 + batch_idx)
    X = rng.standard_normal((n_rows, N_FEATURES))
    X[:, :20]   *= 100
    X[:, 20:40] *= 10_000
    X[:, 40:60] *= 1_000_000
    X[:, 60:]   *= 10
    y = ((X @ TRUE_W + rng.standard_normal(n_rows) * 0.3) > 0).astype(int)
    return X, y


def to_df(X):
    d = {f"f{i:03d}": X[:, i] for i in range(X.shape[1])}
    d["record_id"] = [f"R-{i:08d}" for i in range(X.shape[0])]
    return pd.DataFrame(d)


# ── Helpers ───────────────────────────────────────────────────────────────────

def section(t):
    console.rule(f"[bold cyan]{t}[/bold cyan]")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    console.print(Panel.fit(
        "[bold]Quantization Sweep — Aggressive Compression + Stochastic Dithering[/bold]\n"
        f"[dim]{N_ROWS:,} rows × {N_FEATURES} features  |  "
        f"quant bits: {QUANT_LEVELS}[/dim]",
        border_style="cyan",
    ))

    # ── Setup ─────────────────────────────────────────────────────────────────
    section("1 · Setup")
    ctx, slot_count = build_context(poly_modulus_degree=POLY_DEG)
    console.print(f"  CKKS slots={slot_count:,}")

    # Train model on separate data
    X_train, y_train = make_data(batch_idx=0)
    model = LogisticRegression(max_iter=500, solver="lbfgs", n_jobs=-1)
    model.fit(X_train, y_train)
    console.print(f"  Model trained — train acc: {accuracy_score(y_train, model.predict(X_train)):.4f}")
    del X_train, y_train
    gc.collect()

    # Generate inference batch
    X, y = make_data(batch_idx=99)
    df = to_df(X)

    # Raw baseline
    raw_probs = model.predict_proba(X)[:, 1]
    raw_preds = (raw_probs > 0.5).astype(int)
    raw_acc   = accuracy_score(y, raw_preds)
    raw_auc   = roc_auc_score(y, raw_probs)
    console.print(f"  Raw baseline — accuracy: {raw_acc:.4f}  AUC: {raw_auc:.4f}")

    # ── Error bound analysis ──────────────────────────────────────────────────
    section("2 · Quantization Error Bounds (per-column worst case)")

    col_ranges = X.max(axis=0) - X.min(axis=0)
    eb_table = Table(title="Max quantization error per feature group", box=box.SIMPLE_HEAD)
    eb_table.add_column("Feature group")
    eb_table.add_column("Col range (typ)")
    for q in QUANT_LEVELS:
        eb_table.add_column(f"{q}-bit", justify="right")

    groups = [
        ("f000-f019 (×100)",    col_ranges[:20].mean()),
        ("f020-f039 (×10K)",    col_ranges[20:40].mean()),
        ("f040-f059 (×1M)",     col_ranges[40:60].mean()),
        ("f060-f079 (×10)",     col_ranges[60:].mean()),
    ]
    for gname, avg_range in groups:
        row = [gname, f"{avg_range:,.0f}"]
        for q in QUANT_LEVELS:
            err = avg_range / ((1 << q) - 1)
            row.append(f"{err:,.1f}")
        eb_table.add_row(*row)
    console.print(eb_table)

    # ── Sweep ─────────────────────────────────────────────────────────────────
    section("3 · Quantization Sweep")

    results = []

    for qb in QUANT_LEVELS:
        console.print(f"\n  [bold]── {qb}-bit quantization ──[/bold]")

        # Compress + encrypt
        store = CompressedCKKSStore(ctx, slot_count=slot_count, quant_bits=qb)
        t0 = time.perf_counter()
        store.compress_and_encrypt(df)
        enc_s = time.perf_counter() - t0
        st = store.stats

        console.print(f"    CTs: {st['total_ciphertexts']}  "
                      f"size: {st['total_MB']:.0f} MB  "
                      f"encrypt: {enc_s:.2f}s  "
                      f"packs/row: {st['packs_per_row']}")

        # ── Deterministic decrypt ─────────────────────────────────────────
        t0 = time.perf_counter()
        X_det = store.decrypt_to_array(parallel=True, stochastic=False)
        dec_det_s = time.perf_counter() - t0

        det_probs = model.predict_proba(X_det)[:, 1]
        det_preds = (det_probs > 0.5).astype(int)
        det_acc = accuracy_score(y, det_preds)
        det_auc = roc_auc_score(y, det_probs)
        det_agree = float(np.mean(det_preds == raw_preds))

        # Feature reconstruction error
        feat_mse = float(np.mean((X_det - X) ** 2))
        feat_max = float(np.max(np.abs(X_det - X)))

        console.print(f"    Deterministic — acc: {det_acc:.4f}  "
                      f"AUC: {det_auc:.4f}  "
                      f"agree: {det_agree:.4f}  "
                      f"feat_MSE: {feat_mse:.2e}")

        # ── Stochastic dithered decrypt (average over N_DITHER_RUNS) ──────
        dith_accs, dith_aucs, dith_agrees = [], [], []
        t_dith_total = 0.0

        for run in range(N_DITHER_RUNS):
            t0 = time.perf_counter()
            X_dith = store.decrypt_to_array(
                parallel=True, stochastic=True, rng_seed=SEED + run
            )
            t_dith_total += time.perf_counter() - t0

            dp = model.predict_proba(X_dith)[:, 1]
            dpreds = (dp > 0.5).astype(int)
            dith_accs.append(accuracy_score(y, dpreds))
            dith_aucs.append(roc_auc_score(y, dp))
            dith_agrees.append(float(np.mean(dpreds == raw_preds)))

        dith_acc   = np.mean(dith_accs)
        dith_auc   = np.mean(dith_aucs)
        dith_agree = np.mean(dith_agrees)
        dith_std   = np.std(dith_accs)
        dec_dith_s = t_dith_total / N_DITHER_RUNS

        console.print(f"    Stochastic   — acc: {dith_acc:.4f} ±{dith_std:.4f}  "
                      f"AUC: {dith_auc:.4f}  "
                      f"agree: {dith_agree:.4f}")

        total_det  = enc_s + dec_det_s
        total_dith = enc_s + dec_dith_s

        results.append({
            "bits":          qb,
            "cts":           st["total_ciphertexts"],
            "enc_MB":        st["total_MB"],
            "packs_per_row": st["packs_per_row"],
            "encrypt_s":     round(enc_s, 2),
            "dec_det_s":     round(dec_det_s, 2),
            "dec_dith_s":    round(dec_dith_s, 2),
            "total_det_s":   round(total_det, 2),
            "total_dith_s":  round(total_dith, 2),
            "det_acc":       round(det_acc, 4),
            "det_auc":       round(det_auc, 4),
            "det_agree":     round(det_agree, 4),
            "dith_acc":      round(float(dith_acc), 4),
            "dith_auc":      round(float(dith_auc), 4),
            "dith_agree":    round(float(dith_agree), 4),
            "dith_std":      round(float(dith_std), 5),
            "feat_mse":      feat_mse,
            "feat_max_err":  feat_max,
        })

        del store, X_det
        gc.collect()

    # ── Results table ─────────────────────────────────────────────────────────
    section("4 · Results Summary")

    # Use 12-bit as baseline for speedup
    base = next(r for r in results if r["bits"] == 12)

    t = Table(title=f"Quantization Sweep — {N_ROWS:,} rows × {N_FEATURES} features",
              box=box.DOUBLE_EDGE)
    t.add_column("Bits", justify="center", style="bold")
    t.add_column("CTs", justify="right")
    t.add_column("MB", justify="right")
    t.add_column("Enc (s)", justify="right")
    t.add_column("Dec (s)", justify="right")
    t.add_column("Total (s)", justify="right")
    t.add_column("Speedup\nvs 12b", justify="right")
    t.add_column("Acc\n(determ)", justify="right")
    t.add_column("Acc\n(dither)", justify="right")
    t.add_column("Agree\n(determ)", justify="right")
    t.add_column("Agree\n(dither)", justify="right")
    t.add_column("Feat\nMSE", justify="right")

    for r in results:
        speedup = base["total_det_s"] / max(r["total_det_s"], 0.01)
        is_base = r["bits"] == 12

        acc_style = "green" if r["det_acc"] >= 0.99 else (
            "yellow" if r["det_acc"] >= 0.95 else "red"
        )
        dith_style = "green" if r["dith_acc"] >= 0.99 else (
            "yellow" if r["dith_acc"] >= 0.95 else "red"
        )

        t.add_row(
            f"[bold]{r['bits']}[/bold]" if is_base else str(r["bits"]),
            str(r["cts"]),
            f"{r['enc_MB']:.0f}",
            f"{r['encrypt_s']:.1f}",
            f"{r['dec_det_s']:.2f}",
            f"{r['total_det_s']:.1f}",
            f"{speedup:.2f}x",
            f"[{acc_style}]{r['det_acc']:.4f}[/{acc_style}]",
            f"[{dith_style}]{r['dith_acc']:.4f}[/{dith_style}]",
            f"{r['det_agree']:.4f}",
            f"{r['dith_agree']:.4f}",
            f"{r['feat_mse']:.1e}",
        )

    console.print(t)

    # ── Dither delta table ────────────────────────────────────────────────────
    section("5 · Dithering Impact (stochastic - deterministic)")

    dt = Table(title="Accuracy delta: Stochastic Dither vs Deterministic",
               box=box.SIMPLE_HEAD)
    dt.add_column("Bits", style="bold", justify="center")
    dt.add_column("Det Acc", justify="right")
    dt.add_column("Dith Acc (avg)", justify="right")
    dt.add_column("Delta", justify="right")
    dt.add_column("Dith Std", justify="right")
    dt.add_column("Verdict")

    for r in results:
        delta = r["dith_acc"] - r["det_acc"]
        if delta > 0.001:
            verdict = "[green]DITHER HELPS[/green]"
        elif delta < -0.001:
            verdict = "[red]DITHER HURTS[/red]"
        else:
            verdict = "[dim]~same[/dim]"
        dt.add_row(
            str(r["bits"]),
            f"{r['det_acc']:.4f}",
            f"{r['dith_acc']:.4f}",
            f"{delta:+.4f}",
            f"{r['dith_std']:.5f}",
            verdict,
        )
    console.print(dt)

    # ── Sweet spot analysis ───────────────────────────────────────────────────
    section("6 · Sweet Spot Analysis")

    # Find lowest bits where accuracy >= 99% of raw
    threshold = raw_acc * 0.99
    for r in results:
        best_acc = max(r["det_acc"], r["dith_acc"])
        if best_acc >= threshold:
            sweet = r
            break
    else:
        sweet = results[-1]

    sweet_speedup = base["total_det_s"] / max(sweet["total_det_s"], 0.01)
    sweet_size_ratio = sweet["enc_MB"] / max(base["enc_MB"], 0.01)

    console.print(
        f"  Raw accuracy: [green]{raw_acc:.4f}[/green]  "
        f"(99% threshold: {threshold:.4f})\n"
        f"  Sweet spot: [bold]{sweet['bits']}-bit[/bold] quantization\n"
        f"    Accuracy:     {max(sweet['det_acc'], sweet['dith_acc']):.4f}\n"
        f"    Speedup:      {sweet_speedup:.2f}x vs 12-bit\n"
        f"    Size:         {sweet['enc_MB']:.0f} MB "
        f"({sweet_size_ratio:.1%} of 12-bit)\n"
        f"    CTs:          {sweet['cts']} "
        f"(vs {base['cts']} at 12-bit)"
    )

    # ── Extrapolation to full 8M dataset ──────────────────────────────────────
    section("7 · Extrapolation to 8M Rows (32 batches)")

    ext = Table(title="Full-Dataset Projection", box=box.SIMPLE_HEAD)
    ext.add_column("Bits", style="bold")
    ext.add_column("Total Time", justify="right")
    ext.add_column("Total Size (GB)", justify="right")
    ext.add_column("Accuracy")

    for r in results:
        total_s = r["total_det_s"] * 32
        total_gb = r["enc_MB"] * 32 / 1000
        best = max(r["det_acc"], r["dith_acc"])
        ext.add_row(
            str(r["bits"]),
            f"{total_s:.0f}s ({total_s/60:.1f}m)",
            f"{total_gb:.1f}",
            f"{best:.4f}",
        )
    console.print(ext)

    console.print(Panel.fit(
        f"[bold green]Sweep complete[/bold green]\n"
        f"[dim]Sweet spot: {sweet['bits']}-bit → "
        f"{sweet_speedup:.1f}x faster, {sweet_size_ratio:.0%} size, "
        f"accuracy {max(sweet['det_acc'], sweet['dith_acc']):.4f} "
        f"(raw {raw_acc:.4f})[/dim]",
        border_style="green",
    ))


if __name__ == "__main__":
    main()
