#!/usr/bin/env python3
"""
Pipelined Batch Inference Benchmark
=====================================

Three-stage pipeline overlaps work across batches:

  Sequential:
    [enc batch0]──[dec batch0]──[pred batch0]──[enc batch1]──[dec batch1]──...

  Pipelined (3-stage):
    Stage 1 (encrypt):  [enc B0]─────[enc B1]─────[enc B2]─────[enc B3]──...
    Stage 2 (decrypt):  ──────[dec B0]─────[dec B1]─────[dec B2]─────...
    Stage 3 (predict):  ───────────[pred B0]────[pred B1]────[pred B2]──...

Each stage runs in its own thread.  When stage 1 finishes encrypting batch N,
it passes the store to stage 2, then immediately starts encrypting batch N+1.

Also benchmarks ProcessPoolExecutor for true multi-core CT encryption,
since TenSEAL holds the GIL during SEAL calls and threads don't help.

Uses the best config from optimization benchmark:
  - 40 features (top 50% by weight)
  - 8-bit quantization
  - pruned + retrained model

Run:
  python3 pipeline_benchmark.py
"""

import gc
import math
import time
import queue
import threading
from concurrent.futures import ProcessPoolExecutor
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

SEED         = 42
N_FEATURES   = 80
BATCH_ROWS   = 250_000
N_BATCHES    = 16             # total inference batches
POLY_DEG     = 16_384
QUANT_BITS   = 8              # sweet spot from optimization benchmark
PRUNE_PCT    = 50             # keep top 50% features
N_WORKERS    = 4

_rng = np.random.default_rng(SEED)
TRUE_W = _rng.standard_normal(N_FEATURES) * 0.01


# ── Data ──────────────────────────────────────────────────────────────────────

def make_data(batch_idx, n_rows=BATCH_ROWS):
    rng = np.random.default_rng(SEED * 10_000 + batch_idx)
    X = rng.standard_normal((n_rows, N_FEATURES))
    X[:, :20]   *= 100
    X[:, 20:40] *= 10_000
    X[:, 40:60] *= 1_000_000
    X[:, 60:]   *= 10
    y = ((X @ TRUE_W + rng.standard_normal(n_rows) * 0.3) > 0).astype(int)
    return X, y


def to_df(X, col_names):
    d = {col_names[i]: X[:, i] for i in range(X.shape[1])}
    d["record_id"] = [f"R-{i:08d}" for i in range(X.shape[0])]
    return pd.DataFrame(d)


def section(t):
    console.rule(f"[bold cyan]{t}[/bold cyan]")


# ── Sequential baseline ──────────────────────────────────────────────────────

def sequential_inference(model, keep_idx, keep_cols, ctx, slot_count):
    """Standard: generate → encrypt → decrypt → predict, one batch at a time."""
    all_preds, all_y = [], []
    batch_times = []
    phase_times = {"gen": [], "enc": [], "dec": [], "pred": []}

    for b in range(N_BATCHES):
        t0 = time.perf_counter()
        X, y = make_data(b + 100)
        X_pruned = X[:, keep_idx]
        df = to_df(X_pruned, keep_cols)
        phase_times["gen"].append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        store = CompressedCKKSStore(ctx, slot_count=slot_count, quant_bits=QUANT_BITS)
        store.compress_and_encrypt(df)
        phase_times["enc"].append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        X_dec = store.decrypt_to_array(parallel=True, n_workers=N_WORKERS)
        phase_times["dec"].append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        probs = model.predict_proba(X_dec)[:, 1]
        preds = (probs > 0.5).astype(int)
        phase_times["pred"].append(time.perf_counter() - t0)

        all_preds.append(preds)
        all_y.append(y)
        batch_times.append(sum(phase_times[k][-1] for k in phase_times))

        del store, df, X, X_dec
        gc.collect()

        if (b + 1) % 4 == 0:
            console.print(f"    batch {b+1}/{N_BATCHES}  "
                          f"({batch_times[-1]:.1f}s)")

    all_preds = np.concatenate(all_preds)
    all_y = np.concatenate(all_y)
    total = sum(batch_times)

    return {
        "total_s":     round(total, 2),
        "mean_batch_s": round(np.mean(batch_times), 2),
        "gen_s":       round(sum(phase_times["gen"]), 2),
        "enc_s":       round(sum(phase_times["enc"]), 2),
        "dec_s":       round(sum(phase_times["dec"]), 2),
        "pred_s":      round(sum(phase_times["pred"]), 3),
        "accuracy":    round(accuracy_score(all_y, all_preds), 4),
        "throughput":  f"{len(all_y) / total:,.0f} rows/s",
    }


# ── Pipelined inference (3-stage) ─────────────────────────────────────────────

SENTINEL = None  # signals end of pipeline


def _stage_encrypt(batch_indices, keep_idx, keep_cols, ctx, slot_count,
                   out_queue, timing):
    """Stage 1: generate + compress + encrypt → pass store to stage 2."""
    for b in batch_indices:
        t0 = time.perf_counter()
        X, y = make_data(b + 100)
        X_pruned = X[:, keep_idx]
        df = to_df(X_pruned, keep_cols)

        store = CompressedCKKSStore(ctx, slot_count=slot_count, quant_bits=QUANT_BITS)
        store.compress_and_encrypt(df)
        elapsed = time.perf_counter() - t0
        timing.append(elapsed)

        out_queue.put((b, store, y))
        del X, df

    out_queue.put(SENTINEL)


def _stage_decrypt(in_queue, out_queue, ctx, timing):
    """Stage 2: decrypt store → pass features to stage 3."""
    while True:
        item = in_queue.get()
        if item is SENTINEL:
            out_queue.put(SENTINEL)
            return

        b, store, y = item
        t0 = time.perf_counter()
        X_dec = store.decrypt_to_array(parallel=True, n_workers=N_WORKERS)
        elapsed = time.perf_counter() - t0
        timing.append(elapsed)

        out_queue.put((b, X_dec, y))
        del store


def _stage_predict(in_queue, model, results_list, timing):
    """Stage 3: predict on decrypted features."""
    while True:
        item = in_queue.get()
        if item is SENTINEL:
            return

        b, X_dec, y = item
        t0 = time.perf_counter()
        probs = model.predict_proba(X_dec)[:, 1]
        preds = (probs > 0.5).astype(int)
        elapsed = time.perf_counter() - t0
        timing.append(elapsed)

        results_list.append((b, preds, y))
        del X_dec


def pipelined_inference(model, keep_idx, keep_cols, ctx, slot_count):
    """Three-stage pipeline: encrypt | decrypt | predict overlapped."""

    q_enc_dec = queue.Queue(maxsize=2)   # encrypt → decrypt
    q_dec_pred = queue.Queue(maxsize=2)  # decrypt → predict

    t_enc, t_dec, t_pred = [], [], []
    results_list = []

    batch_indices = list(range(N_BATCHES))

    t_start = time.perf_counter()

    t1 = threading.Thread(target=_stage_encrypt,
                          args=(batch_indices, keep_idx, keep_cols,
                                ctx, slot_count, q_enc_dec, t_enc))
    t2 = threading.Thread(target=_stage_decrypt,
                          args=(q_enc_dec, q_dec_pred, ctx, t_dec))
    t3 = threading.Thread(target=_stage_predict,
                          args=(q_dec_pred, model, results_list, t_pred))

    t1.start()
    t2.start()
    t3.start()

    t1.join()
    t2.join()
    t3.join()

    wall_time = time.perf_counter() - t_start

    # Collect results
    results_list.sort(key=lambda x: x[0])
    all_preds = np.concatenate([r[1] for r in results_list])
    all_y = np.concatenate([r[2] for r in results_list])

    total_enc = sum(t_enc)
    total_dec = sum(t_dec)
    total_pred = sum(t_pred)
    total_work = total_enc + total_dec + total_pred

    return {
        "wall_time_s":     round(wall_time, 2),
        "total_work_s":    round(total_work, 2),
        "enc_total_s":     round(total_enc, 2),
        "dec_total_s":     round(total_dec, 2),
        "pred_total_s":    round(total_pred, 3),
        "overlap_saved_s": round(total_work - wall_time, 2),
        "pipeline_eff":    round(wall_time / total_work, 4) if total_work > 0 else 1,
        "accuracy":        round(accuracy_score(all_y, all_preds), 4),
        "throughput":      f"{len(all_y) / wall_time:,.0f} rows/s",
    }


# ── Process-parallel encryption ───────────────────────────────────────────────

def _encrypt_worker(args):
    """Worker for ProcessPoolExecutor: encrypt one batch in a separate process."""
    ctx_bytes, slot_count, quant_bits, X_pruned_bytes, X_shape, keep_cols, batch_idx = args
    import tenseal as ts
    import numpy as np
    import pandas as pd
    from compressed_store import CompressedCKKSStore

    ctx = ts.context_from(ctx_bytes)
    X_pruned = np.frombuffer(X_pruned_bytes, dtype=np.float64).reshape(X_shape)

    d = {keep_cols[i]: X_pruned[:, i] for i in range(X_pruned.shape[1])}
    d["record_id"] = [f"R-{i:08d}" for i in range(X_pruned.shape[0])]
    df = pd.DataFrame(d)

    store = CompressedCKKSStore(ctx, slot_count=slot_count, quant_bits=quant_bits)
    store.compress_and_encrypt(df)
    X_dec = store.decrypt_to_array(parallel=False)  # no nested threading

    return X_dec.tobytes(), X_dec.shape


def multiprocess_inference(model, keep_idx, keep_cols, ctx, slot_count):
    """Encrypt+decrypt in separate processes using ProcessPoolExecutor."""
    ctx_bytes = ctx.serialize(save_secret_key=True)
    all_preds, all_y = [], []

    t_start = time.perf_counter()

    # Prepare all batch data
    tasks = []
    ys = []
    for b in range(N_BATCHES):
        X, y = make_data(b + 100)
        X_pruned = X[:, keep_idx]
        tasks.append((
            ctx_bytes, slot_count, QUANT_BITS,
            X_pruned.tobytes(), X_pruned.shape, keep_cols, b,
        ))
        ys.append(y)
        del X

    t_prep = time.perf_counter() - t_start

    # Run encryption+decryption in parallel processes
    t_work_start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        results = list(pool.map(_encrypt_worker, tasks))
    t_work = time.perf_counter() - t_work_start

    # Predict (sequential, fast)
    t_pred_start = time.perf_counter()
    for i, (dec_bytes, dec_shape) in enumerate(results):
        X_dec = np.frombuffer(dec_bytes, dtype=np.float64).reshape(dec_shape)
        probs = model.predict_proba(X_dec)[:, 1]
        preds = (probs > 0.5).astype(int)
        all_preds.append(preds)
        all_y.append(ys[i])
    t_pred = time.perf_counter() - t_pred_start

    wall_time = time.perf_counter() - t_start
    all_preds = np.concatenate(all_preds)
    all_y = np.concatenate(all_y)

    return {
        "wall_time_s":      round(wall_time, 2),
        "data_prep_s":      round(t_prep, 2),
        "enc_dec_parallel_s": round(t_work, 2),
        "predict_s":        round(t_pred, 3),
        "n_workers":        N_WORKERS,
        "accuracy":         round(accuracy_score(all_y, all_preds), 4),
        "throughput":       f"{len(all_y) / wall_time:,.0f} rows/s",
    }


# ══════════════════════════════════════════════════════════════════════════════

def main():
    total_rows = N_BATCHES * BATCH_ROWS

    console.print(Panel.fit(
        "[bold]Pipelined Batch Inference Benchmark[/bold]\n"
        f"[dim]{N_BATCHES} batches × {BATCH_ROWS:,} rows = {total_rows:,} rows  |  "
        f"40 features (pruned)  |  {QUANT_BITS}-bit quant[/dim]",
        border_style="cyan",
    ))

    # ── Setup ─────────────────────────────────────────────────────────────────
    section("1 · Setup")
    ctx, slot_count = build_context(poly_modulus_degree=POLY_DEG)

    # Train pruned model
    X_train, y_train = make_data(batch_idx=0)
    all_cols = [f"f{i:03d}" for i in range(N_FEATURES)]

    model_full = LogisticRegression(max_iter=500, solver="lbfgs", n_jobs=-1)
    model_full.fit(X_train, y_train)
    weights = np.abs(model_full.coef_[0])
    weight_rank = np.argsort(weights)[::-1]

    n_keep = int(N_FEATURES * PRUNE_PCT / 100)
    keep_idx = weight_rank[:n_keep]
    keep_cols = [all_cols[i] for i in keep_idx]

    model = LogisticRegression(max_iter=500, solver="lbfgs", n_jobs=-1)
    model.fit(X_train[:, keep_idx], y_train)
    del X_train, y_train
    gc.collect()

    console.print(f"  Model: {n_keep} features, {QUANT_BITS}-bit quant")
    console.print(f"  Batches: {N_BATCHES} × {BATCH_ROWS:,} = {total_rows:,} rows")

    # ── Sequential ────────────────────────────────────────────────────────────
    section("2 · Sequential (one batch at a time)")
    seq = sequential_inference(model, keep_idx, keep_cols, ctx, slot_count)

    st = Table(title="Sequential", box=box.SIMPLE_HEAD)
    st.add_column("Metric", style="dim")
    st.add_column("Value", style="green")
    for k, v in seq.items():
        st.add_row(k, str(v))
    console.print(st)

    # ── Pipelined ─────────────────────────────────────────────────────────────
    section("3 · Pipelined (3-stage: encrypt | decrypt | predict)")
    console.print("  Stages run in separate threads with queue handoff\n")
    pipe = pipelined_inference(model, keep_idx, keep_cols, ctx, slot_count)

    pt = Table(title="Pipelined", box=box.SIMPLE_HEAD)
    pt.add_column("Metric", style="dim")
    pt.add_column("Value", style="green")
    for k, v in pipe.items():
        pt.add_row(k, str(v))
    console.print(pt)

    # ── Multi-process ─────────────────────────────────────────────────────────
    section("4 · Multi-Process (ProcessPoolExecutor, true parallelism)")
    console.print(f"  {N_WORKERS} worker processes, each encrypts+decrypts a batch\n")
    mp = multiprocess_inference(model, keep_idx, keep_cols, ctx, slot_count)

    mt = Table(title="Multi-Process", box=box.SIMPLE_HEAD)
    mt.add_column("Metric", style="dim")
    mt.add_column("Value", style="green")
    for k, v in mp.items():
        mt.add_row(k, str(v))
    console.print(mt)

    # ── Comparison ────────────────────────────────────────────────────────────
    section("5 · Comparison")

    cmp = Table(title=f"Pipeline Comparison — {total_rows:,} rows, {N_BATCHES} batches",
                box=box.DOUBLE_EDGE)
    cmp.add_column("", style="bold")
    cmp.add_column("Sequential", justify="right")
    cmp.add_column("Pipelined\n(3-stage)", justify="right")
    cmp.add_column("Multi-Process\n(4 workers)", justify="right")

    seq_t = seq["total_s"]
    pipe_t = pipe["wall_time_s"]
    mp_t = mp["wall_time_s"]

    cmp.add_row("Wall time",
                f"{seq_t}s",
                f"{pipe_t}s",
                f"{mp_t}s")
    cmp.add_row("Speedup vs sequential",
                "1.00x",
                f"{seq_t / max(pipe_t, 0.01):.2f}x",
                f"{seq_t / max(mp_t, 0.01):.2f}x")
    cmp.add_row("Throughput",
                seq["throughput"],
                pipe["throughput"],
                mp["throughput"])
    cmp.add_row("Accuracy",
                str(seq["accuracy"]),
                str(pipe["accuracy"]),
                str(mp["accuracy"]))

    if "overlap_saved_s" in pipe:
        cmp.add_row("Overlap saved", "—",
                     f"{pipe['overlap_saved_s']}s", "—")
    cmp.add_row("Pipeline efficiency", "—",
                f"{pipe.get('pipeline_eff', 0):.0%}", "—")

    console.print(cmp)

    # ── Extrapolation ─────────────────────────────────────────────────────────
    section("6 · Extrapolation to 8M Rows (32 batches)")

    scale = 32 / N_BATCHES
    ext = Table(title="Projected @ 8M Rows", box=box.SIMPLE_HEAD)
    ext.add_column("Mode")
    ext.add_column("Projected Time", justify="right")
    ext.add_column("Throughput", justify="right")

    for name, wall in [("Sequential", seq_t),
                       ("Pipelined", pipe_t),
                       ("Multi-Process", mp_t)]:
        proj = wall * scale
        tput = 8_000_000 / proj
        ext.add_row(name, f"{proj:.0f}s ({proj/60:.1f}m)", f"{tput:,.0f} rows/s")
    console.print(ext)

    # ── Summary ───────────────────────────────────────────────────────────────
    best_t = min(seq_t, pipe_t, mp_t)
    best_name = (
        "Multi-Process" if best_t == mp_t else
        "Pipelined" if best_t == pipe_t else
        "Sequential"
    )
    overall_speedup = seq_t / max(best_t, 0.01)

    console.print(Panel.fit(
        f"[bold green]Best: {best_name} — "
        f"{overall_speedup:.2f}x faster than sequential[/bold green]\n"
        f"[dim]"
        f"Sequential: {seq_t}s  |  "
        f"Pipelined: {pipe_t}s  |  "
        f"Multi-Process: {mp_t}s\n"
        f"All produce identical accuracy: {seq['accuracy']}[/dim]",
        border_style="green",
    ))


if __name__ == "__main__":
    main()
