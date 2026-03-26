"""
Compressed CKKS Store — Full Benchmark
=======================================

Compares original naive column-store vs dictionary-encoded + LSH-sorted
+ bit-packed compressed store.  Both use the same CKKS context.

Run:
  python3 main_v2.py
"""

import random
import time
from typing import Any

from rich.console import Console
from rich.panel   import Panel
from rich.table   import Table
from rich import box

import numpy as np

from dataset          import generate_dataset, get_numeric_columns
from ckks_store       import CKKSStore, build_context
from compressed_store import CompressedCKKSStore
from bloom_filter     import EncryptedBloomFilter
from redis_cache      import EncryptedLRUCache
from gateway          import Gateway


console = Console()

# ── Config ────────────────────────────────────────────────────────────────────

N_ROWS              = 50_000
POLY_MODULUS_DEGREE = 16_384
BATCH_SIZE          = 8_192      # use full slot capacity for naive store
QUANT_BITS          = 12         # 12-bit quantization for compressed store
BLOOM_CAPACITY      = 60_000
BLOOM_FPR           = 0.01
CACHE_CAPACITY      = 512
QUERY_SAMPLE        = 200
WARMUP              = 50


def section(title: str):
    console.rule(f"[bold cyan]{title}[/bold cyan]")


def kv(title: str, data: dict[str, Any]):
    t = Table(title=title, box=box.SIMPLE_HEAD)
    t.add_column("Key", style="dim", no_wrap=True)
    t.add_column("Value", style="green")
    for k, v in data.items():
        t.add_row(str(k), str(v))
    console.print(t)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    console.print(Panel.fit(
        "[bold]CKKS Compressed Store — Dictionary + LSH + Bit-Packing[/bold]\n"
        "[dim]Naive column-store vs dictionary-encoded compressed store[/dim]",
        border_style="cyan",
    ))

    # ── 1  Dataset ────────────────────────────────────────────────────────────
    section("1 · Dataset")
    df = generate_dataset(n_rows=N_ROWS)
    record_ids = df["record_id"].tolist()
    n_cols = len(get_numeric_columns(df))
    console.print(f"  {N_ROWS:,} rows  x  {n_cols} numeric columns  "
                  f"({df.memory_usage(deep=True).sum()/1e6:.1f} MB in RAM)")

    # ── 2  CKKS context ──────────────────────────────────────────────────────
    section("2 · CKKS Context")
    ctx, slot_count = build_context(poly_modulus_degree=POLY_MODULUS_DEGREE)
    console.print(f"  poly_degree={POLY_MODULUS_DEGREE}  slot_count={slot_count:,}  scale=2^40")

    # ── 3  Naive column-store (baseline) ──────────────────────────────────────
    section("3 · Naive Column-Store (baseline)")
    naive = CKKSStore(ctx, batch_size=BATCH_SIZE, slot_count=slot_count)
    naive.encrypt_dataframe(df)
    ns = naive.stats

    kv("Naive Store", {
        "encrypt_time_s":     ns["encrypt_time_s"],
        "total_ciphertexts":  ns["total_ciphertexts"],
        "total_MB":           f'{ns["total_encrypted_bytes"]/1e6:.2f}',
        "throughput_rows/s":  f'{N_ROWS / ns["encrypt_time_s"]:,.0f}',
    })

    # ── 4  Compressed store ───────────────────────────────────────────────────
    section("4 · Compressed Dictionary Store")
    console.print(f"  quant_bits={QUANT_BITS}  LSH planes=16  "
                  f"safe_pack_bits=36")

    comp = CompressedCKKSStore(ctx, slot_count=slot_count, quant_bits=QUANT_BITS)
    comp.compress_and_encrypt(df)
    cs = comp.stats

    kv("Compressed Store", cs)

    # ── 5  Size comparison ────────────────────────────────────────────────────
    section("5 · Size Comparison")
    naive_mb = ns["total_encrypted_bytes"] / 1e6
    comp_mb  = cs["total_MB"]
    ratio    = naive_mb / comp_mb if comp_mb > 0 else float("inf")
    saving   = (1 - comp_mb / naive_mb) * 100

    cmp = Table(title="Encrypted Size", box=box.SIMPLE_HEAD)
    cmp.add_column("Store")
    cmp.add_column("Ciphertexts", justify="right")
    cmp.add_column("Size (MB)", justify="right")
    cmp.add_column("Ratio", justify="right")
    cmp.add_row("Naive Column",  str(ns["total_ciphertexts"]),
                f"{naive_mb:.2f}", "1.00x")
    cmp.add_row("Compressed",    str(cs["total_ciphertexts"]),
                f"{comp_mb:.2f}", f"{ratio:.2f}x smaller")
    cmp.add_row("", "", f"[bold green]-{saving:.1f}%[/bold green]", "")
    console.print(cmp)

    # ── 6  Accuracy ───────────────────────────────────────────────────────────
    section("6 · Reconstruction Accuracy (quantization fidelity)")
    acc = comp.accuracy_check(df, sample=500)
    kv("Accuracy (500 sampled records)", acc)

    # ── 7  Bloom filter ───────────────────────────────────────────────────────
    section("7 · Encrypted Bloom Filter")
    bloom = EncryptedBloomFilter(ctx, capacity=BLOOM_CAPACITY, fpr=BLOOM_FPR,
                                 slot_count=slot_count)
    t0 = time.perf_counter()
    bloom.add_batch(record_ids)
    bloom_ms = (time.perf_counter() - t0) * 1000

    kv("Bloom Filter", {
        **bloom.info(),
        "build_ms": round(bloom_ms, 1),
    })

    # ── 8  LRU cache + gateway ────────────────────────────────────────────────
    section("8 · Gateway Benchmark (Bloom -> Cache -> Compressed Store)")
    cache = EncryptedLRUCache(ctx, capacity=CACHE_CAPACITY)

    # warm up cache
    warm_ids = random.sample(record_ids, WARMUP)
    for rid in warm_ids:
        rec = comp.get_record(rid)
        if rec:
            cache.put(rid, rec)

    gw = Gateway(store=comp, cache=cache, bloom=bloom)

    n_warm = QUERY_SAMPLE // 2
    n_cold = QUERY_SAMPLE // 4
    n_fake = QUERY_SAMPLE - n_warm - n_cold

    q_warm = random.choices(warm_ids, k=n_warm)
    q_cold = [r for r in random.sample(record_ids, n_cold * 3)
              if r not in cache][:n_cold]
    q_fake = [f"FAKE-{i:07d}" for i in range(n_fake)]
    queries = q_warm + q_cold + q_fake
    random.shuffle(queries)

    console.print(f"  {len(queries)} queries  "
                  f"({n_warm} warm / {n_cold} cold / {n_fake} fake)")

    t0 = time.perf_counter()
    results = gw.query_batch(queries)
    batch_ms = (time.perf_counter() - t0) * 1000

    found = sum(v is not None for v in results.values())
    kv("Gateway Results", {
        **gw.stats(),
        "total_ms": round(batch_ms, 1),
        "found": found,
        "not_found": len(queries) - found,
    })

    # ── 9  Single-record latency comparison ───────────────────────────────────
    section("9 · Single-Record Latency: Naive vs Compressed")
    probe = random.sample(record_ids, 20)
    t_naive: list[float] = []
    t_comp:  list[float] = []

    for rid in probe[:10]:
        t0 = time.perf_counter()
        naive.get_record(rid)
        t_naive.append((time.perf_counter() - t0) * 1000)

    for rid in probe[10:]:
        t0 = time.perf_counter()
        comp.get_record(rid)
        t_comp.append((time.perf_counter() - t0) * 1000)

    na = np.array(t_naive)
    ca = np.array(t_comp)

    lt = Table(title="Single-Record Decrypt Latency (ms)", box=box.SIMPLE_HEAD)
    lt.add_column("Metric")
    lt.add_column("Naive (14 batch decrypts)", style="yellow")
    lt.add_column("Compressed (1 CT decrypt)", style="green")
    for label, nv, cv in [
        ("mean",   na.mean(),                  ca.mean()),
        ("median", float(np.median(na)),       float(np.median(ca))),
        ("p95",    float(np.percentile(na,95)),float(np.percentile(ca,95))),
        ("min",    na.min(),                   ca.min()),
        ("max",    na.max(),                   ca.max()),
    ]:
        lt.add_row(label, f"{nv:.2f}", f"{cv:.2f}")
    console.print(lt)

    speedup = na.mean() / max(ca.mean(), 0.001)
    console.print(f"\n  Compressed record lookup: [bold green]{speedup:.1f}x faster[/bold green]")

    # ── 10  Full decryption comparison ────────────────────────────────────────
    section("10 · Full-Store Decryption: Naive vs Compressed")
    d_naive = naive.benchmark_decrypt_all()
    d_comp  = comp.benchmark_decrypt_all()

    dt = Table(title="Full Decrypt", box=box.SIMPLE_HEAD)
    dt.add_column("Metric")
    dt.add_column("Naive", style="yellow")
    dt.add_column("Compressed", style="green")
    dt.add_row("total_s",
               str(d_naive["total_decrypt_time_s"]),
               str(d_comp["total_decrypt_s"]))
    dt.add_row("CTs decrypted",
               str(d_naive["total_batches"]),
               str(d_comp["total_data_cts"]))
    dt.add_row("mean CT ms",
               str(d_naive["mean_batch_ms"]),
               str(d_comp["mean_ct_ms"]))
    console.print(dt)

    # ── Summary panel ─────────────────────────────────────────────────────────
    console.print(Panel.fit(
        f"[bold green]Compressed store: {saving:.0f}% smaller, "
        f"{speedup:.1f}x faster single-record lookup[/bold green]\n"
        f"[dim]{cs['total_ciphertexts']} CTs ({comp_mb:.1f} MB) vs "
        f"{ns['total_ciphertexts']} CTs ({naive_mb:.1f} MB)\n"
        f"Quantization: {QUANT_BITS}-bit, mean relative error "
        f"{acc['mean_rel_error_%']:.4f}%[/dim]",
        border_style="green",
    ))


if __name__ == "__main__":
    main()
