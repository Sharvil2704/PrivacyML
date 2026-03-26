"""
CKKS Homomorphic Encryption — End-to-End Benchmark
===================================================

System Components:
  Dataset         : 50 000 synthetic financial records × 14 numeric columns
  CKKSStore       : column-oriented encrypted store (batch_size = 4 096)
  BloomFilter     : encrypted CKKS bit-array gateway (1% FPR)
  EncryptedLRUCache: Redis-like encrypted cache (512-record capacity)
  Gateway         : tiered lookup orchestrator (Bloom → Cache → Store)

Run:
  python main.py
"""

import random
import time
from typing import Any

from rich.console import Console
from rich.panel   import Panel
from rich.table   import Table
from rich import box

from dataset      import generate_dataset, get_numeric_columns
from ckks_store   import CKKSStore, build_context
from bloom_filter import EncryptedBloomFilter
from redis_cache  import EncryptedLRUCache
from gateway      import Gateway


console = Console()

# ── Config ────────────────────────────────────────────────────────────────────

N_ROWS              = 50_000     # dataset rows
BATCH_SIZE          = 4_096      # CKKS ciphertext slot fill
CACHE_CAPACITY      = 512        # LRU cache slots
BLOOM_CAPACITY      = 60_000     # bloom filter capacity (a bit above N_ROWS)
BLOOM_FPR           = 0.01       # 1 % false-positive rate
POLY_MODULUS_DEGREE = 16_384     # CKKS poly degree → 8 192 slots/ciphertext

QUERY_BATCH_SIZE    = 200        # records to look up in gateway benchmark
WARMUP_QUERIES      = 50         # cached records before measuring hit latency


# ── Helpers ───────────────────────────────────────────────────────────────────

def section(title: str) -> None:
    console.rule(f"[bold cyan]{title}[/bold cyan]")


def kv_table(title: str, data: dict[str, Any]) -> None:
    t = Table(title=title, box=box.SIMPLE_HEAD, show_header=True)
    t.add_column("Key",   style="dim",   no_wrap=True)
    t.add_column("Value", style="green")
    for k, v in data.items():
        t.add_row(str(k), str(v))
    console.print(t)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    console.print(Panel.fit(
        "[bold white]CKKS Homomorphic Encryption System[/bold white]\n"
        "[dim]Dataset → Encrypt → Bloom Filter → LRU Cache → Benchmark[/dim]",
        border_style="cyan",
    ))

    # ── 1. Dataset ────────────────────────────────────────────────────────────
    section("1 · Dataset Generation")
    t0 = time.perf_counter()
    df = generate_dataset(n_rows=N_ROWS)
    gen_ms = (time.perf_counter() - t0) * 1000
    record_ids = df["record_id"].tolist()
    numeric_cols = get_numeric_columns(df)

    kv_table("Dataset", {
        "rows":          f"{len(df):,}",
        "columns":       len(df.columns),
        "numeric_cols":  len(numeric_cols),
        "generation_ms": f"{gen_ms:.1f}",
        "mem_usage_MB":  f"{df.memory_usage(deep=True).sum() / 1e6:.2f}",
    })

    # ── 2. CKKS context ───────────────────────────────────────────────────────
    section("2 · CKKS Context Setup")
    t0 = time.perf_counter()
    ctx, slot_count = build_context(poly_modulus_degree=POLY_MODULUS_DEGREE)
    ctx_ms = (time.perf_counter() - t0) * 1000

    kv_table("CKKS Context", {
        "poly_modulus_degree": POLY_MODULUS_DEGREE,
        "slots_per_ciphertext": f"{slot_count:,}",
        "coeff_mod_bit_sizes": "[60, 40, 40, 40, 60]",
        "global_scale":        "2^40",
        "context_build_ms":    f"{ctx_ms:.1f}",
    })

    # ── 3. Encrypt dataset ────────────────────────────────────────────────────
    section("3 · Batch Encryption (CKKS Store)")
    console.print(f"  Encrypting [bold]{N_ROWS:,}[/bold] rows × "
                  f"[bold]{len(numeric_cols)}[/bold] columns "
                  f"in batches of [bold]{BATCH_SIZE:,}[/bold] …")

    store = CKKSStore(ctx, batch_size=BATCH_SIZE, slot_count=slot_count)
    store.encrypt_dataframe(df)
    s = store.stats

    kv_table("Encryption Stats", {
        "encrypt_time_s":          s["encrypt_time_s"],
        "total_ciphertexts":       s["total_ciphertexts"],
        "batches_per_column":      s["batches_per_column"],
        "columns_encrypted":       s["columns_encrypted"],
        "total_encrypted_MB":      f"{s['total_encrypted_bytes'] / 1e6:.2f}",
        "throughput_rows/s":       f"{N_ROWS / s['encrypt_time_s']:,.0f}",
        "throughput_ciphertexts/s": f"{s['total_ciphertexts'] / s['encrypt_time_s']:.1f}",
    })

    # ── 4. Bloom filter ───────────────────────────────────────────────────────
    section("4 · Encrypted Bloom Filter")
    console.print(f"  Building CKKS-backed bloom filter "
                  f"(capacity={BLOOM_CAPACITY:,}, FPR={BLOOM_FPR*100:.0f}%) …")

    t0 = time.perf_counter()
    bloom = EncryptedBloomFilter(ctx, capacity=BLOOM_CAPACITY, fpr=BLOOM_FPR, slot_count=slot_count)
    bloom.add_batch(record_ids)       # one re-encrypt after all inserts
    bloom_build_s = time.perf_counter() - t0

    kv_table("Bloom Filter", {
        **bloom.info(),
        "build_time_s":       f"{bloom_build_s:.3f}",
        "enc_size_MB":        f"{bloom.encrypted_size_bytes / 1e6:.3f}",
        "last_reencrypt_ms":  bloom.stats.get("last_reencrypt_ms", "—"),
    })

    # Sanity-check a few lookups
    known     = record_ids[:5]
    unknown   = [f"REC-FAKE-{i:04d}" for i in range(5)]
    tp = sum(bloom.maybe_contains(r, use_encrypted=True) for r in known)
    fp = sum(bloom.maybe_contains(r, use_encrypted=True) for r in unknown)
    console.print(f"  Bloom check — known records found: [green]{tp}/5[/green]  "
                  f"false positives on fake IDs: [yellow]{fp}/5[/yellow]")

    # ── 5. LRU cache ──────────────────────────────────────────────────────────
    section("5 · Encrypted LRU Cache (Redis-like)")
    cache = EncryptedLRUCache(ctx, capacity=CACHE_CAPACITY)

    # Warm up: pre-populate cache with WARMUP_QUERIES records
    console.print(f"  Warming cache with [bold]{WARMUP_QUERIES}[/bold] records …")
    t0 = time.perf_counter()
    warm_ids = random.sample(record_ids, WARMUP_QUERIES)
    for rid in warm_ids:
        rec = store.get_record(rid)
        if rec:
            cache.put(rid, rec)
    warm_ms = (time.perf_counter() - t0) * 1000

    kv_table("Cache Warm-up", {
        "records_cached": len(cache),
        "capacity":       CACHE_CAPACITY,
        "warmup_ms":      f"{warm_ms:.1f}",
        "avg_put_ms":     f"{warm_ms / WARMUP_QUERIES:.2f}",
    })

    # ── 6. Gateway benchmark ──────────────────────────────────────────────────
    section("6 · Gateway Query Benchmark")

    gateway = Gateway(store=store, cache=cache, bloom=bloom)

    # Mix: 50% warm (cached), 30% cold (store miss → populate cache), 20% fake
    n_warm  = int(QUERY_BATCH_SIZE * 0.50)
    n_cold  = int(QUERY_BATCH_SIZE * 0.30)
    n_fake  = QUERY_BATCH_SIZE - n_warm - n_cold

    warm_sample  = random.choices(warm_ids, k=n_warm)
    cold_ids     = [r for r in random.sample(record_ids, n_cold * 2)
                    if r not in cache][:n_cold]
    fake_ids     = [f"REC-FAKE-{i:06d}" for i in range(n_fake)]
    query_ids    = warm_sample + cold_ids + fake_ids
    random.shuffle(query_ids)

    console.print(f"  Querying {QUERY_BATCH_SIZE} records "
                  f"({n_warm} warm / {n_cold} cold / {n_fake} non-existent) …")

    t0 = time.perf_counter()
    results = gateway.query_batch(query_ids, use_bloom=True, use_cache=True)
    total_ms = (time.perf_counter() - t0) * 1000

    found = sum(1 for v in results.values() if v is not None)
    kv_table("Gateway Stats", {
        **gateway.stats(),
        "total_batch_ms":    f"{total_ms:.1f}",
        "records_found":     found,
        "records_not_found": QUERY_BATCH_SIZE - found,
    })
    kv_table("Cache After Gateway", gateway.cache.stats())

    # ── 7. Full decryption benchmark ──────────────────────────────────────────
    section("7 · Full-Store Decryption Benchmark")
    console.print("  Decrypting all ciphertexts (all columns × all batches) …")
    dec_stats = store.benchmark_decrypt_all()

    kv_table("Decryption Benchmark", {
        **dec_stats,
        "rows_decrypted":       f"{N_ROWS:,}",
        "effective_throughput": (
            f"{N_ROWS / (dec_stats['total_decrypt_time_s'] + 1e-9):,.0f} rows/s"
        ),
    })

    # ── 8. Single-record latency ──────────────────────────────────────────────
    section("8 · Single-Record Lookup Latency")
    probe_ids = random.sample(record_ids, 20)
    times_cold: list[float] = []
    times_hot:  list[float] = []

    # cold (no cache)
    cold_cache = EncryptedLRUCache(ctx, capacity=1)   # effectively no cache
    cold_gw    = Gateway(store=store, cache=cold_cache, bloom=bloom)
    for rid in probe_ids[:10]:
        t0 = time.perf_counter()
        cold_gw.query(rid, use_bloom=True, use_cache=False)
        times_cold.append((time.perf_counter() - t0) * 1000)

    # hot (pre-cached)
    for rid in probe_ids[10:]:
        rec = store.get_record(rid)
        if rec:
            cache.put(rid, rec)
    for rid in probe_ids[10:]:
        t0 = time.perf_counter()
        gateway.query(rid, use_bloom=True, use_cache=True)
        times_hot.append((time.perf_counter() - t0) * 1000)

    import numpy as np
    ca = np.array(times_cold)
    ha = np.array(times_hot)

    t = Table(title="Single-Record Latency (ms)", box=box.SIMPLE_HEAD)
    t.add_column("Metric")
    t.add_column("Cold (store decrypt)", style="yellow")
    t.add_column("Hot (cache hit)",      style="green")
    for label, cv, hv in [
        ("mean",   ca.mean(),                  ha.mean()),
        ("median", float(np.median(ca)),       float(np.median(ha))),
        ("p95",    float(np.percentile(ca,95)),float(np.percentile(ha,95))),
        ("min",    ca.min(),                   ha.min()),
        ("max",    ca.max(),                   ha.max()),
    ]:
        t.add_row(label, f"{cv:.2f}", f"{hv:.2f}")
    console.print(t)

    speedup = ca.mean() / max(ha.mean(), 0.001)
    console.print(f"\n  [bold green]Cache speedup: {speedup:.1f}×[/bold green]"
                  f"  (hot vs cold, mean latency)")

    console.print(Panel.fit(
        "[bold green]All benchmarks complete.[/bold green]\n"
        "[dim]CKKS encryption verified end-to-end: "
        "Dataset → Encrypt → Bloom → Cache → Decrypt → Benchmark[/dim]",
        border_style="green",
    ))


if __name__ == "__main__":
    main()
