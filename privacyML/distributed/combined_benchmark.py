"""Combined benchmark: Original vs Enhanced (slot-packed) distributed CKKS inference.

Runs the original page-based approach, waits 2 minutes, then runs the enhanced
slot-packed approach and compares results.

Enhancement from ckks_system:
  - Slot packing: pack K queries across 8192 CKKS slots (vs 1 query using 30 slots)
  - Single gRPC call for entire batch (vs K/page_size calls)
  - 30 encryptions + 1 decryption (vs K encryptions + K decryptions)
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from distributed.grpc_client import DistributedCKKSClient, BatchMetrics
from distributed.benchmark_distributed import (
    build_query_batch,
    run_local_baseline,
    format_latency_stats,
    format_batch_metrics,
    percentile,
)
from src.model import load_dataset, train_classifier, get_weights
from src.crypto_context import create_ckks_context
from src.poly_approx import sigmoid


def main():
    n_queries = int(os.environ.get("NUM_QUERIES", "200"))
    page_size = int(os.environ.get("BATCH_PAGE_SIZE", "8"))
    redis_host = os.environ.get("REDIS_HOST", "redis")
    redis_port = int(os.environ.get("REDIS_PORT", "6379"))
    context_path = os.environ.get("CONTEXT_PATH", "/app/context/full_context.bin")
    endpoints_str = os.environ.get(
        "SERVER_ENDPOINTS",
        "inference-0:50051,inference-1:50051,inference-2:50051,inference-3:50051",
    )
    server_endpoints = [ep.strip() for ep in endpoints_str.split(",")]

    repeat_rates = [0.0, 0.25, 0.5, 0.75]

    print("=" * 70)
    print("  COMBINED BENCHMARK: Original vs Enhanced (Slot-Packed)")
    print("=" * 70)
    print(f"  Queries per run:  {n_queries}")
    print(f"  Page size:        {page_size}")
    print(f"  Servers:          {server_endpoints}")
    print(f"  Redis:            {redis_host}:{redis_port}")
    print()

    # Load dataset
    print("Loading dataset and training model...")
    X_train, X_test, y_train, y_test, _ = load_dataset()
    clf = train_classifier(X_train, y_train)
    weights, bias = get_weights(clf)
    print(f"  Classifier accuracy: {clf.score(X_test, y_test):.4f}")
    print(f"  Features: {X_test.shape[1]}, CKKS slots: 8192")
    print(f"  Slot utilization (original):  {X_test.shape[1]}/8192 = {X_test.shape[1]/8192:.1%}")
    print(f"  Slot utilization (packed):    {n_queries}/8192 = {min(n_queries, 8192)/8192:.1%}")

    # Local baseline
    print("\nRunning local baseline (30 queries)...")
    X_baseline = build_query_batch(X_test, 30, 0.0)
    _, local_latencies = run_local_baseline(X_baseline, weights, bias)
    local_mean = np.mean(local_latencies)
    print(f"  Local baseline: {local_mean:.2f} ms/query")

    # ================================================================
    # PHASE 1: Original page-based approach
    # ================================================================
    print("\n" + "#" * 70)
    print("  PHASE 1: ORIGINAL (page-based BatchPredict)")
    print("#" * 70)

    client = DistributedCKKSClient(
        context_path=context_path,
        server_endpoints=server_endpoints,
        redis_host=redis_host,
        redis_port=redis_port,
    )
    client.warmup()

    original_results = {}

    for rate in repeat_rates:
        label = f"Original (repeat={rate:.0%})"
        print(f"\n  Running {label}...")
        client.clear_cache()
        X_batch = build_query_batch(X_test, n_queries, rate)

        preds, logits_out, bm = client.predict_batch_optimized(
            X_batch, use_cache=(rate > 0), page_size=page_size
        )

        mean_ms = np.mean([q.total_ms for q in bm.queries])
        throughput = len(bm.queries) / (bm.total_ms / 1000)
        print(f"    Queries: {len(bm.queries)}  Cache hits: {bm.cache_hits}  "
              f"Mean: {mean_ms:.2f} ms  QPS: {throughput:.1f}  "
              f"Total: {bm.total_ms:.0f} ms")

        # Check accuracy
        plain_preds = (clf.predict(X_batch) if len(X_batch) <= len(X_test) else
                       clf.predict(X_batch[:len(X_test)]))

        original_results[rate] = {
            "mean_ms": mean_ms,
            "throughput": throughput,
            "total_ms": bm.total_ms,
            "cache_hits": bm.cache_hits,
            "cache_misses": bm.cache_misses,
            "n_queries": len(bm.queries),
        }

    client.close()

    # ================================================================
    # WAIT 2 MINUTES
    # ================================================================
    wait_secs = 120
    print(f"\n{'='*70}")
    print(f"  COOLING DOWN — waiting {wait_secs}s between benchmarks...")
    print(f"{'='*70}")
    for remaining in range(wait_secs, 0, -10):
        print(f"    {remaining}s remaining...")
        time.sleep(10)
    print("  Resuming.\n")

    # ================================================================
    # PHASE 2: Enhanced slot-packed approach
    # ================================================================
    print("#" * 70)
    print("  PHASE 2: ENHANCED (slot-packed from ckks_system)")
    print("#" * 70)
    print("  Key optimizations:")
    print("    - Pack K queries into 30 feature-CTs (vs K input-CTs)")
    print("    - Single gRPC call per batch (vs K/8 calls)")
    print("    - 30 encryptions + 1 decryption (vs K each)")
    print("    - Server: 30 scalar-muls + 29 adds (vs K dot products)")

    client2 = DistributedCKKSClient(
        context_path=context_path,
        server_endpoints=server_endpoints,
        redis_host=redis_host,
        redis_port=redis_port,
    )
    client2.warmup()

    enhanced_results = {}

    for rate in repeat_rates:
        label = f"Enhanced (repeat={rate:.0%})"
        print(f"\n  Running {label}...")
        client2.clear_cache()
        X_batch = build_query_batch(X_test, n_queries, rate)

        preds, logits_out, bm = client2.predict_batch_packed(
            X_batch, use_cache=(rate > 0)
        )

        mean_ms = np.mean([q.total_ms for q in bm.queries])
        throughput = len(bm.queries) / (bm.total_ms / 1000) if bm.total_ms > 0 else 0
        print(f"    Queries: {len(bm.queries)}  Cache hits: {bm.cache_hits}  "
              f"Mean: {mean_ms:.2f} ms  QPS: {throughput:.1f}  "
              f"Total: {bm.total_ms:.0f} ms")

        # Verify accuracy: decrypt and check predictions match plaintext
        plain_preds = clf.predict(X_batch)
        match_count = sum(p == int(pp) for p, pp in zip(preds, plain_preds))
        accuracy = match_count / len(preds)
        print(f"    Accuracy vs plaintext: {accuracy:.2%} ({match_count}/{len(preds)})")

        # Breakdown for cache misses
        misses = [q for q in bm.queries if not q.cache_hit]
        if misses:
            print(f"    Miss breakdown (amortized per query):")
            print(f"      Encrypt:  {np.mean([q.encrypt_ms for q in misses]):.2f} ms")
            print(f"      Network:  {np.mean([q.network_ms for q in misses]):.2f} ms")
            print(f"      Server:   {np.mean([q.server_ms for q in misses]):.2f} ms")
            print(f"      Decrypt:  {np.mean([q.decrypt_ms for q in misses]):.2f} ms")

        enhanced_results[rate] = {
            "mean_ms": mean_ms,
            "throughput": throughput,
            "total_ms": bm.total_ms,
            "cache_hits": bm.cache_hits,
            "cache_misses": bm.cache_misses,
            "n_queries": len(bm.queries),
            "accuracy": accuracy,
        }

    client2.close()

    # ================================================================
    # COMPARISON TABLE
    # ================================================================
    print(f"\n{'='*90}")
    print("  HEAD-TO-HEAD COMPARISON: Original vs Enhanced")
    print(f"{'='*90}")
    print(f"  {'Repeat':>8}  │ {'--- Original ---':^28} │ {'--- Enhanced (packed) ---':^28} │ {'Speedup':>8}")
    print(f"  {'Rate':>8}  │ {'Mean(ms)':>10} {'QPS':>8} {'Total(ms)':>10} │ {'Mean(ms)':>10} {'QPS':>8} {'Total(ms)':>10} │")
    print(f"  {'-'*8}──┼{'─'*30}┼{'─'*30}┼{'─'*9}")

    for rate in repeat_rates:
        o = original_results[rate]
        e = enhanced_results[rate]
        speedup = o["total_ms"] / e["total_ms"] if e["total_ms"] > 0 else float("inf")
        print(f"  {rate:>7.0%}  │ {o['mean_ms']:>10.2f} {o['throughput']:>8.1f} {o['total_ms']:>10.0f} │ "
              f"{e['mean_ms']:>10.2f} {e['throughput']:>8.1f} {e['total_ms']:>10.0f} │ {speedup:>7.1f}x")

    print(f"  {'-'*8}──┼{'─'*30}┼{'─'*30}┼{'─'*9}")

    # Absolute best comparison
    best_orig = original_results[0.75]
    best_enhanced = enhanced_results[0.0]  # enhanced at 0% still should beat original

    print(f"\n  Local baseline:       {local_mean:.2f} ms/query")
    print(f"  Original (0% cache):  {original_results[0.0]['mean_ms']:.2f} ms/query, "
          f"{original_results[0.0]['throughput']:.1f} QPS")
    print(f"  Enhanced (0% cache):  {enhanced_results[0.0]['mean_ms']:.2f} ms/query, "
          f"{enhanced_results[0.0]['throughput']:.1f} QPS")
    print(f"  Enhanced (75% cache): {enhanced_results[0.75]['mean_ms']:.2f} ms/query, "
          f"{enhanced_results[0.75]['throughput']:.1f} QPS")

    overall_speedup = original_results[0.0]["total_ms"] / enhanced_results[0.0]["total_ms"]
    print(f"\n  Overall speedup (no cache): {overall_speedup:.1f}x")

    print(f"\n{'='*90}")
    print("  WHY ENHANCED IS FASTER")
    print(f"{'='*90}")
    n = enhanced_results[0.0]["n_queries"]
    n_features = X_test.shape[1]
    print(f"  Original:  {n} encryptions, ~{n // page_size} gRPC calls, {n} dot products, {n} decryptions")
    print(f"  Enhanced:  {n_features} encryptions, 1 gRPC call, {n_features} scalar-muls, 1 decryption")
    print(f"  Encrypt reduction:  {n}/{n_features} = {n/n_features:.0f}x fewer")
    print(f"  Network reduction:  {n // page_size}/1 = {n // page_size}x fewer calls")
    print(f"  Decrypt reduction:  {n}/1 = {n}x fewer")
    print(f"  Slot utilization:   {n_features}/8192 → {n}/8192 = {n/n_features:.0f}x better")
    print()
    print("Benchmark complete.")


if __name__ == "__main__":
    main()
