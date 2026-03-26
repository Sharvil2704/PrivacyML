"""Distributed benchmark harness for CKKS inference over gRPC.

Runs from the client pod. Configurable via environment variables:
  NUM_QUERIES:       Number of queries per benchmark run (default: 200)
  REPEAT_RATES:      Comma-separated repeat rates (default: "0,0.25,0.5,0.75")
  BATCH_PAGE_SIZE:   Queries per gRPC BatchPredict call (default: 8)
  SERVER_ENDPOINTS:  Comma-separated gRPC endpoints
  REDIS_HOST:        Redis hostname (default: redis)
  REDIS_PORT:        Redis port (default: 6379)
  CONTEXT_PATH:      Path to full_context.bin (default: /app/context/full_context.bin)
"""

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Barrier

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import redis as redis_lib
from distributed.grpc_client import DistributedCKKSClient, BatchMetrics
from src.model import load_dataset, train_classifier, get_weights
from src.crypto_context import create_ckks_context
from src.server import CKKSServer
from src.client import CKKSClient
from src.poly_approx import sigmoid


def build_query_batch(X_test, n_queries, repeat_rate):
    """Build a query batch with a given repeat rate.

    Selects n_unique base samples, then adds repeats to reach n_queries.
    """
    n_unique = max(1, int(n_queries * (1.0 - repeat_rate)))
    n_unique = min(n_unique, len(X_test))  # cap at available samples
    indices = np.random.choice(len(X_test), size=n_unique, replace=False)
    base = X_test[indices]

    if repeat_rate <= 0:
        return base[:n_queries]

    # Fill remaining slots with repeats from the base set
    n_repeats = n_queries - n_unique
    repeat_indices = np.random.choice(n_unique, size=n_repeats, replace=True)
    repeats = base[repeat_indices]
    batch = np.vstack([base, repeats])
    np.random.shuffle(batch)
    return batch


def run_local_baseline(X_batch, weights, bias):
    """Run local single-process CKKS baseline for comparison."""
    ctx = create_ckks_context()
    client = CKKSClient(ctx)
    server = CKKSServer(weights, bias)

    latencies = []
    predictions = []

    for x in X_batch:
        start = time.perf_counter()
        enc_x = client.encrypt(x)
        enc_z = server.inference(enc_x)
        z = client.decrypt(enc_z)
        elapsed = (time.perf_counter() - start) * 1000
        latencies.append(elapsed)

        prob = sigmoid(z)
        predictions.append(1 if prob >= 0.5 else 0)

    return predictions, latencies


def percentile(values, p):
    """Compute p-th percentile."""
    sorted_v = sorted(values)
    idx = min(int(len(sorted_v) * p / 100), len(sorted_v) - 1)
    return sorted_v[idx]


def format_latency_stats(latencies, label):
    """Format latency statistics."""
    lines = [f"\n  {label}:"]
    lines.append(f"    p50:  {percentile(latencies, 50):8.2f} ms")
    lines.append(f"    p95:  {percentile(latencies, 95):8.2f} ms")
    lines.append(f"    p99:  {percentile(latencies, 99):8.2f} ms")
    lines.append(f"    mean: {np.mean(latencies):8.2f} ms")
    lines.append(f"    min:  {min(latencies):8.2f} ms")
    lines.append(f"    max:  {max(latencies):8.2f} ms")
    return "\n".join(lines)


def format_batch_metrics(bm, label):
    """Format batch metrics with latency breakdown."""
    lines = [f"\n{'='*60}", f"  {label}", f"{'='*60}"]
    lines.append(f"  Total queries:    {len(bm.queries)}")
    lines.append(f"  Cache hits:       {bm.cache_hits}")
    lines.append(f"  Cache misses:     {bm.cache_misses}")
    lines.append(f"  Cache hit rate:   {bm.cache_hit_rate:.1%}")
    lines.append(f"  Total time:       {bm.total_ms:.1f} ms")
    lines.append(f"  Throughput:       {len(bm.queries) / (bm.total_ms / 1000):.1f} queries/sec")

    all_latencies = [q.total_ms for q in bm.queries]
    lines.append(format_latency_stats(all_latencies, "End-to-end latency"))

    # Breakdown for cache misses only
    misses = [q for q in bm.queries if not q.cache_hit]
    if misses:
        lines.append(f"\n  Cache-miss latency breakdown (avg over {len(misses)} misses):")
        lines.append(f"    Cache check:  {np.mean([q.cache_check_ms for q in misses]):8.2f} ms")
        lines.append(f"    Encrypt:      {np.mean([q.encrypt_ms for q in misses]):8.2f} ms")
        lines.append(f"    Network RTT:  {np.mean([q.network_ms for q in misses]):8.2f} ms")
        lines.append(f"    Server infer: {np.mean([q.server_ms for q in misses]):8.2f} ms")
        lines.append(f"    Decrypt:      {np.mean([q.decrypt_ms for q in misses]):8.2f} ms")

    hits = [q for q in bm.queries if q.cache_hit]
    if hits:
        lines.append(f"\n  Cache-hit latency (avg over {len(hits)} hits):")
        lines.append(f"    Total:        {np.mean([q.total_ms for q in hits]):8.2f} ms")

    return "\n".join(lines)


def print_cluster_status():
    """Print current pod count and HPA status (best-effort, no-op if kubectl unavailable)."""
    for cmd, label in [
        (["kubectl", "get", "pods", "-l", "app=inference", "--no-headers"], "Inference pods"),
        (["kubectl", "get", "hpa", "inference-hpa", "--no-headers"], "HPA status"),
    ]:
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
            if result.returncode == 0 and result.stdout.strip():
                print(f"\n  [{label}]")
                for line in result.stdout.strip().split("\n"):
                    print(f"    {line}")
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass  # kubectl not available in this environment


def main():
    n_queries = int(os.environ.get("NUM_QUERIES", "200"))
    page_size = int(os.environ.get("BATCH_PAGE_SIZE", "8"))
    redis_host = os.environ.get("REDIS_HOST", "redis")
    redis_port = int(os.environ.get("REDIS_PORT", "6379"))
    context_path = os.environ.get("CONTEXT_PATH", "/app/context/full_context.bin")

    repeat_rates_str = os.environ.get("REPEAT_RATES", "0,0.25,0.5,0.75")
    repeat_rates = [float(r.strip()) for r in repeat_rates_str.split(",")]

    service_name = os.environ.get("SERVICE_NAME", "")
    default_endpoints = (
        "inference-0.inference-headless:50051,"
        "inference-1.inference-headless:50051,"
        "inference-2.inference-headless:50051,"
        "inference-3.inference-headless:50051"
    )
    endpoints_str = os.environ.get("SERVER_ENDPOINTS", default_endpoints)
    server_endpoints = [ep.strip() for ep in endpoints_str.split(",")]

    print("=" * 60)
    print("  Distributed CKKS Inference Benchmark (Batched)")
    print("=" * 60)
    print(f"  Queries per run:  {n_queries}")
    print(f"  Repeat rates:     {repeat_rates}")
    print(f"  Batch page size:  {page_size}")
    if service_name:
        print(f"  Discovery:        DNS ({service_name})")
    else:
        print(f"  Servers:          {server_endpoints}")
    print(f"  Redis:            {redis_host}:{redis_port}")
    print(f"  Context:          {context_path}")
    print()

    # Load dataset and train model
    print("Loading dataset and training model...")
    X_train, X_test, y_train, y_test, _ = load_dataset()
    clf = train_classifier(X_train, y_train)
    weights, bias = get_weights(clf)
    print(f"  Classifier accuracy: {clf.score(X_test, y_test):.4f}")

    # --- Local baseline (cap at 30 to avoid long wait) ---
    print("\nRunning local baseline (single-process CKKS, 30 queries)...")
    X_baseline = build_query_batch(X_test, min(30, n_queries), 0.0)
    local_preds, local_latencies = run_local_baseline(X_baseline, weights, bias)
    print(format_latency_stats(local_latencies, "Local baseline"))
    local_mean = np.mean(local_latencies)

    # --- Create distributed client ---
    client_kwargs = dict(
        context_path=context_path,
        redis_host=redis_host,
        redis_port=redis_port,
    )
    if service_name:
        client_kwargs["service_name"] = service_name
    else:
        client_kwargs["server_endpoints"] = server_endpoints
    client = DistributedCKKSClient(**client_kwargs)
    if service_name:
        client._start_discovery(interval=15)

    # Warmup: establish HTTP/2 connections
    print("\nWarming up gRPC connections...")
    client.warmup()

    # --- Distributed: no cache at 0% repeat rate ---
    print("\n\nRunning distributed benchmark (no cache, 0% repeats, batched)...")
    client.clear_cache()
    X_batch_nocache = build_query_batch(X_test, n_queries, 0.0)
    preds_nocache, _, bm_nocache = client.predict_batch_optimized(
        X_batch_nocache, use_cache=False, page_size=page_size
    )
    print(format_batch_metrics(bm_nocache, "Distributed — No Cache (batched)"))
    nocache_mean = np.mean([q.total_ms for q in bm_nocache.queries])

    # --- Distributed: cached at each repeat rate ---
    summary_rows = []
    for rate in repeat_rates:
        label = f"Distributed — Cached (repeat={rate:.0%}, batched)"
        print(f"\n\nRunning distributed benchmark (cache, {rate:.0%} repeats, batched)...")
        client.clear_cache()
        X_batch = build_query_batch(X_test, n_queries, rate)
        preds, _, bm = client.predict_batch_optimized(
            X_batch, use_cache=True, page_size=page_size
        )
        print(format_batch_metrics(bm, label))

        cached_mean = np.mean([q.total_ms for q in bm.queries])
        summary_rows.append({
            "rate": rate,
            "mean_ms": cached_mean,
            "p50_ms": bm.latency_percentile(50),
            "p95_ms": bm.latency_percentile(95),
            "throughput": len(bm.queries) / (bm.total_ms / 1000),
            "hit_rate": bm.cache_hit_rate,
            "speedup_vs_nocache": nocache_mean / cached_mean if cached_mean > 0 else 0,
        })

    # --- Summary table ---
    print(f"\n{'='*80}")
    print("  SUMMARY — Batched Distributed CKKS Inference")
    print(f"{'='*80}")
    print(f"  Local baseline mean:        {local_mean:8.2f} ms/query  (30 queries)")
    print(f"  Distributed no-cache mean:  {nocache_mean:8.2f} ms/query  ({n_queries} queries)")
    print(f"  Overhead (no-cache/local):  {nocache_mean/local_mean:.2f}x")
    print()
    print(f"  {'Repeat':>8}  {'Mean':>8}  {'p50':>8}  {'p95':>8}  {'QPS':>8}  {'Hit%':>6}  {'Speedup':>8}")
    print(f"  {'Rate':>8}  {'(ms)':>8}  {'(ms)':>8}  {'(ms)':>8}  {'':>8}  {'':>6}  {'vs noC':>8}")
    print(f"  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*6}  {'-'*8}")
    for row in summary_rows:
        print(f"  {row['rate']:>7.0%}  {row['mean_ms']:>8.2f}  {row['p50_ms']:>8.2f}  "
              f"{row['p95_ms']:>8.2f}  {row['throughput']:>8.1f}  "
              f"{row['hit_rate']:>5.1%}  {row['speedup_vs_nocache']:>7.2f}x")
    print()

    client.close()

    # ================================================================
    # MULTI-CLIENT CONCURRENT BENCHMARK
    # ================================================================
    num_clients_list = [int(c) for c in os.environ.get("NUM_CLIENTS", "1,2,4,8").split(",")]
    concurrent_repeat = float(os.environ.get("CONCURRENT_REPEAT_RATE", "0.0"))

    print(f"\n{'#'*80}")
    print(f"  MULTI-TENANT SCALING BENCHMARK")
    print(f"{'#'*80}")
    print(f"  Queries per client:  {n_queries}")
    print(f"  Client counts:       {num_clients_list}")
    print(f"  Repeat rate:         {concurrent_repeat:.0%}")
    print(f"  Page size:           {page_size}")
    print()

    def run_one_client(client_id, X_batch, barrier, context_path, server_endpoints,
                       redis_host, redis_port, page_size, use_cache, service_name=None):
        """Worker function: create own client, wait at barrier, then run queries."""
        ckw = dict(context_path=context_path, redis_host=redis_host, redis_port=redis_port)
        if service_name:
            ckw["service_name"] = service_name
        else:
            ckw["server_endpoints"] = server_endpoints
        c = DistributedCKKSClient(**ckw)
        c.warmup()
        # Synchronize so all clients start at the same time
        barrier.wait()
        wall_start = time.perf_counter()
        preds, logits_out, bm = c.predict_batch_optimized(
            X_batch, use_cache=use_cache, page_size=page_size,
        )
        wall_ms = (time.perf_counter() - wall_start) * 1000
        c.close()
        return client_id, bm, wall_ms

    scaling_rows = []

    for num_clients in num_clients_list:
        print_cluster_status()
        label = f"{num_clients} concurrent client(s)"
        print(f"\n--- {label}, {n_queries} queries each, {concurrent_repeat:.0%} repeats ---")

        # Each client gets its own random batch (simulates independent tenants)
        batches = [build_query_batch(X_test, n_queries, concurrent_repeat) for _ in range(num_clients)]

        # Clear shared Redis cache before run (lightweight — no CKKS context needed)
        r = redis_lib.Redis(host=redis_host, port=redis_port)
        r.flushdb()
        r.close()

        barrier = Barrier(num_clients)

        with ThreadPoolExecutor(max_workers=num_clients) as pool:
            futures = [
                pool.submit(
                    run_one_client, cid, batches[cid], barrier,
                    context_path, server_endpoints, redis_host, redis_port,
                    page_size, concurrent_repeat > 0, service_name or None,
                )
                for cid in range(num_clients)
            ]
            results = [f.result() for f in futures]

        # Use max client wall time (they run in parallel, so wall = slowest)
        total_wall_ms = max(r[2] for r in results)

        # Aggregate metrics across all clients
        all_query_latencies = []
        total_queries = 0
        for cid, bm, client_wall in results:
            total_queries += len(bm.queries)
            all_query_latencies.extend([q.total_ms for q in bm.queries])
            print(f"  Client {cid}: {len(bm.queries)} queries in {client_wall:.0f} ms "
                  f"({len(bm.queries)/(client_wall/1000):.1f} QPS), "
                  f"cache hit={bm.cache_hit_rate:.1%}")

        agg_qps = total_queries / (total_wall_ms / 1000)
        agg_mean = np.mean(all_query_latencies)
        agg_p50 = percentile(all_query_latencies, 50)
        agg_p95 = percentile(all_query_latencies, 95)

        print(f"  Aggregate: {total_queries} queries in {total_wall_ms:.0f} ms")
        print(f"  Aggregate QPS:  {agg_qps:.1f}")
        print(f"  Aggregate mean: {agg_mean:.2f} ms, p50: {agg_p50:.2f} ms, p95: {agg_p95:.2f} ms")

        scaling_rows.append({
            "clients": num_clients,
            "total_queries": total_queries,
            "wall_ms": total_wall_ms,
            "agg_qps": agg_qps,
            "mean_ms": agg_mean,
            "p50_ms": agg_p50,
            "p95_ms": agg_p95,
        })

    # --- Scaling summary table ---
    single_qps = scaling_rows[0]["agg_qps"] if scaling_rows else 1.0
    print(f"\n{'='*80}")
    print("  MULTI-TENANT SCALING SUMMARY")
    print(f"{'='*80}")
    print(f"  {'Clients':>8}  {'Queries':>8}  {'Wall':>8}  {'QPS':>8}  {'Mean':>8}  {'p50':>8}  {'p95':>8}  {'Scale':>7}")
    print(f"  {'':>8}  {'total':>8}  {'(ms)':>8}  {'agg':>8}  {'(ms)':>8}  {'(ms)':>8}  {'(ms)':>8}  {'eff.':>7}")
    print(f"  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*7}")
    for row in scaling_rows:
        ideal_scale = row["clients"]
        actual_scale = row["agg_qps"] / single_qps if single_qps > 0 else 0
        efficiency = actual_scale / ideal_scale * 100 if ideal_scale > 0 else 0
        print(f"  {row['clients']:>8}  {row['total_queries']:>8}  {row['wall_ms']:>8.0f}  "
              f"{row['agg_qps']:>8.1f}  {row['mean_ms']:>8.2f}  {row['p50_ms']:>8.2f}  "
              f"{row['p95_ms']:>8.2f}  {efficiency:>6.0f}%")
    print()
    print(f"  Scale eff. = (actual QPS / single-client QPS) / num_clients × 100%")
    print(f"  100% = perfect linear scaling")
    print()
    print("Benchmark complete.")


if __name__ == "__main__":
    main()
