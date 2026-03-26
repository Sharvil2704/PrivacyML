"""Benchmarking harness — CKKS baseline vs CKKS + Bloom Filter + Consistent Hashing."""

import time
import numpy as np

from .model import load_dataset, train_classifier, train_regressor, get_weights
from .crypto_context import create_ckks_context
from .client import CKKSClient
from .server import CKKSServer
from .bloom_filter import BloomFilter
from .hash_ring import ConsistentHashRing
from .cache import ResultCache


def _time_it(func, *args, **kwargs):
    """Time a function call, return (result, elapsed_ms)."""
    start = time.perf_counter()
    result = func(*args, **kwargs)
    elapsed = (time.perf_counter() - start) * 1000
    return result, elapsed


class BenchmarkRunner:
    """Runs CKKS baseline and CKKS+cache pipelines on the same data."""

    def __init__(self):
        # Load shared data
        self.X_train, self.X_test, self.y_train, self.y_test, self.scaler = load_dataset()

        # Train shared models
        self.clf = train_classifier(self.X_train, self.y_train)
        self.reg = train_regressor(self.X_train, self.y_train)
        self.W_clf, self.b_clf = get_weights(self.clf)
        self.W_reg, self.b_reg = get_weights(self.reg)

    def run_ckks_single(self, x, task="classification"):
        """Run a single CKKS inference and return timing breakdown."""
        ctx = create_ckks_context()
        client = CKKSClient(ctx)

        W, b = (self.W_clf, self.b_clf) if task == "classification" else (self.W_reg, self.b_reg)
        server = CKKSServer(W, b)

        enc_x, t_enc = _time_it(client.encrypt, x)
        enc_result, t_inf = _time_it(server.inference, enc_x)

        if task == "classification":
            pred, t_dec = _time_it(client.decrypt_to_class, enc_result)
        else:
            pred, t_dec = _time_it(client.decrypt_for_regression, enc_result)

        return {
            "prediction": pred,
            "encrypt_ms": t_enc,
            "inference_ms": t_inf,
            "decrypt_ms": t_dec,
            "total_ms": t_enc + t_inf + t_dec,
        }

    def run_ckks_batch(self, X, task="classification"):
        """Run CKKS on a batch — one context, many queries (baseline)."""
        ctx = create_ckks_context()
        client = CKKSClient(ctx)
        W, b = (self.W_clf, self.b_clf) if task == "classification" else (self.W_reg, self.b_reg)
        server = CKKSServer(W, b)

        predictions = []
        timings = {"encrypt_ms": [], "inference_ms": [], "decrypt_ms": [], "total_ms": []}

        for x in X:
            enc_x, t_enc = _time_it(client.encrypt, x)
            enc_result, t_inf = _time_it(server.inference, enc_x)
            if task == "classification":
                pred, t_dec = _time_it(client.decrypt_to_class, enc_result)
            else:
                pred, t_dec = _time_it(client.decrypt_for_regression, enc_result)

            predictions.append(pred)
            timings["encrypt_ms"].append(t_enc)
            timings["inference_ms"].append(t_inf)
            timings["decrypt_ms"].append(t_dec)
            timings["total_ms"].append(t_enc + t_inf + t_dec)

        return predictions, timings

    def run_ckks_cached_batch(self, X, task="classification", repeat_rate=0.0):
        """Run CKKS + Bloom Filter + Consistent Hashing + Result Cache.

        Same CKKS encryption as run_ckks_batch but with bloom filter pre-check,
        consistent hash ring routing, and per-bucket result caching.

        Args:
            X: array of feature vectors.
            task: 'classification' or 'regression'.
            repeat_rate: fraction of queries that are repeats (for testing cache).
        """
        ctx = create_ckks_context()
        client = CKKSClient(ctx)
        W, b = (self.W_clf, self.b_clf) if task == "classification" else (self.W_reg, self.b_reg)
        server = CKKSServer(W, b)

        bloom = BloomFilter(expected_items=len(X) * 2, fp_rate=0.01)
        ring = ConsistentHashRing(num_buckets=8)
        cache = ResultCache(num_buckets=8)

        # Optionally inject repeated queries
        X_with_repeats = list(X)
        if repeat_rate > 0:
            n_repeats = int(len(X) * repeat_rate)
            repeat_indices = np.random.choice(len(X), n_repeats, replace=True)
            X_with_repeats.extend(X[i] for i in repeat_indices)
            np.random.shuffle(X_with_repeats)

        predictions = []
        timings = {"encrypt_ms": [], "inference_ms": [], "decrypt_ms": [],
                    "total_ms": [], "cache_hit": []}

        for x in X_with_repeats:
            t_start = time.perf_counter()

            if bloom.query(x):
                bucket = ring.get_bucket(x)
                found, cached_result = cache.get(x, bucket)
                if found:
                    predictions.append(cached_result)
                    elapsed = (time.perf_counter() - t_start) * 1000
                    timings["encrypt_ms"].append(0.0)
                    timings["inference_ms"].append(0.0)
                    timings["decrypt_ms"].append(0.0)
                    timings["total_ms"].append(elapsed)
                    timings["cache_hit"].append(True)
                    continue

            # Cache miss — full CKKS pipeline
            enc_x, t_enc = _time_it(client.encrypt, x)
            enc_result, t_inf = _time_it(server.inference, enc_x)

            if task == "classification":
                pred, t_dec = _time_it(client.decrypt_to_class, enc_result)
            else:
                pred, t_dec = _time_it(client.decrypt_for_regression, enc_result)

            predictions.append(pred)

            # Update cache
            bucket = ring.get_bucket(x)
            cache.put(x, bucket, pred)
            bloom.insert(x)

            timings["encrypt_ms"].append(t_enc)
            timings["inference_ms"].append(t_inf)
            timings["decrypt_ms"].append(t_dec)
            timings["total_ms"].append(t_enc + t_inf + t_dec)
            timings["cache_hit"].append(False)

        return predictions, timings, cache

    def plaintext_predictions(self, X, task="classification"):
        """Get plaintext predictions for comparison."""
        if task == "classification":
            return self.clf.predict(X).tolist()
        else:
            return self.reg.predict(X).tolist()

    def full_comparison(self, n_samples=None):
        """Run CKKS baseline vs CKKS + Bloom Filter + Consistent Hashing.

        Pipelines:
          1. CKKS sequential — classification (baseline)
          2. CKKS sequential — regression (baseline)
          3. CKKS + cache — classification, 0% repeats (cache overhead only)
          4. CKKS + cache — classification, 50% repeats
          5. CKKS + cache — classification, 75% repeats
          6. CKKS + cache — regression, 50% repeats

        Args:
            n_samples: Number of test samples to use (None = all).
        Returns:
            dict with all metrics.
        """
        X = self.X_test[:n_samples] if n_samples else self.X_test
        y = self.y_test[:n_samples] if n_samples else self.y_test
        n = len(X)

        results = {"n_samples": n}

        # Plaintext baselines
        plain_clf = self.plaintext_predictions(X, "classification")
        plain_reg = self.plaintext_predictions(X, "regression")
        results["plaintext_clf_accuracy"] = np.mean(np.array(plain_clf) == y)

        # --- 1. CKKS Baseline — Classification ---
        print(f"[1/6] CKKS baseline classification on {n} samples...")
        ckks_clf_preds, ckks_clf_times = self.run_ckks_batch(X, "classification")
        results["ckks_clf"] = {
            "mean_encrypt_ms": np.mean(ckks_clf_times["encrypt_ms"]),
            "mean_inference_ms": np.mean(ckks_clf_times["inference_ms"]),
            "mean_decrypt_ms": np.mean(ckks_clf_times["decrypt_ms"]),
            "mean_total_ms": np.mean(ckks_clf_times["total_ms"]),
            "total_time_s": np.sum(ckks_clf_times["total_ms"]) / 1000,
            "accuracy": np.mean(np.array(ckks_clf_preds) == y),
            "parity_with_plain": np.mean(np.array(ckks_clf_preds) == np.array(plain_clf)),
        }

        # --- 2. CKKS Baseline — Regression ---
        print(f"[2/6] CKKS baseline regression on {n} samples...")
        ckks_reg_preds, ckks_reg_times = self.run_ckks_batch(X, "regression")
        results["ckks_reg"] = {
            "mean_encrypt_ms": np.mean(ckks_reg_times["encrypt_ms"]),
            "mean_inference_ms": np.mean(ckks_reg_times["inference_ms"]),
            "mean_decrypt_ms": np.mean(ckks_reg_times["decrypt_ms"]),
            "mean_total_ms": np.mean(ckks_reg_times["total_ms"]),
            "total_time_s": np.sum(ckks_reg_times["total_ms"]) / 1000,
            "mse": np.mean((np.array(ckks_reg_preds) - np.array(plain_reg)) ** 2),
        }

        # --- 3. CKKS + Cache — Classification, 0% repeats (overhead check) ---
        print(f"[3/6] CKKS + cache classification (0% repeats) on {n} samples...")
        ckks_c0_preds, ckks_c0_times, ckks_c0_cache = self.run_ckks_cached_batch(
            X, "classification", repeat_rate=0.0
        )
        results["ckks_clf_cached_0pct"] = {
            "mean_total_ms": np.mean(ckks_c0_times["total_ms"]),
            "total_time_s": np.sum(ckks_c0_times["total_ms"]) / 1000,
            "cache_hit_rate": ckks_c0_cache.hit_rate,
            "total_queries": len(ckks_c0_preds),
            "cache_hits": sum(ckks_c0_times["cache_hit"]),
            "cache_misses": len(ckks_c0_preds) - sum(ckks_c0_times["cache_hit"]),
        }

        # --- 4. CKKS + Cache — Classification, 50% repeats ---
        print(f"[4/6] CKKS + cache classification (50% repeats) on {n} samples...")
        ckks_c50_preds, ckks_c50_times, ckks_c50_cache = self.run_ckks_cached_batch(
            X, "classification", repeat_rate=0.5
        )
        results["ckks_clf_cached_50pct"] = {
            "mean_total_ms": np.mean(ckks_c50_times["total_ms"]),
            "total_time_s": np.sum(ckks_c50_times["total_ms"]) / 1000,
            "cache_hit_rate": ckks_c50_cache.hit_rate,
            "total_queries": len(ckks_c50_preds),
            "cache_hits": sum(ckks_c50_times["cache_hit"]),
            "cache_misses": len(ckks_c50_preds) - sum(ckks_c50_times["cache_hit"]),
        }

        # --- 5. CKKS + Cache — Classification, 75% repeats ---
        print(f"[5/6] CKKS + cache classification (75% repeats) on {n} samples...")
        ckks_c75_preds, ckks_c75_times, ckks_c75_cache = self.run_ckks_cached_batch(
            X, "classification", repeat_rate=0.75
        )
        results["ckks_clf_cached_75pct"] = {
            "mean_total_ms": np.mean(ckks_c75_times["total_ms"]),
            "total_time_s": np.sum(ckks_c75_times["total_ms"]) / 1000,
            "cache_hit_rate": ckks_c75_cache.hit_rate,
            "total_queries": len(ckks_c75_preds),
            "cache_hits": sum(ckks_c75_times["cache_hit"]),
            "cache_misses": len(ckks_c75_preds) - sum(ckks_c75_times["cache_hit"]),
        }

        # --- 6. CKKS + Cache — Regression, 50% repeats ---
        print(f"[6/6] CKKS + cache regression (50% repeats) on {n} samples...")
        ckks_cr_preds, ckks_cr_times, ckks_cr_cache = self.run_ckks_cached_batch(
            X, "regression", repeat_rate=0.5
        )
        results["ckks_reg_cached_50pct"] = {
            "mean_total_ms": np.mean(ckks_cr_times["total_ms"]),
            "total_time_s": np.sum(ckks_cr_times["total_ms"]) / 1000,
            "cache_hit_rate": ckks_cr_cache.hit_rate,
            "total_queries": len(ckks_cr_preds),
            "cache_hits": sum(ckks_cr_times["cache_hit"]),
            "cache_misses": len(ckks_cr_preds) - sum(ckks_cr_times["cache_hit"]),
        }

        return results


def format_results(results):
    """Pretty-print the comparison results."""
    lines = []
    lines.append("=" * 72)
    lines.append("  PRIVACYML — CKKS vs CKKS + BLOOM FILTER + CONSISTENT HASHING")
    lines.append("=" * 72)
    lines.append(f"  Dataset: Breast Cancer Wisconsin | Test samples: {results['n_samples']}")
    lines.append(f"  Plaintext classifier accuracy: {results['plaintext_clf_accuracy']:.4f}")
    lines.append("")

    # === Section 1: CKKS Baseline ===
    lines.append("-" * 72)
    lines.append("  CKKS BASELINE (no cache)")
    lines.append("-" * 72)
    ckks = results["ckks_clf"]
    lines.append(f"  {'Metric':<30} {'Classification':>18} {'Regression':>18}")
    lines.append(f"  {'─' * 30} {'─' * 18} {'─' * 18}")
    ckks_r = results["ckks_reg"]
    lines.append(f"  {'Encrypt (ms/query)':<30} {ckks['mean_encrypt_ms']:>18.2f} {ckks_r['mean_encrypt_ms']:>18.2f}")
    lines.append(f"  {'Inference (ms/query)':<30} {ckks['mean_inference_ms']:>18.2f} {ckks_r['mean_inference_ms']:>18.2f}")
    lines.append(f"  {'Decrypt (ms/query)':<30} {ckks['mean_decrypt_ms']:>18.2f} {ckks_r['mean_decrypt_ms']:>18.2f}")
    lines.append(f"  {'Total (ms/query)':<30} {ckks['mean_total_ms']:>18.2f} {ckks_r['mean_total_ms']:>18.2f}")
    lines.append(f"  {'Batch total (s)':<30} {ckks['total_time_s']:>18.2f} {ckks_r['total_time_s']:>18.2f}")
    lines.append(f"  {'Accuracy':<30} {ckks['accuracy']:>18.4f} {'—':>18}")
    lines.append(f"  {'Parity w/ plaintext':<30} {ckks['parity_with_plain']:>18.4f} {'—':>18}")
    lines.append(f"  {'MSE vs plaintext':<30} {'—':>18} {ckks_r['mse']:>18.6f}")

    # === Section 2: Cache effect at different repeat rates ===
    lines.append("")
    lines.append("-" * 72)
    lines.append("  CACHE EFFECT — Bloom Filter + Consistent Hashing (Classification)")
    lines.append("-" * 72)
    lines.append(f"  {'Metric':<28} {'0% repeat':>13} {'50% repeat':>13} {'75% repeat':>13}")
    lines.append(f"  {'─' * 28} {'─' * 13} {'─' * 13} {'─' * 13}")

    c0 = results["ckks_clf_cached_0pct"]
    c50 = results["ckks_clf_cached_50pct"]
    c75 = results["ckks_clf_cached_75pct"]

    lines.append(f"  {'Total queries':<28} {c0['total_queries']:>13} {c50['total_queries']:>13} {c75['total_queries']:>13}")
    lines.append(f"  {'Cache hits':<28} {c0['cache_hits']:>13} {c50['cache_hits']:>13} {c75['cache_hits']:>13}")
    lines.append(f"  {'Cache misses':<28} {c0['cache_misses']:>13} {c50['cache_misses']:>13} {c75['cache_misses']:>13}")
    lines.append(f"  {'Cache hit rate':<28} {c0['cache_hit_rate']:>12.2%} {c50['cache_hit_rate']:>12.2%} {c75['cache_hit_rate']:>12.2%}")
    lines.append(f"  {'Amortized (ms/query)':<28} {c0['mean_total_ms']:>13.2f} {c50['mean_total_ms']:>13.2f} {c75['mean_total_ms']:>13.2f}")
    lines.append(f"  {'Batch total (s)':<28} {c0['total_time_s']:>13.2f} {c50['total_time_s']:>13.2f} {c75['total_time_s']:>13.2f}")

    baseline_ms = ckks['mean_total_ms']
    s0 = baseline_ms / c0['mean_total_ms'] if c0['mean_total_ms'] > 0 else 0
    s50 = baseline_ms / c50['mean_total_ms'] if c50['mean_total_ms'] > 0 else 0
    s75 = baseline_ms / c75['mean_total_ms'] if c75['mean_total_ms'] > 0 else 0
    lines.append(f"  {'Speedup vs baseline':<28} {s0:>12.2f}x {s50:>12.2f}x {s75:>12.2f}x")

    # === Section 3: Regression with cache ===
    lines.append("")
    lines.append("-" * 72)
    lines.append("  CACHE EFFECT — Regression (50% repeats)")
    lines.append("-" * 72)
    cr = results["ckks_reg_cached_50pct"]
    reg_baseline = ckks_r['mean_total_ms']
    lines.append(f"  Total queries:       {cr['total_queries']}")
    lines.append(f"  Cache hit rate:      {cr['cache_hit_rate']:.2%}")
    lines.append(f"  Amortized (ms/query):{cr['mean_total_ms']:>10.2f}  (baseline: {reg_baseline:.2f})")
    if cr['mean_total_ms'] > 0:
        lines.append(f"  Speedup vs baseline: {reg_baseline / cr['mean_total_ms']:.2f}x")

    # === Section 4: Task reframing ===
    lines.append("")
    lines.append("-" * 72)
    lines.append("  TASK REFRAMING: Classification vs Regression")
    lines.append("-" * 72)
    ckks_clf_ms = ckks['mean_total_ms']
    ckks_reg_ms = ckks_r['mean_total_ms']
    savings = (ckks_clf_ms - ckks_reg_ms) / ckks_clf_ms * 100 if ckks_clf_ms > 0 else 0
    lines.append(f"  CKKS baseline:  clf={ckks_clf_ms:.2f}ms  reg={ckks_reg_ms:.2f}ms  savings={savings:.1f}%")
    lines.append(f"  CKKS + cache:   clf={c50['mean_total_ms']:.2f}ms  reg={cr['mean_total_ms']:.2f}ms")

    # === Section 5: Summary ===
    lines.append("")
    lines.append("-" * 72)
    lines.append("  SPEEDUP SUMMARY vs CKKS Baseline")
    lines.append("-" * 72)
    lines.append(f"  {'Pipeline':<40} {'ms/query':>12} {'Speedup':>12}")
    lines.append(f"  {'─' * 40} {'─' * 12} {'─' * 12}")
    lines.append(f"  {'CKKS baseline (classification)':<40} {baseline_ms:>12.2f} {'1.00x':>12}")
    lines.append(f"  {'CKKS + cache (0% repeats)':<40} {c0['mean_total_ms']:>12.2f} {s0:>11.2f}x")
    lines.append(f"  {'CKKS + cache (50% repeats)':<40} {c50['mean_total_ms']:>12.2f} {s50:>11.2f}x")
    lines.append(f"  {'CKKS + cache (75% repeats)':<40} {c75['mean_total_ms']:>12.2f} {s75:>11.2f}x")

    lines.append("")
    lines.append("=" * 72)
    return "\n".join(lines)
