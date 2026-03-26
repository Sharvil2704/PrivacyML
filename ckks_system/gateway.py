"""
Gateway / Query Orchestrator

Request flow for a record lookup:
  1. Bloom Filter  → fast encrypted membership check (skip if definitely absent)
  2. LRU Cache     → O(1) hit → decrypt → return
  3. CKKS Store    → decrypt batch → populate cache → return

This mimics a tiered architecture:
  BloomFilter ≈ L0 (gateway routing)
  LRU Cache   ≈ L1 (hot data, Redis-like)
  CKKSStore   ≈ L2 (cold encrypted store, e.g., disk / object storage)
"""

import time
from typing import Any

from bloom_filter import EncryptedBloomFilter
from redis_cache  import EncryptedLRUCache


class Gateway:
    def __init__(
        self,
        store,                        # CKKSStore or CompressedCKKSStore
        cache:  EncryptedLRUCache,
        bloom:  EncryptedBloomFilter,
    ):
        self.store = store
        self.cache = cache
        self.bloom = bloom

        self._bloom_rejects: int = 0
        self._cache_hits:    int = 0
        self._store_hits:    int = 0
        self._not_found:     int = 0
        self._query_times:   list[float] = []

    def query(
        self,
        record_id: str,
        use_bloom: bool = True,
        use_cache: bool = True,
    ) -> dict[str, float] | None:
        """
        Look up *record_id*.  Returns decrypted record dict or None.
        """
        t0 = time.perf_counter()

        # ── Layer 0: Bloom filter gate ────────────────────────────────────
        if use_bloom:
            if not self.bloom.maybe_contains(record_id, use_encrypted=True):
                self._bloom_rejects += 1
                self._query_times.append(time.perf_counter() - t0)
                return None

        # ── Layer 1: LRU cache ────────────────────────────────────────────
        if use_cache:
            result = self.cache.get(record_id)
            if result is not None:
                self._cache_hits += 1
                self._query_times.append(time.perf_counter() - t0)
                return result

        # ── Layer 2: Encrypted store ──────────────────────────────────────
        result = self.store.get_record(record_id)
        if result is None:
            self._not_found += 1
            self._query_times.append(time.perf_counter() - t0)
            return None

        self._store_hits += 1
        if use_cache:
            self.cache.put(record_id, result)

        self._query_times.append(time.perf_counter() - t0)
        return result

    def query_batch(
        self,
        record_ids: list[str],
        use_bloom: bool = True,
        use_cache: bool = True,
    ) -> dict[str, dict[str, float] | None]:
        """Query multiple records; returns {record_id: result}."""
        return {rid: self.query(rid, use_bloom=use_bloom, use_cache=use_cache)
                for rid in record_ids}

    def stats(self) -> dict[str, Any]:
        import numpy as np
        qt = self._query_times
        arr = np.array(qt) * 1000 if qt else None
        total_queries = len(qt)
        return {
            "total_queries":    total_queries,
            "bloom_rejects":    self._bloom_rejects,
            "cache_hits":       self._cache_hits,
            "store_hits":       self._store_hits,
            "not_found":        self._not_found,
            "cache_hit_rate":   round(self._cache_hits / max(1, total_queries), 4),
            "mean_query_ms":    round(float(arr.mean()), 3) if arr is not None else 0,
            "median_query_ms":  round(float(np.median(arr)), 3) if arr is not None else 0,
            "p95_query_ms":     round(float(np.percentile(arr, 95)), 3) if arr is not None else 0,
            "min_query_ms":     round(float(arr.min()), 3) if arr is not None else 0,
            "max_query_ms":     round(float(arr.max()), 3) if arr is not None else 0,
        }
