"""
Encrypted LRU cache — simulates a Redis-like in-memory store where every
cached value is a CKKS ciphertext (bytes), never plaintext.

The cache stores:
  key  : record_id string
  value: dict[column → ciphertext_bytes]

On a cache hit the ciphertexts are decrypted to serve the caller.
On a cache miss the caller must fill the cache via `put`.
"""

import time
from collections import OrderedDict
from typing import Any

import tenseal as ts


class EncryptedLRUCache:
    """
    Fixed-capacity LRU cache where values are CKKS ciphertexts.

    Parameters
    ----------
    ctx      : TenSEAL CKKS context (for decrypt on hit).
    capacity : Maximum number of records to hold.
    """

    def __init__(self, ctx: ts.Context, capacity: int = 512):
        self.ctx      = ctx
        self.capacity = capacity
        self._store: OrderedDict[str, dict[str, bytes]] = OrderedDict()

        # counters
        self._hits:   int = 0
        self._misses: int = 0
        self._evictions: int = 0

        # timing
        self._total_enc_ms:   float = 0.0
        self._total_dec_ms:   float = 0.0

    # ── Encrypt one record and store it ──────────────────────────────────────

    def put(self, record_id: str, record: dict[str, float]) -> None:
        """
        Encrypt *record* (plain floats) and store in cache.

        All column values are packed into a SINGLE CKKS vector ciphertext
        (one encrypt call per record) for efficiency.
        The column name ordering is stored alongside the ciphertext.
        """
        t0 = time.perf_counter()
        columns = list(record.keys())
        values  = [record[c] for c in columns]
        enc_vec = ts.ckks_vector(self.ctx, values)
        payload: dict[str, bytes | list] = {
            "_columns":    columns,          # plaintext metadata
            "_ciphertext": enc_vec.serialize(),
        }
        self._total_enc_ms += (time.perf_counter() - t0) * 1000

        if record_id in self._store:
            self._store.move_to_end(record_id)
        self._store[record_id] = payload

        if len(self._store) > self.capacity:
            self._store.popitem(last=False)   # evict LRU
            self._evictions += 1

    def put_encrypted(self, record_id: str, payload: dict) -> None:
        """Store an already-packed payload (must contain _columns/_ciphertext)."""
        if record_id in self._store:
            self._store.move_to_end(record_id)
        self._store[record_id] = payload

        if len(self._store) > self.capacity:
            self._store.popitem(last=False)
            self._evictions += 1

    # ── Retrieve and decrypt ──────────────────────────────────────────────────

    def get(self, record_id: str) -> dict[str, float] | None:
        """Return decrypted record dict or None on miss."""
        if record_id not in self._store:
            self._misses += 1
            return None

        self._store.move_to_end(record_id)  # refresh LRU
        self._hits += 1

        payload = self._store[record_id]
        t0 = time.perf_counter()
        columns = payload["_columns"]
        vec     = ts.ckks_vector_from(self.ctx, payload["_ciphertext"])
        values  = vec.decrypt()
        plain   = {col: values[i] for i, col in enumerate(columns)}
        self._total_dec_ms += (time.perf_counter() - t0) * 1000

        return plain

    # ── Invalidation ─────────────────────────────────────────────────────────

    def invalidate(self, record_id: str) -> bool:
        if record_id in self._store:
            del self._store[record_id]
            return True
        return False

    def clear(self) -> None:
        self._store.clear()

    # ── Introspection ─────────────────────────────────────────────────────────

    def __contains__(self, record_id: str) -> bool:
        return record_id in self._store

    def __len__(self) -> int:
        return len(self._store)

    @property
    def hit_rate(self) -> float:
        total = self._hits + self._misses
        return self._hits / total if total else 0.0

    def stats(self) -> dict[str, Any]:
        return {
            "capacity":         self.capacity,
            "current_size":     len(self._store),
            "hits":             self._hits,
            "misses":           self._misses,
            "evictions":        self._evictions,
            "hit_rate":         round(self.hit_rate, 4),
            "total_enc_ms":     round(self._total_enc_ms, 2),
            "total_dec_ms":     round(self._total_dec_ms, 2),
            "avg_enc_ms":       round(self._total_enc_ms / max(1, len(self._store)), 3),
            "avg_dec_ms":       round(self._total_dec_ms / max(1, self._hits), 3),
        }
