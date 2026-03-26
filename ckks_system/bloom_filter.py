"""
Encrypted Bloom Filter backed by a CKKS bit-vector.

Architecture:
  - A standard Bloom filter maintains a bit-array B of length m.
  - Here B is stored as a CKKS vector of floats (0.0 / 1.0).
  - Membership check: client queries k hash positions → decrypts the
    relevant slots to check.  (For a local-only store this is equivalent
    to a standard Bloom filter but the ciphertext can be sent to an
    untrusted party who cannot read individual bits.)
  - The encrypted bit-array is refreshed (re-encrypted) whenever the
    in-memory shadow copy changes.

False-positive rate: ≈ (1 - e^(-kn/m))^k  for n insertions.
"""

import hashlib
import math
import time
from typing import Sequence

import numpy as np
import tenseal as ts


def _optimal_params(n: int, fpr: float) -> tuple[int, int]:
    """Return (m, k) — bit-array size and number of hash functions."""
    m = max(1, math.ceil(-n * math.log(fpr) / (math.log(2) ** 2)))
    k = max(1, round((m / n) * math.log(2)))
    return m, k


def _hash_positions(item: str, k: int, m: int) -> list[int]:
    """Deterministic k hash positions in [0, m) using double hashing."""
    h1 = int(hashlib.sha256(item.encode()).hexdigest(), 16)
    h2 = int(hashlib.sha3_256(item.encode()).hexdigest(), 16)
    return [(h1 + i * h2) % m for i in range(k)]


class EncryptedBloomFilter:
    """
    Bloom filter whose bit-array is stored as a CKKS ciphertext.

    Parameters
    ----------
    ctx         : TenSEAL CKKS context (must have galois keys).
    capacity    : Expected maximum number of items.
    fpr         : Desired false-positive rate (0 < fpr < 1).
    """

    def __init__(self, ctx: ts.Context, capacity: int = 100_000, fpr: float = 0.01,
                 slot_count: int = 8_192):
        self.ctx = ctx
        self.capacity = capacity
        self.fpr = fpr

        # The CKKS slot limit constrains how large m can be per ciphertext.
        slot_limit = slot_count  # e.g. 8192 for degree=16384

        raw_m, self.k = _optimal_params(capacity, fpr)

        # Split across multiple ciphertexts if m > slot_limit
        self._m_per_ct   = slot_limit
        self._num_ct     = math.ceil(raw_m / slot_limit)
        self.m           = self._num_ct * self._m_per_ct   # rounded up

        # Shadow plain bit-array (kept in sync with encrypted version)
        self._bits: np.ndarray = np.zeros(self.m, dtype=float)
        self._count: int = 0

        # Encrypted bit-array (list of ciphertexts, one per chunk)
        self._enc_chunks: list[bytes] = []
        self._dirty: bool = True      # need re-encrypt?

        # Timing stats
        self.stats: dict[str, float] = {}

        self._reencrypt()

    # ── Internal ──────────────────────────────────────────────────────────────

    def _reencrypt(self) -> None:
        t0 = time.perf_counter()
        chunks: list[bytes] = []
        for i in range(self._num_ct):
            start = i * self._m_per_ct
            chunk = self._bits[start: start + self._m_per_ct].tolist()
            enc   = ts.ckks_vector(self.ctx, chunk)
            chunks.append(enc.serialize())
        self._enc_chunks = chunks
        self._dirty = False
        self.stats["last_reencrypt_ms"] = round((time.perf_counter() - t0) * 1000, 3)

    def _decrypt_position(self, pos: int) -> float:
        """Decrypt a single bit position (approximate — rounds to nearest)."""
        ct_idx   = pos // self._m_per_ct
        slot_idx = pos % self._m_per_ct
        vec = ts.ckks_vector_from(self.ctx, self._enc_chunks[ct_idx])
        val = vec.decrypt()[slot_idx]
        return val

    # ── Public API ────────────────────────────────────────────────────────────

    def add(self, item: str) -> None:
        """Insert *item* into the filter."""
        for pos in _hash_positions(item, self.k, self.m):
            self._bits[pos] = 1.0
        self._count += 1
        self._dirty = True

    def add_batch(self, items: Sequence[str]) -> None:
        """Insert many items, then re-encrypt once."""
        for item in items:
            for pos in _hash_positions(item, self.k, self.m):
                self._bits[pos] = 1.0
        self._count += len(items)
        self._dirty = True
        self._reencrypt()

    def maybe_contains(self, item: str, use_encrypted: bool = True) -> bool:
        """
        Return True if *item* is probably in the set, False if definitely not.

        use_encrypted=True  → decrypt bit positions from CKKS ciphertext
        use_encrypted=False → fast plaintext shadow check (for benchmarking)
        """
        positions = _hash_positions(item, self.k, self.m)

        if use_encrypted:
            if self._dirty:
                self._reencrypt()
            for pos in positions:
                val = self._decrypt_position(pos)
                if round(val) < 1:      # CKKS is approximate — round
                    return False
            return True
        else:
            return all(self._bits[p] >= 0.5 for p in positions)

    def flush(self) -> None:
        """Force re-encryption of the bit array."""
        self._reencrypt()

    # ── Stats ─────────────────────────────────────────────────────────────────

    @property
    def count(self) -> int:
        return self._count

    @property
    def fill_ratio(self) -> float:
        return float(self._bits.sum()) / self.m

    @property
    def encrypted_size_bytes(self) -> int:
        return sum(len(c) for c in self._enc_chunks)

    def info(self) -> dict:
        return {
            "capacity":         self.capacity,
            "fpr_target":       self.fpr,
            "bit_array_size_m": self.m,
            "hash_functions_k": self.k,
            "num_ciphertexts":  self._num_ct,
            "items_inserted":   self._count,
            "fill_ratio":       round(self.fill_ratio, 4),
            "enc_size_bytes":   self.encrypted_size_bytes,
        }
