"""
CKKS Encrypted Column Store with batch encryption/decryption.

Design:
  - Each numeric column is split into fixed-size BATCHES.
  - Each batch is encrypted as a single CKKS vector ciphertext.
  - Metadata (record_id index, column names, batch map) is stored plaintext.
  - Row-level access decrypts only the relevant batch(es).
"""

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import tenseal as ts


# ── CKKS context parameters ──────────────────────────────────────────────────

def build_context(
    poly_modulus_degree: int = 16_384,
    coeff_mod_bit_sizes: list[int] | None = None,
    global_scale: float = 2**40,
) -> ts.Context:
    """
    Build a TenSEAL CKKS context.

    poly_modulus_degree=16384 → slot capacity = 8 192 values per ciphertext.
    coeff_mod_bit_sizes controls the multiplicative depth.
    """
    if coeff_mod_bit_sizes is None:
        # depth-3 ladder — enough for our use case
        coeff_mod_bit_sizes = [60, 40, 40, 40, 60]

    ctx = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=poly_modulus_degree,
        coeff_mod_bit_sizes=coeff_mod_bit_sizes,
    )
    ctx.global_scale = global_scale
    ctx.generate_galois_keys()   # needed for rotation / sum ops
    slot_count = poly_modulus_degree // 2
    return ctx, slot_count


# ── Core batch store ─────────────────────────────────────────────────────────

@dataclass
class EncryptedBatch:
    """One CKKS ciphertext covering `size` row values for a single column."""
    column: str
    batch_idx: int
    row_start: int
    row_end: int                       # exclusive
    size: int                          # actual number of values (≤ slot_count)
    ciphertext_bytes: bytes = field(repr=False)


class CKKSStore:
    """
    Column-oriented encrypted store.

    Usage:
        store = CKKSStore(ctx, batch_size=4096)
        store.encrypt_dataframe(df)
        record = store.get_record("REC-00000042")
    """

    def __init__(self, ctx: ts.Context, batch_size: int = 4_096, slot_count: int = 8_192):
        self.ctx = ctx
        self.batch_size = min(batch_size, slot_count)
        self._batches: dict[str, list[EncryptedBatch]] = {}   # column → batches
        self._id_to_row: dict[str, int] = {}                  # record_id → row idx
        self._columns: list[str] = []
        self._n_rows: int = 0

        # Stats
        self.stats: dict[str, Any] = {}

    # ── Encryption ────────────────────────────────────────────────────────────

    def encrypt_dataframe(self, df: pd.DataFrame, id_col: str = "record_id") -> None:
        """Encrypt all numeric columns in *df* in batches."""
        self._id_to_row = {rid: i for i, rid in enumerate(df[id_col])}
        self._n_rows = len(df)
        numeric_cols = [c for c in df.columns if c != id_col and pd.api.types.is_numeric_dtype(df[c])]
        self._columns = numeric_cols

        n_batches_per_col = math.ceil(self._n_rows / self.batch_size)
        total_batches = len(numeric_cols) * n_batches_per_col

        t0 = time.perf_counter()
        encrypted_count = 0
        total_bytes = 0

        for col in numeric_cols:
            col_values = df[col].to_numpy(dtype=float)
            col_batches: list[EncryptedBatch] = []

            for b in range(n_batches_per_col):
                row_start = b * self.batch_size
                row_end   = min(row_start + self.batch_size, self._n_rows)
                chunk     = col_values[row_start:row_end].tolist()

                enc_vec   = ts.ckks_vector(self.ctx, chunk)
                raw_bytes = enc_vec.serialize()
                total_bytes += len(raw_bytes)

                col_batches.append(EncryptedBatch(
                    column=col,
                    batch_idx=b,
                    row_start=row_start,
                    row_end=row_end,
                    size=len(chunk),
                    ciphertext_bytes=raw_bytes,
                ))
                encrypted_count += 1

            self._batches[col] = col_batches

        elapsed = time.perf_counter() - t0
        self.stats["encrypt_time_s"]       = round(elapsed, 4)
        self.stats["total_ciphertexts"]    = encrypted_count
        self.stats["total_encrypted_bytes"] = total_bytes
        self.stats["batches_per_column"]   = n_batches_per_col
        self.stats["columns_encrypted"]    = len(numeric_cols)
        self.stats["rows"]                 = self._n_rows

    # ── Decryption helpers ────────────────────────────────────────────────────

    def _decrypt_batch(self, eb: EncryptedBatch) -> list[float]:
        vec = ts.ckks_vector_from(self.ctx, eb.ciphertext_bytes)
        return vec.decrypt()[:eb.size]

    def decrypt_column(self, column: str) -> np.ndarray:
        """Decrypt a full column — benchmarking helper."""
        if column not in self._batches:
            raise KeyError(column)
        values: list[float] = []
        for eb in self._batches[column]:
            values.extend(self._decrypt_batch(eb))
        return np.array(values)

    def get_record(self, record_id: str) -> dict[str, float] | None:
        """Return one decrypted row as {column: value}."""
        row_idx = self._id_to_row.get(record_id)
        if row_idx is None:
            return None

        batch_idx  = row_idx // self.batch_size
        offset     = row_idx % self.batch_size
        record: dict[str, float] = {}

        for col in self._columns:
            eb = self._batches[col][batch_idx]
            decrypted = self._decrypt_batch(eb)
            record[col] = decrypted[offset]

        return record

    # ── Batch decryption benchmark ────────────────────────────────────────────

    def benchmark_decrypt_all(self) -> dict[str, Any]:
        """Decrypt every ciphertext; return timing stats."""
        times: list[float] = []
        for col, batches in self._batches.items():
            for eb in batches:
                t0 = time.perf_counter()
                self._decrypt_batch(eb)
                times.append(time.perf_counter() - t0)

        arr = np.array(times)
        return {
            "total_decrypt_time_s": round(arr.sum(), 4),
            "mean_batch_ms":        round(arr.mean() * 1000, 3),
            "median_batch_ms":      round(float(np.median(arr)) * 1000, 3),
            "p95_batch_ms":         round(float(np.percentile(arr, 95)) * 1000, 3),
            "min_batch_ms":         round(arr.min() * 1000, 3),
            "max_batch_ms":         round(arr.max() * 1000, 3),
            "total_batches":        len(times),
        }

    # ── Info ──────────────────────────────────────────────────────────────────

    @property
    def columns(self) -> list[str]:
        return list(self._columns)

    @property
    def n_rows(self) -> int:
        return self._n_rows

    def __len__(self) -> int:
        return self._n_rows
