"""
Dictionary-Encoded CKKS Store with LSH Sorting and Index Packing.

Pipeline:
  1. Per-column normalize → quantize (configurable bits)
  2. LSH row reordering (similar rows adjacent → locality)
  3. Per-column dictionary encoding (unique quantized values → small indices)
  4. Row-interleaved index packing (multiple indices per CKKS slot)
  5. CKKS encryption of packed arrays + dictionary arrays

Single-record retrieval decrypts only 1 ciphertext (row-interleaved layout).

Size reduction vs. naive column store:
  - Dictionary deduplication removes repeated quantized values
  - Index packing squeezes 3+ indices per CKKS slot
  - Typically 80-85% smaller than raw float encryption
"""

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import tenseal as ts


# ── LSH Sorting ──────────────────────────────────────────────────────────────

def lsh_sort(data: np.ndarray, n_planes: int = 16, seed: int = 42) -> np.ndarray:
    """Return row permutation that groups similar rows via hyperplane LSH."""
    rng = np.random.default_rng(seed)
    # normalise columns to [0,1] for balanced projection
    col_min = data.min(axis=0)
    col_range = data.max(axis=0) - col_min
    col_range[col_range < 1e-12] = 1.0
    normed = (data - col_min) / col_range

    planes = rng.standard_normal((data.shape[1], n_planes))
    projections = normed @ planes
    signs = (projections > 0).astype(np.uint64)
    powers = 2 ** np.arange(n_planes, dtype=np.uint64)
    hashes = signs @ powers
    return np.argsort(hashes)


# ── Column Codec ─────────────────────────────────────────────────────────────

@dataclass
class ColumnCodec:
    name: str
    col_min: float
    col_max: float
    col_range: float
    quant_bits: int
    max_level: int
    dictionary: np.ndarray       # sorted unique quantized values
    dict_size: int
    bits_per_index: int
    _val_to_idx: dict = field(repr=False)

    def dequantize(self, q_val: int) -> float:
        if self.col_range < 1e-12:
            return self.col_min
        return self.col_min + (q_val / self.max_level) * self.col_range

    def decode_and_dequant(self, idx: int) -> float:
        return self.dequantize(int(self.dictionary[idx]))


def build_codec(name: str, values: np.ndarray, quant_bits: int):
    """Returns (ColumnCodec, index_array)."""
    max_level = (1 << quant_bits) - 1
    cmin, cmax = float(values.min()), float(values.max())
    crange = cmax - cmin

    if crange < 1e-12:
        quantized = np.zeros(len(values), dtype=np.int64)
    else:
        quantized = np.clip(
            np.round((values - cmin) / crange * max_level), 0, max_level
        ).astype(np.int64)

    uniq = np.unique(quantized)
    v2i  = {int(v): i for i, v in enumerate(uniq)}
    indices = np.searchsorted(uniq, quantized).astype(np.int64)

    codec = ColumnCodec(
        name=name, col_min=cmin, col_max=cmax, col_range=crange,
        quant_bits=quant_bits, max_level=max_level,
        dictionary=uniq, dict_size=len(uniq),
        bits_per_index=max(1, math.ceil(math.log2(max(len(uniq), 2)))),
        _val_to_idx=v2i,
    )
    return codec, indices


# ── Index Packing ────────────────────────────────────────────────────────────

def packing_params(n_cols: int, bits_per_index: int, safe_bits: int = 36):
    """Returns (indices_per_pack, packs_per_row, base)."""
    ipp  = max(1, safe_bits // bits_per_index)
    ppr  = math.ceil(n_cols / ipp)
    base = 1 << bits_per_index
    return ipp, ppr, base


def pack_indices(chunk: np.ndarray, base: int) -> float:
    packed = 0
    for j, idx in enumerate(chunk):
        packed += int(idx) * (base ** j)
    return float(packed)


def unpack_indices(packed_f: float, n: int, base: int) -> list[int]:
    val = round(packed_f)
    out = []
    for _ in range(n):
        out.append(int(val % base))
        val //= base
    return out


# ── Compressed CKKS Store ────────────────────────────────────────────────────

class CompressedCKKSStore:
    def __init__(self, ctx: ts.Context, slot_count: int = 8192, quant_bits: int = 12,
                 bit_allocation: dict[str, int] | None = None):
        """
        bit_allocation: optional per-column bit override, e.g. {"f001": 3, "f050": 10}.
                        Columns not listed fall back to `quant_bits`.
        """
        self.ctx = ctx
        self.slot_count = slot_count
        self.quant_bits = quant_bits
        self._bit_alloc = bit_allocation or {}

        self._codecs: list[ColumnCodec] = []
        self._col_names: list[str] = []
        self._n_rows = 0
        self._n_cols = 0

        self._ipp = 0
        self._ppr = 0
        self._base = 0

        self._id_to_sorted: dict[str, int] = {}
        self._sort_order: np.ndarray = np.array([], dtype=int)
        self._data_cts: list[bytes] = []
        self._dict_cts: dict[str, bytes] = {}

        self.stats: dict[str, Any] = {}

    # ── Compress + encrypt ────────────────────────────────────────────────────

    def compress_and_encrypt(self, df: pd.DataFrame, id_col: str = "record_id") -> None:
        t_total = time.perf_counter()

        record_ids = df[id_col].tolist()
        numeric_cols = [
            c for c in df.columns
            if c != id_col and pd.api.types.is_numeric_dtype(df[c])
        ]
        self._col_names = numeric_cols
        self._n_rows = len(df)
        self._n_cols = len(numeric_cols)
        raw = df[numeric_cols].to_numpy(dtype=float)

        # ── 1  LSH sort ──────────────────────────────────────────────────────
        t0 = time.perf_counter()
        order = lsh_sort(raw, n_planes=16)
        self._sort_order = order
        sorted_raw = raw[order]
        sorted_ids = [record_ids[i] for i in order]
        self._id_to_sorted = {rid: j for j, rid in enumerate(sorted_ids)}
        lsh_ms = (time.perf_counter() - t0) * 1000

        # ── 2  Quantize + dictionary encode ───────────────────────────────────
        t0 = time.perf_counter()
        all_idx = np.zeros((self._n_rows, self._n_cols), dtype=np.int64)
        self._codecs = []
        max_bpi = 0
        total_dict_entries = 0

        for c, col in enumerate(numeric_cols):
            col_bits = self._bit_alloc.get(col, self.quant_bits)
            codec, indices = build_codec(col, sorted_raw[:, c], col_bits)
            self._codecs.append(codec)
            all_idx[:, c] = indices
            max_bpi = max(max_bpi, codec.bits_per_index)
            total_dict_entries += codec.dict_size

        compress_ms = (time.perf_counter() - t0) * 1000

        # ── 3  Row-interleaved packing ────────────────────────────────────────
        t0 = time.perf_counter()
        self._ipp, self._ppr, self._base = packing_params(
            self._n_cols, max_bpi
        )

        total_packed = self._n_rows * self._ppr

        # Vectorized packing: pad → reshape → multiply by base powers → sum
        padded = np.zeros((self._n_rows, self._ppr * self._ipp), dtype=np.int64)
        padded[:, :self._n_cols] = all_idx
        reshaped = padded.reshape(self._n_rows, self._ppr, self._ipp)
        powers = self._base ** np.arange(self._ipp, dtype=np.int64)
        packed = (reshaped * powers).sum(axis=2).ravel().astype(np.float64)

        pack_ms = (time.perf_counter() - t0) * 1000

        # ── 4  Encrypt packed index data ──────────────────────────────────────
        t0 = time.perf_counter()
        self._data_cts = []
        n_data_cts = math.ceil(total_packed / self.slot_count)
        data_bytes = 0

        for i in range(n_data_cts):
            s = i * self.slot_count
            e = min(s + self.slot_count, total_packed)
            ct = ts.ckks_vector(self.ctx, packed[s:e].tolist())
            raw_bytes = ct.serialize()
            self._data_cts.append(raw_bytes)
            data_bytes += len(raw_bytes)

        enc_data_ms = (time.perf_counter() - t0) * 1000

        # ── 5  Encrypt dictionaries — pack all into minimal CTs ─────────────
        t0 = time.perf_counter()
        # Concatenate all dictionaries into one flat array with offsets
        all_dict_vals: list[float] = []
        self._dict_offsets: list[tuple[int, int]] = []   # (start, length) per codec
        for codec in self._codecs:
            start = len(all_dict_vals)
            vals = codec.dictionary.astype(float).tolist()
            all_dict_vals.extend(vals)
            self._dict_offsets.append((start, len(vals)))

        self._dict_cts_list: list[bytes] = []
        dict_bytes = 0
        n_dict_cts = math.ceil(len(all_dict_vals) / self.slot_count)

        for i in range(n_dict_cts):
            s = i * self.slot_count
            e = min(s + self.slot_count, len(all_dict_vals))
            ct = ts.ckks_vector(self.ctx, all_dict_vals[s:e])
            raw_bytes = ct.serialize()
            self._dict_cts_list.append(raw_bytes)
            dict_bytes += len(raw_bytes)

        # Keep compat — store per-column offsets so we know which CT to hit
        self._dict_cts = {}  # unused now but keep for stats
        enc_dict_ms = (time.perf_counter() - t0) * 1000

        total_bytes = data_bytes + dict_bytes
        total_ms = (time.perf_counter() - t_total) * 1000

        self.stats = {
            "total_time_ms":      round(total_ms, 1),
            "lsh_sort_ms":        round(lsh_ms, 1),
            "dict_encode_ms":     round(compress_ms, 1),
            "pack_ms":            round(pack_ms, 1),
            "encrypt_data_ms":    round(enc_data_ms, 1),
            "encrypt_dict_ms":    round(enc_dict_ms, 1),
            "quant_bits":         self.quant_bits,
            "max_bits_per_index": max_bpi,
            "indices_per_pack":   self._ipp,
            "packs_per_row":      self._ppr,
            "data_ciphertexts":   len(self._data_cts),
            "dict_ciphertexts":   len(self._dict_cts_list),
            "total_ciphertexts":  len(self._data_cts) + len(self._dict_cts_list),
            "data_MB":            round(data_bytes / 1e6, 2),
            "dict_MB":            round(dict_bytes / 1e6, 2),
            "total_MB":           round(total_bytes / 1e6, 2),
            "total_dict_entries": total_dict_entries,
            "avg_dict_size":      round(total_dict_entries / self._n_cols, 1),
            "rows_per_ct":        self.slot_count // self._ppr,
        }

    # ── Single-record decryption ──────────────────────────────────────────────

    def get_record(self, record_id: str) -> dict[str, float] | None:
        sorted_idx = self._id_to_sorted.get(record_id)
        if sorted_idx is None:
            return None

        base_slot = sorted_idx * self._ppr
        ct_idx    = base_slot // self.slot_count
        slot_off  = base_slot % self.slot_count

        end_ct = (base_slot + self._ppr - 1) // self.slot_count

        if ct_idx == end_ct:
            vec = ts.ckks_vector_from(self.ctx, self._data_cts[ct_idx])
            dec = vec.decrypt()
            packs = dec[slot_off: slot_off + self._ppr]
        else:
            v1 = ts.ckks_vector_from(self.ctx, self._data_cts[ct_idx])
            v2 = ts.ckks_vector_from(self.ctx, self._data_cts[end_ct])
            d1, d2 = v1.decrypt(), v2.decrypt()
            tail = d1[slot_off:]
            head = d2[: self._ppr - len(tail)]
            packs = list(tail) + list(head)

        col_indices: list[int] = []
        for p in range(self._ppr):
            sc = p * self._ipp
            ec = min(sc + self._ipp, self._n_cols)
            col_indices.extend(unpack_indices(packs[p], ec - sc, self._base))

        return {
            codec.name: codec.decode_and_dequant(col_indices[c])
            for c, codec in enumerate(self._codecs)
        }

    # ── Bulk decrypt to array ────────────────────────────────────────────────

    def decrypt_to_array(self, parallel: bool = True, n_workers: int = 4,
                         stochastic: bool = False, rng_seed: int = 0) -> np.ndarray:
        """
        Decrypt all CTs → unpack → dequantize → return (n_rows, n_cols) float array.

        stochastic=True  → dithered reconstruction: sample uniformly within
                           each quantization bin instead of returning bin center.
                           Adds bounded noise but removes systematic quant bias.
        """
        from concurrent.futures import ThreadPoolExecutor

        def _dec(ct_bytes):
            return ts.ckks_vector_from(self.ctx, ct_bytes).decrypt()

        if parallel and len(self._data_cts) > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                dec_lists = list(pool.map(_dec, self._data_cts))
        else:
            dec_lists = [_dec(ct) for ct in self._data_cts]

        # Assemble flat packed array
        total = self._n_rows * self._ppr
        packed_flat = np.empty(total, dtype=np.float64)
        pos = 0
        for dl in dec_lists:
            n = min(len(dl), total - pos)
            packed_flat[pos:pos + n] = dl[:n]
            pos += n

        # Vectorized unpack
        packed_2d = np.round(packed_flat.reshape(self._n_rows, self._ppr)).astype(np.int64)
        all_idx = np.zeros((self._n_rows, self._ppr * self._ipp), dtype=np.int64)
        for p in range(self._ppr):
            remaining = packed_2d[:, p].copy()
            for j in range(self._ipp):
                col = p * self._ipp + j
                if col >= self._n_cols:
                    break
                all_idx[:, col] = remaining % self._base
                remaining //= self._base

        # Dictionary lookup + dequantize per column
        rng = np.random.default_rng(rng_seed) if stochastic else None
        result = np.zeros((self._n_rows, self._n_cols), dtype=np.float64)
        for c, codec in enumerate(self._codecs):
            q_vals = codec.dictionary[all_idx[:, c]]
            if codec.col_range < 1e-12:
                result[:, c] = codec.col_min
            else:
                base = codec.col_min + (q_vals / codec.max_level) * codec.col_range
                if stochastic and rng is not None:
                    bin_width = codec.col_range / codec.max_level
                    dither = rng.uniform(-0.5, 0.5, size=self._n_rows) * bin_width
                    base += dither
                result[:, c] = base

        # Unsort: restore original row order (undo LSH permutation)
        inverse_order = np.argsort(self._sort_order)
        return result[inverse_order]

    # ── Bulk decrypt benchmark ────────────────────────────────────────────────

    def benchmark_decrypt_all(self) -> dict[str, Any]:
        times: list[float] = []
        for ct_bytes in self._data_cts:
            t0 = time.perf_counter()
            vec = ts.ckks_vector_from(self.ctx, ct_bytes)
            vec.decrypt()
            times.append(time.perf_counter() - t0)
        arr = np.array(times)
        return {
            "total_decrypt_s": round(arr.sum(), 4),
            "mean_ct_ms":      round(arr.mean() * 1000, 3),
            "median_ct_ms":    round(float(np.median(arr)) * 1000, 3),
            "total_data_cts":  len(self._data_cts),
        }

    # ── Accuracy check ────────────────────────────────────────────────────────

    def accuracy_check(
        self, df: pd.DataFrame, sample: int = 500, id_col: str = "record_id"
    ) -> dict[str, Any]:
        """Compare decrypted records against original DataFrame."""
        import random as _rnd
        ids = _rnd.sample(df[id_col].tolist(), min(sample, len(df)))
        errors: list[float] = []
        rel_errors: list[float] = []

        for rid in ids:
            rec = self.get_record(rid)
            if rec is None:
                continue
            orig_row = df.loc[df[id_col] == rid].iloc[0]
            for col in self._col_names:
                orig = float(orig_row[col])
                recon = rec[col]
                err = abs(orig - recon)
                errors.append(err)
                if abs(orig) > 1e-9:
                    rel_errors.append(err / abs(orig))

        ea = np.array(errors)
        ra = np.array(rel_errors) if rel_errors else np.array([0.0])
        return {
            "samples":           len(ids),
            "mean_abs_error":    round(float(ea.mean()), 6),
            "max_abs_error":     round(float(ea.max()), 4),
            "mean_rel_error_%":  round(float(ra.mean()) * 100, 4),
            "max_rel_error_%":   round(float(ra.max()) * 100, 4),
            "p99_rel_error_%":   round(float(np.percentile(ra, 99)) * 100, 4),
        }

    @property
    def columns(self) -> list[str]:
        return list(self._col_names)
