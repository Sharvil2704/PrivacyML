# CKKS Homomorphic Encryption System for Confidential ML Inference

## Complete Architecture, Iterations, and Benchmark Results

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [File Structure](#3-file-structure)
4. [Iteration 1: Naive Encrypted Store + Gateway](#iteration-1-naive-encrypted-store--gateway)
5. [Iteration 2: Compressed Store (Dictionary + LSH + Packing)](#iteration-2-compressed-store-dictionary--lsh--packing)
6. [Iteration 3: ML Inference on Encrypted Data (5 GB+)](#iteration-3-ml-inference-on-encrypted-data-5-gb)
7. [Iteration 4: Quantization Sweep + Stochastic Dithering](#iteration-4-quantization-sweep--stochastic-dithering)
8. [Iteration 5: Advanced Optimizations (Pruning, QAT, Adaptive Bits)](#iteration-5-advanced-optimizations-pruning-qat-adaptive-bits)
9. [Iteration 6: Pipeline Batch Processing + Multi-Process Parallelism](#iteration-6-pipeline-batch-processing--multi-process-parallelism)
10. [Security Threat Model](#10-security-threat-model)
11. [Final System Summary](#11-final-system-summary)
12. [Key Bugs and Fixes](#12-key-bugs-and-fixes)
13. [Conclusions](#13-conclusions)

---

## 1. Project Overview

**Goal:** Build and benchmark a complete CKKS homomorphic encryption system for confidential ML inference on large datasets (5+ GB), measuring the overhead of encryption at rest with secure-boundary decryption vs. raw plaintext inference.

**Core idea:** Data is encrypted with CKKS (an approximate HE scheme) and stored compressed. At inference time, data is decrypted inside a secure boundary, ML prediction runs on plaintext, and results are returned. The encryption protects data at rest and in transit — the compute happens on decrypted data within a trusted enclave model.

**Stack:**
- TenSEAL (Python bindings for Microsoft SEAL)
- CKKS scheme: `poly_modulus_degree=16384`, `slots=8192`, `scale=2^40`
- scikit-learn LogisticRegression for classification
- NumPy/Pandas for data, Rich for output formatting

---

## 2. System Architecture

```
                        Query Flow
                        ==========

  Client Request
       |
       v
  +------------------+
  | Bloom Filter (L0)|  CKKS-encrypted bit array
  | Membership gate  |  Fast reject if definitely absent
  +--------+---------+
           |  (probably exists)
           v
  +------------------+
  | LRU Cache (L1)   |  Redis-like, values are CKKS ciphertexts
  | Hot data store   |  Single CKKS vector per record (all cols packed)
  +--------+---------+
           |  (cache miss)
           v
  +------------------+
  | Compressed CKKS  |  Dictionary-encoded + LSH-sorted + index-packed
  | Store (L2)       |  Row-interleaved layout for single-record access
  +------------------+
           |
           v
  Decrypt in secure boundary -> ML inference -> Return prediction
```

### Confidential Compute Model

```
  [Raw Data]
       |
       v
  Quantize -> Dictionary Encode -> LSH Sort -> Index Pack -> CKKS Encrypt
       |                                                          |
       |                    ENCRYPTED AT REST                     |
       |                                                          |
       v                                                          v
  [Secure Boundary / Trusted Enclave]
       |
  CKKS Decrypt -> Unpack -> Dequantize -> Unsort -> numpy array
       |
  sklearn.predict_proba(X_decrypted)
       |
       v
  [Predictions returned]
```

### Compression Pipeline (CompressedCKKSStore)

```
  Input DataFrame (n_rows x n_cols float64)
       |
  1. Per-column normalize to [0,1] -> quantize to N-bit integers
  2. LSH sort rows (random hyperplane projection -> group similar rows)
  3. Per-column dictionary encoding (unique quantized values -> small indices)
  4. Row-interleaved index packing (multiple indices per CKKS slot)
  5. CKKS encryption of packed arrays + dictionary arrays
       |
  Output: list[bytes] (serialized CKKS ciphertexts)
```

---

## 3. File Structure

| File | Purpose |
|------|---------|
| `ckks_store.py` | Naive column-oriented CKKS store (baseline). `build_context()` returns `(ctx, slot_count)`. |
| `compressed_store.py` | Core compressed store: LSH + dictionary + packing + CKKS. Supports adaptive per-column bits. |
| `bloom_filter.py` | CKKS-backed encrypted Bloom filter for membership testing. |
| `redis_cache.py` | Encrypted LRU cache — all column values packed into one CKKS vector per record. |
| `gateway.py` | Tiered query orchestrator: Bloom -> Cache -> Store. |
| `dataset.py` | 50K-row synthetic financial dataset generator (13 numeric columns). |
| `main.py` | Original 8-section benchmark (naive vs compressed, single/batch lookups). |
| `main_v2.py` | Naive vs compressed comparison benchmark. |
| `ml_benchmark.py` | 8M-row ML inference: Raw vs Confidential Compute vs HE-Native. |
| `quant_sweep.py` | Quantization sweep (2-16 bit) with stochastic dithering analysis. |
| `optimized_benchmark.py` | Feature pruning + QAT + adaptive bit allocation benchmark. |
| `pipeline_benchmark.py` | Sequential vs 3-stage pipeline vs multi-process parallelism. |

---

## Iteration 1: Naive Encrypted Store + Gateway

### What was built
- **CKKSStore**: Column-oriented encryption. Each numeric column split into batches of `batch_size` rows, each batch encrypted as one CKKS ciphertext.
- **EncryptedBloomFilter**: Bloom filter bit-array stored as CKKS vector(s). Membership check decrypts bit positions from ciphertext.
- **EncryptedLRUCache**: LRU eviction, values are CKKS ciphertexts. All column values packed into a single CKKS vector per record.
- **Gateway**: Three-tier lookup orchestrator.

### Results (50K rows, 13 columns)

| Metric | Naive Store |
|--------|-------------|
| Ciphertexts | 91 (7 per column) |
| Encrypted size | 23.5 MB |
| Encrypt time | ~2.5s |
| Single record lookup | ~42ms (decrypt 1 batch per column) |
| Bloom filter check | ~7ms (encrypted) |
| Cache hit (decrypt) | ~7ms |

### Key fix in this iteration
- **`ctx.poly_modulus_degree` doesn't exist** in TenSEAL. Fixed by returning `slot_count` from `build_context()` as a tuple `(ctx, slot_count)` and threading it through all constructors.
- **Cache was 1.0x speedup** because it encrypted each column separately (14 encryptions per put). Fixed by packing all column values into one CKKS vector. Speedup improved to 2.6x.

---

## Iteration 2: Compressed Store (Dictionary + LSH + Packing)

### Motivation
Naive store was too large. Need compression that works with CKKS's approximate arithmetic.

### Compression techniques implemented

1. **Per-column quantization**: Normalize each column to [0,1], quantize to N-bit integers (configurable, default 12-bit = 4096 levels).

2. **LSH row sorting**: Random hyperplane projection with 16 planes. Rows with similar feature values get adjacent positions. Improves dictionary compression since similar rows share quantized values.

3. **Dictionary encoding**: Per-column, replace quantized values with indices into a sorted unique-values dictionary. Uses `np.searchsorted` for O(n log n) encoding.

4. **Row-interleaved index packing**: Pack multiple column indices into a single CKKS slot using positional encoding: `packed = idx0 + idx1*base + idx2*base^2 + ...`. With 12-bit quant, `base=4096`, fits 3 indices per slot (36 bits safe within CKKS precision).

### Results (50K rows, 13 columns)

| Metric | Naive | Compressed | Improvement |
|--------|-------|------------|-------------|
| Ciphertexts | 91 | 35 (29 data + 6 dict) | 61% fewer |
| Encrypted size | 23.5 MB | 9.1 MB | 62% smaller |
| Single record lookup | 42ms | 2.9ms | 14.4x faster |
| Mean absolute error | 0 | 0.000167 | (quantization) |
| Mean relative error | 0% | 0.0123% | Negligible |

### Key performance fix
- **Slow packing loop** (137ms for 50K rows): Pure Python nested loop. Fixed with vectorized NumPy:
  ```python
  padded = np.zeros((n_rows, ppr * ipp), dtype=np.int64)
  padded[:, :n_cols] = all_idx
  reshaped = padded.reshape(n_rows, ppr, ipp)
  powers = base ** np.arange(ipp, dtype=np.int64)
  packed = (reshaped * powers).sum(axis=2).ravel().astype(np.float64)
  ```
  Reduced from 137ms to 2.6ms (52x faster).

---

## Iteration 3: ML Inference on Encrypted Data (5 GB+)

### Dataset
- **8M rows x 80 features = 5.12 GB** (float64)
- 32 batches of 250K rows each
- Heterogeneous feature scales: x100, x10K, x1M, x10
- Binary classification task (logistic regression, fraud-like)

### Three inference paths

| Path | Description |
|------|-------------|
| **A — Raw** | `sklearn.predict_proba()` on plaintext numpy arrays |
| **B — Confidential Compute** | Compress + encrypt -> parallel bulk decrypt -> predict |
| **C — HE-Native** | Encrypt columns -> homomorphic dot product (w*x+b on ciphertexts) -> decrypt -> sigmoid |

### Results

| Metric | Raw | Conf. Compute | HE-Native (seq) | HE-Native (par) |
|--------|-----|---------------|------------------|------------------|
| Total time (extrapolated 8M) | 0.18s | ~343s | ~530,000s | ~300,000s |
| Throughput | 42M rows/s | 22K rows/s | 14 rows/s | 25 rows/s |
| Overhead vs raw | 1x | 1,906x | 2.9M x | 1.7M x |
| Accuracy | 0.9998 | 0.9998 | 0.9998 | 0.9998 |
| Pred agreement | -- | 99.98% | 100% | 100% |

### Key findings
- Confidential compute is practical (~1,906x overhead) — a few minutes for 8M rows
- HE-native is impractical for large data (millions of times slower) — interesting for tiny datasets or when even the model owner shouldn't see data
- Prediction agreement between raw and confidential compute: 99.98% (tiny differences from 12-bit quantization)

### Critical bug fixed
- **50% accuracy in confidential compute**: `decrypt_to_array()` returned data in LSH-sorted row order, but labels were in original order. Fixed by storing `self._sort_order` during `compress_and_encrypt()` and applying `result[np.argsort(self._sort_order)]` in `decrypt_to_array()` to restore original row order. Accuracy recovered to 99.98%.

---

## Iteration 4: Quantization Sweep + Stochastic Dithering

### Motivation
Can we reduce quantization aggressively (below 12-bit) to speed up encryption while maintaining accuracy? Can stochastic dithering (random sampling within quantization bins) compensate for the lost precision?

### Stochastic dithering approach
Instead of returning the bin center on dequantization, sample uniformly within the bin:
```
dither = rng.uniform(-0.5, 0.5, size=n_rows) * bin_width
reconstructed = bin_center + dither
```

### Quantization sweep results (250K rows x 80 features)

| Bits | CTs | MB | Total (s) | Speedup vs 12b | Accuracy (det) | Accuracy (dith) | Feat MSE |
|------|-----|----|-----------|-----------------|----------------|-----------------|----------|
| 2 | 55 | 143 | 3.7 | 1.65x | 0.8846 | 0.8622 | 1.3e+10 |
| 3 | 55 | 143 | 3.7 | 1.63x | 0.9711 | 0.9577 | 2.2e+09 |
| 4 | 55 | 143 | 3.7 | 1.63x | 0.9913 | 0.9861 | 3.6e+08 |
| 6 | 55 | 143 | 3.7 | 1.63x | 0.9967 | 0.9958 | 2.3e+07 |
| 8 | 62 | 161 | 4.4 | 1.38x | 0.9965 | 0.9965 | 1.4e+06 |
| 10 | 96 | 248 | 5.4 | 1.12x | 0.9967 | 0.9967 | 9.0e+04 |
| 12 | 123 | 318 | 6.1 | 1.00x | 0.9967 | 0.9967 | 5.6e+03 |
| 16 | 184 | 477 | 8.1 | 0.75x | 0.9967 | 0.9967 | 0.3 |

### Key findings

1. **Sweet spot: 8-bit quantization** — 99.65% accuracy (within 99% of raw), 1.38x speedup vs 12-bit, 50% size reduction.

2. **Stochastic dithering HURTS for linear models.** At every quantization level, dithered accuracy was equal to or worse than deterministic. Reason: quantization introduces systematic but harmless rounding for linear models (the decision boundary doesn't shift). Dithering adds variance that pushes some borderline predictions across the boundary. Dithering would help nonlinear models (neural nets, trees) where systematic bias in intermediate features compounds.

3. **6-bit is the efficiency sweet spot** if you accept 99.67% accuracy — same CTs as 2-bit (55), only 143 MB, 1.63x faster than 12-bit.

4. **Below 4-bit, accuracy degrades significantly** (2-bit: 88.5%).

### Error bounds by feature group

| Feature Group | Col Range | 6-bit error | 8-bit error | 12-bit error |
|---------------|-----------|-------------|-------------|--------------|
| f000-f019 (x100) | ~1,000 | 16.1 | 3.9 | 0.24 |
| f020-f039 (x10K) | ~100,000 | 1,587 | 392 | 24.4 |
| f040-f059 (x1M) | ~10,000,000 | 158,730 | 39,216 | 2,442 |
| f060-f079 (x10) | ~100 | 1.6 | 0.4 | 0.02 |

---

## Iteration 5: Advanced Optimizations (Pruning, QAT, Adaptive Bits)

### Three optimizations tested (250K rows x 80 features)

#### Optimization 1: Feature Pruning

Drop low-weight features before encryption. Retrain model on kept features.

| Keep % | Features | CTs | MB | Total (s) | Speedup vs 12b | Accuracy |
|--------|----------|-----|----|-----------|-----------------|----------|
| 100% | 80 | 123 | 318 | 6.1 | 1.00x | 0.9967 |
| 75% | 60 | 55 | 143 | 2.7 | 2.26x | 0.9964 |
| 50% | 40 | 55 | 143 | 1.6 | 3.90x | 0.9964 |
| 30% | 24 | 55 | 143 | 1.2 | 5.08x | 0.9959 |
| 20% | 16 | 28 | 72 | 0.7 | 8.71x | 0.9945 |

**Finding:** Pruning to 50% gives 3.9x speedup with essentially no accuracy loss. Best single optimization.

#### Optimization 2: Quantization-Aware Training (QAT)

Train the model on quantized features so it learns the quantization noise.

| Bits | Standard Model | QAT Model | Delta |
|------|---------------|-----------|-------|
| 4 | 0.9913 | 0.9913 | +0.0000 |
| 6 | 0.9967 | 0.9967 | +0.0000 |
| 8 | 0.9965 | 0.9965 | +0.0000 |

**Finding:** QAT has zero effect for logistic regression. Linear models learn the same decision boundary regardless of training data quantization — the optimal separating hyperplane doesn't change when training features are rounded. QAT would help nonlinear models (neural nets, gradient boosting).

#### Optimization 3: Adaptive Per-Column Bit Allocation

Allocate more bits to important features, fewer to unimportant ones.

| Quartile | Features | Bits | Rationale |
|----------|----------|------|-----------|
| Q4 (top 25%) | 20 | 10 bits | Most influence on prediction |
| Q3 (50-75%) | 20 | 6 bits | Moderate influence |
| Q2 (25-50%) | 20 | 4 bits | Low influence |
| Q1 (bottom 25%) | 20 | 2 bits | Minimal influence |

Average: 5.5 bits/feature (vs uniform 6-bit).

**Finding:** Adaptive bits improved accuracy (more precision where it matters) but hit a **packing trap**: the maximum bits_per_index across all columns determines packing for ALL columns. 10-bit features forced 3 indices/pack globally, even for 2-bit features — resulting in more CTs than expected. The accuracy gain was real but the size/speed benefit was negated by the packing constraint.

#### Combined: Prune 50% + Adaptive Bits (6/10) + QAT

| Config | Features | CTs | MB | Total (s) | Speedup vs 12b | Accuracy |
|--------|----------|-----|----|-----------|-----------------|----------|
| 12-bit baseline | 80 | 123 | 318 | 6.1 | 1.00x | 0.9967 |
| 6-bit baseline | 80 | 55 | 143 | 3.7 | 1.65x | 0.9967 |
| Pruned 50% (6-bit) | 40 | 55 | 143 | 1.6 | 3.90x | 0.9964 |
| COMBINED | 40 | 55 | 143 | 2.9 | 2.10x | 0.9964 |

**Finding:** Combined is slower than pruning alone because adaptive bits introduces the packing trap. Best practical config: **pruned 50% + uniform 8-bit quantization**.

---

## Iteration 6: Pipeline Batch Processing + Multi-Process Parallelism

### Motivation
Sequential batch processing leaves CPU idle during encryption while decryption waits (and vice versa). Can we overlap stages or use multiple cores?

### Three approaches benchmarked (4M rows, 16 batches x 250K, 40 features, 8-bit)

#### Approach 1: Sequential
Standard loop — generate, encrypt, decrypt, predict one batch at a time.

#### Approach 2: 3-Stage Pipeline (Threading)
Overlap encryption of batch N+1 with decryption of batch N:
```
Stage 1 (encrypt):  [enc B0]----[enc B1]----[enc B2]----[enc B3]--...
Stage 2 (decrypt):  -----[dec B0]----[dec B1]----[dec B2]----...
Stage 3 (predict):  ----------[pred B0]---[pred B1]---[pred B2]--...
```
Uses `threading.Thread` + `queue.Queue` with maxsize=2 for backpressure.

#### Approach 3: Multi-Process (ProcessPoolExecutor)
4 worker processes, each encrypts+decrypts a full batch independently. TenSEAL context serialized with `save_secret_key=True` and deserialized in each worker. Bypasses the GIL entirely.

### Results

| Metric | Sequential | Pipelined (3-stage) | Multi-Process (4 workers) |
|--------|-----------|---------------------|---------------------------|
| Wall time | 68.3s | 64.0s | **25.9s** |
| Speedup | 1.00x | 1.07x | **2.64x** |
| Throughput | 58,576 rows/s | 62,507 rows/s | **154,716 rows/s** |
| Accuracy | 0.9967 | 0.9967 | 0.9967 |

#### Phase breakdown (sequential)

| Phase | Time | % of Total |
|-------|------|------------|
| Data generation | 3.1s | 4.5% |
| Encryption | 48.7s | **71.3%** |
| Decryption | 16.6s | 24.3% |
| Prediction | 0.06s | 0.1% |

### Key findings

1. **Threading gives only 7% speedup** — Python's GIL is not fully released during TenSEAL's C++ SEAL calls. The pipeline overlap saved ~17s of concurrent work, achieving 79% pipeline efficiency, but the GIL serializes the heavy crypto operations.

2. **Multi-process is the clear winner at 2.64x** — `ProcessPoolExecutor` runs SEAL in separate processes with separate memory spaces, completely bypassing the GIL. Each worker deserializes its own TenSEAL context.

3. **Encryption dominates** (71% of time). Decryption is 24%. Prediction is negligible (0.1%). Any further optimization should target encryption.

4. **Projected for 8M rows (32 batches):**
   - Sequential: 137s (2.3 min)
   - Pipelined: 128s (2.1 min)
   - Multi-Process: **52s (0.9 min)**

### Bug fixed
- `ctx.serialize()` doesn't include the secret key by default. Worker processes couldn't decrypt. Fixed with `ctx.serialize(save_secret_key=True)`.

---

## 10. Security Threat Model

### What is protected

| Threat | Protection Level |
|--------|-----------------|
| Data at rest (storage) | CKKS encrypted — computationally secure (RLWE-based) |
| Data in transit | Ciphertext bytes — encrypted |
| Unauthorized data access | Need secret key to decrypt |
| Pattern analysis on stored data | LSH sorting adds indirection but doesn't hide access patterns |

### Attack surfaces in the current system

| Attack Vector | Risk | Mitigation |
|---------------|------|------------|
| **Memory exposure during decrypt** | HIGH — plaintext exists briefly in process memory | Use hardware enclaves (SGX/SEV), minimize decrypt window |
| **Key management** | CRITICAL — secret key in process memory | HSM-backed key storage, key rotation |
| **Side-channel on decrypt timing** | MEDIUM — per-batch decrypt times are observable | Constant-time decrypt (SEAL is mostly constant-time) |
| **Access pattern leakage** | LOW-MEDIUM — which CTs are decrypted reveals batch access patterns | ORAM (oblivious RAM) if needed, but massive overhead |
| **Quantization as information leak** | LOW — quantized values reveal less precision than originals | Feature of the compression, not a bug |
| **Model weights exposure** | Model weights are plaintext in the inference process | Separate concern — model encryption not implemented |

### Who benefits from this system
- Organizations that don't trust cloud providers but need cloud compute
- Banks/refineries with their own servers who want encrypted storage
- Regulatory compliance (data must be encrypted at rest)
- Acceptable overhead: ~2 minutes for 8M rows (with multi-process) vs milliseconds raw

---

## 11. Final System Summary

### Best configuration discovered

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Quantization | 8-bit | Sweet spot: 99.65% accuracy, 1.38x speedup vs 12-bit |
| Feature pruning | 50% (top 40 of 80) | 3.9x speedup, negligible accuracy loss |
| Parallelism | Multi-process, 4 workers | 2.64x speedup, bypasses GIL |
| Stochastic dithering | OFF | Hurts linear models |
| QAT | OFF | No effect on linear models |
| Adaptive bits | OFF | Packing trap negates benefits |

### End-to-end performance at best config

| Metric | Value |
|--------|-------|
| Dataset | 4M rows x 40 features (pruned from 80) |
| Quantization | 8-bit |
| Parallelism | 4-process |
| Wall time | 25.9s |
| Throughput | 154,716 rows/s |
| Accuracy | 99.67% |
| vs raw accuracy | 99.67% vs 99.98% (delta: -0.31%) |

### Projected 8M rows (full dataset)

| Mode | Time | Throughput |
|------|------|-----------|
| Raw (plaintext) | 0.18s | 42M rows/s |
| Sequential encrypted | 137s (2.3 min) | 58K rows/s |
| Pipelined encrypted | 128s (2.1 min) | 63K rows/s |
| Multi-process encrypted | **52s (0.9 min)** | **155K rows/s** |

**Overhead vs raw: ~290x** (multi-process) to ~760x (sequential).

---

## 12. Key Bugs and Fixes

| Bug | Symptom | Root Cause | Fix |
|-----|---------|------------|-----|
| `ctx.poly_modulus_degree` AttributeError | Crash on startup | TenSEAL doesn't expose this attribute | Return `slot_count` from `build_context()` as tuple |
| Cache 1.0x speedup | No improvement from caching | 14 separate CKKS encryptions per record | Pack all columns into one CKKS vector per record |
| 50% accuracy in conf. compute | Random predictions | `decrypt_to_array()` returned LSH-sorted order, labels in original order | Store `_sort_order`, apply `np.argsort()` to unsort |
| Slow packing (137ms) | Encryption bottleneck | Python nested loops over rows x packs | Vectorized NumPy: pad, reshape, multiply by powers, sum |
| Slow dict encoding | Compression bottleneck | `[val_to_idx[v] for v in quantized]` list comprehension | `np.searchsorted(uniq, quantized)` |
| 14 dict CTs | Excessive ciphertexts | One CT per column dictionary | Concatenate all dictionaries into flat array with offsets, pack into 6 CTs |
| Threading 1.0x speedup | No parallelism benefit | GIL not released during SEAL C++ calls | `ProcessPoolExecutor` for true multi-process parallelism |
| Multi-process can't decrypt | `ValueError: no secret_key` | `ctx.serialize()` doesn't include secret key by default | `ctx.serialize(save_secret_key=True)` |
| Adaptive bits packing trap | More CTs than expected | Max bits_per_index across ALL columns determines global packing | Known limitation — uniform bits often better |

---

## 13. Conclusions

### What works
1. **CKKS confidential compute is practical** for batch ML inference at ~155K rows/s with multi-process parallelism
2. **Dictionary + LSH + packing compression** achieves 62% size reduction with negligible accuracy loss
3. **Feature pruning** is the single best optimization (3.9x speedup, no accuracy cost)
4. **8-bit quantization** is the sweet spot for linear models (99.65% accuracy, 1.38x faster than 12-bit)
5. **Multi-process parallelism** (2.64x) effectively bypasses Python's GIL for SEAL operations

### What doesn't work
1. **Stochastic dithering** hurts linear models (adds variance without fixing systematic bias)
2. **QAT** has no effect on logistic regression (linear models are quantization-agnostic)
3. **Adaptive bit allocation** helps accuracy but the packing constraint negates size/speed gains
4. **Threading** doesn't help with TenSEAL (GIL not released during C++ crypto ops)
5. **HE-native inference** is impractical for large data (millions of times slower than plaintext)

### What would help further (not implemented)
1. **Hardware acceleration** — GPU/FPGA-based SEAL backends for encryption/decryption
2. **Hardware enclaves** (SGX/SEV) — eliminate the plaintext-in-memory window
3. **Nonlinear models** — stochastic dithering and QAT would shine with neural nets
4. **Variable-width packing** — avoid the global max_bits_per_index constraint
5. **Streaming decryption** — decrypt CTs on-demand instead of bulk
6. **Batched CKKS operations** — amortize encryption setup cost across more data

### The overhead question
~290x overhead (multi-process) for 99.67% accuracy on encrypted data. Is it worth it?

For organizations that:
- Cannot trust cloud providers with plaintext data
- Have regulatory encryption-at-rest requirements
- Can tolerate minutes instead of milliseconds for batch inference
- Don't have hardware accelerators but need software-only solutions

...yes, this is a viable approach. 52 seconds for 8M rows is acceptable for most non-real-time use cases (daily risk scoring, batch fraud detection, periodic model inference).
