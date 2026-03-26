# PrivacyML — Architecture & Roadmap

## Overview

A comparative study of two privacy-preserving ML inference systems, both evaluated on the **same dataset and task**:

| Approach | Scheme | Core Idea |
|----------|--------|-----------|
| **Phase 1 — Baseline** | Fully Homomorphic (CKKS via TenSEAL) | Encrypt everything, compute everything on ciphertext |
| **Phase 2 — Custom** | Partial Homomorphic (Paillier) + Bloom Filter + Consistent Hashing | Reduce *what* gets encrypted and *how much* computation happens on ciphertext |

Both phases share the same dataset, the same trained model weights, and the same evaluation harness so every comparison is apples-to-apples.

Phase 2 also experiments with **task reframing** — running the same data as classification vs. regression — to see whether the mathematical framing itself changes compute cost under encryption.

---

## Phase 1: Baseline — HE-Based Private Classification

### Goal

Build a simple end-to-end pipeline where:
1. A client encrypts input data locally.
2. The encrypted data is sent to a server holding a trained ML model.
3. The server performs inference **directly on the encrypted data** (no decryption).
4. The encrypted result is returned to the client, who decrypts it to get the prediction.

### Task

**Binary classification on a tabular dataset** (e.g., heart disease prediction, spam detection, or credit approval). We pick a small, well-understood dataset so the focus stays on the encryption pipeline, not data engineering.

### Architecture

```
┌────────────┐         encrypted input         ┌────────────────┐
│            │ ──────────────────────────────▶  │                │
│   Client   │                                  │  Model Server  │
│  (encrypt  │  ◀────────────────────────────  │  (inference on │
│  /decrypt) │         encrypted output         │  ciphertext)   │
└────────────┘                                  └────────────────┘
       │                                                │
       │  Keys: public + secret                         │  Holds: trained model
       │  Lib:  TenSEAL / concrete-ml                   │  weights (plaintext)
```

### Technology Stack

| Component          | Choice                              | Rationale                                           |
|--------------------|-------------------------------------|-----------------------------------------------------|
| Language           | Python 3.10+                        | ML ecosystem, rapid prototyping                     |
| HE Library         | **TenSEAL** (CKKS scheme)          | Supports approximate arithmetic on real-valued data; Python-friendly wrapper around Microsoft SEAL |
| ML Framework       | scikit-learn (training only)        | Simple logistic regression / small NN as baseline   |
| Dataset            | UCI Heart Disease or sklearn built-in | Small, tabular, well-known                         |
| Serialization      | Protocol Buffers or pickle          | Ship encrypted tensors between client & server      |
| Testing            | pytest                              | Unit + integration tests                            |

### HE Scheme: CKKS

- Supports **approximate** computation on real/float numbers — ideal for ML inference.
- Operations available: addition, multiplication (limited depth), polynomial evaluation.
- We approximate non-linear activations (sigmoid, ReLU) with low-degree polynomials.

### Model Choice

**Logistic Regression** as the first baseline:
- Inference is a single dot product + sigmoid → low multiplicative depth.
- Sigmoid approximated via a degree-3 or degree-7 polynomial.
- Easy to verify correctness: compare plaintext prediction vs. encrypted prediction.

### Pipeline Steps

```
1. TRAIN  (plaintext, offline)
   └─ Train logistic regression on plaintext dataset using scikit-learn.
   └─ Export weights (W, b).

2. SETUP  (client-side)
   └─ Generate CKKS encryption context (public key, secret key, relin keys).
   └─ Set polynomial modulus degree, coefficient modulus, scale.

3. ENCRYPT  (client-side)
   └─ Encode input feature vector into a CKKSVector.
   └─ Encrypt using the public key.

4. INFERENCE  (server-side, on ciphertext)
   └─ Compute:  z = W · enc(x) + b      (encrypted dot product)
   └─ Compute:  ŷ = poly_sigmoid(z)      (polynomial approximation)
   └─ Return encrypted ŷ to client.

5. DECRYPT  (client-side)
   └─ Decrypt ŷ using secret key.
   └─ Threshold at 0.5 → class label.

6. VERIFY
   └─ Compare encrypted prediction to plaintext prediction.
   └─ Measure accuracy loss introduced by encryption.
```

### Project Structure (Phase 1)

```
privacyML/
├── architecture.md          # This file
├── requirements.txt         # Python dependencies
├── src/
│   ├── __init__.py
│   ├── client.py            # Key generation, encryption, decryption
│   ├── server.py            # Encrypted inference logic
│   ├── model.py             # Train plaintext model, export weights
│   ├── crypto_context.py    # CKKS context setup & helpers
│   └── poly_approx.py       # Polynomial approximations for activations
├── tests/
│   ├── test_encryption.py   # Encrypt/decrypt round-trip
│   ├── test_inference.py    # Encrypted vs. plaintext prediction parity
│   └── test_model.py        # Model training correctness
├── notebooks/
│   └── demo.ipynb           # End-to-end walkthrough
└── data/                    # Dataset (auto-downloaded or bundled)
```

### Success Criteria (Phase 1)

| Metric                         | Target                              |
|--------------------------------|-------------------------------------|
| Plaintext model accuracy       | ≥ 80% on test set                   |
| Encrypted vs. plaintext parity | Predictions match on ≥ 95% of test samples |
| Single encrypted inference     | < 5 seconds on a laptop CPU         |
| Code coverage                  | ≥ 80%                               |

### Risks & Mitigations

| Risk                                        | Mitigation                                             |
|---------------------------------------------|--------------------------------------------------------|
| Polynomial sigmoid loses accuracy           | Tune degree; compare against plaintext baseline        |
| CKKS noise budget exhausted                 | Keep multiplicative depth low; adjust encryption params|
| Large ciphertext sizes slow transfer        | Start local (same process); optimize later             |
| TenSEAL API changes / limited docs          | Pin version; write thin abstraction layer              |

---

## Phase 2: CKKS + Bloom Filter + Consistent Hashing + Parallelization

### Thesis

Phase 1 benchmarks showed that CKKS is actually **44x faster** than Paillier (PHE) for linear inference, thanks to vectorized operations and the C-backed TenSEAL library. This invalidated the original hypothesis that PHE would be cheaper.

Phase 2 therefore **keeps CKKS as the encryption scheme** and layers on:

1. **Pre-filter** inputs with a bloom filter so only novel samples reach the encrypted pipeline.
2. **Cache and route** via consistent hashing so repeated or similar queries skip redundant work.
3. **Parallelize** the CKKS pipeline using `ProcessPoolExecutor` to leverage multiple CPU cores.
4. **Reframe the task** — if we drop the sigmoid (classification → regression), we eliminate the client-side post-processing step.

The Paillier pipeline is retained as a **reference baseline** for comparison.

### Core Idea: "Cache + Parallelize for Throughput"

```
                          ┌──────────────────┐
                          │  Bloom Filter     │
                          │  (client-side)    │
         input x ────────▶│                   │
                          │  "Seen before?"   │
                          └──────┬───────┬────┘
                                 │       │
                            YES  │       │  NO (cache miss)
                                 ▼       ▼
                          ┌──────────┐  ┌───────────────────┐
                          │  Return  │  │  Consistent Hash  │
                          │  cached  │  │  Ring              │
                          │  result  │  │  ─────────────────│
                          └──────────┘  │  Route to shard / │
                                        │  partition bucket  │
                                        └────────┬──────────┘
                                                 │
                                          ┌──────┴──────┐
                                          │  Parallel   │
                                          │  Worker Pool│
                                          └──────┬──────┘
                                                 │
                                                 ▼
                                        ┌───────────────────┐
                                        │  CKKS Encrypt      │
                                        │  (vectorized FHE)  │
                                        │                     │
                                        │  Server computes:   │
                                        │  z = W·enc(x) + b   │
                                        │  (dot product on    │
                                        │   ciphertext)       │
                                        └────────┬────────────┘
                                                 │
                                                 ▼
                                        ┌───────────────────┐
                                        │  Client decrypts z │
                                        │  Applies sigmoid   │
                                        │  locally (or uses  │
                                        │  raw z for regr.)  │
                                        │  Updates cache     │
                                        └───────────────────┘
```

### Component Deep-Dive

#### 2a. Bloom Filter — Pre-Filter Layer

**What:** A probabilistic data structure that answers "has this input (or a very similar input) been seen before?" in O(1) with zero false negatives.

**Why:** In many real-world inference settings, inputs repeat or cluster. Encrypting and computing on a sample we've already seen is pure waste.

**How:**
- Client-side bloom filter keyed on a **locality-sensitive hash** of the input feature vector.
- On a hit → return the cached encrypted result (already decrypted and stored locally).
- On a miss → proceed to encryption pipeline, then insert into the filter.
- Tunable false-positive rate (target: ≤ 1%) via filter size and hash count.

**Privacy note:** The bloom filter lives entirely on the client. No plaintext data leaves the client boundary.

```
Filter parameters:
  n = expected unique samples    (e.g., 10,000)
  p = false positive rate        (e.g., 0.01)
  m = -(n·ln(p)) / (ln(2))²     (optimal bits)
  k = (m/n) · ln(2)             (optimal hash functions)
```

#### 2b. Consistent Hashing — Compute Routing & Partitioning

**What:** A hash ring that maps encrypted input vectors to computational "buckets" so that similar queries are handled by the same partition.

**Why:** Three benefits:
1. **Cache locality** — similar inputs land in the same bucket, improving cache hit rates for the bloom filter and result cache.
2. **Partitioned computation** — model weight shards are pre-loaded per bucket, reducing memory pressure.
3. **Scalability** — adding/removing compute nodes only remaps ~1/N of queries (future multi-server scenario).

**How:**
- Hash the input feature vector (pre-encryption) onto a consistent hash ring.
- Each position on the ring maps to a "compute bucket" that holds:
  - A shard of precomputed Paillier-encrypted weight vectors.
  - A local result cache for that bucket.
- For Phase 2 (single machine), buckets are logical partitions; design allows future distribution.

```
Hash Ring (virtual nodes = 150 per bucket):

          Bucket A
          ┌─────┐
     ─────│     │─────
    │     └─────┘     │
    │                 │
 Bucket D          Bucket B
 ┌─────┐          ┌─────┐
 │     │          │     │
 └─────┘          └─────┘
    │                 │
    │     ┌─────┐     │
     ─────│     │─────
          └─────┘
          Bucket C
```

#### 2c. Paillier (Partial Homomorphic Encryption)

**What:** An additive-only HE scheme. Supports:
- `enc(a) + enc(b) = enc(a + b)` — ciphertext-ciphertext addition
- `enc(a) * k = enc(a * k)` — ciphertext-plaintext scalar multiplication

Does **not** support ciphertext-ciphertext multiplication.

**Why this is enough for linear inference:**
- A dot product `W · x` is just `Σ(w_i * x_i)` — scalar multiplications + additions.
- With Paillier: server multiplies each `enc(x_i)` by plaintext weight `w_i`, then adds them all up. Result: `enc(W · x + b)`.
- This is **dramatically cheaper** than CKKS because there is no noise budget management and no relinearization.

**The sigmoid problem:**
- Paillier cannot compute `sigmoid(z)` on ciphertext (requires multiplication of ciphertexts).
- **Solution A (classification):** Client decrypts `z`, applies sigmoid locally. This is safe — the client owns the data.
- **Solution B (regression reframe):** Skip sigmoid entirely, predict raw `z` as a continuous risk score. Evaluate with MSE/MAE instead of accuracy.

| Property         | CKKS (Phase 1)             | Paillier (Phase 2)         |
|------------------|----------------------------|----------------------------|
| Operations       | Add + Multiply (limited)   | Add only (unlimited depth) |
| Noise management | Complex (noise budget)     | None                       |
| Key sizes        | Large                      | Moderate                   |
| Ciphertext size  | Very large                 | Large                      |
| Speed (add)      | Moderate                   | Fast                       |
| Speed (multiply) | Slow                       | N/A (not supported)        |
| Non-linear ops   | Polynomial approx on server| Done in plaintext on client|

#### 2d. Task Reframing Experiment

Same dataset, same features, same train/test split — two framings:

| Framing          | Target              | Encrypted Ops Needed       | Activation     | Eval Metric       |
|------------------|---------------------|----------------------------|----------------|--------------------|
| **Classification** | Binary label (0/1) | dot product + sigmoid*     | sigmoid (client-side for PHE, poly approx for CKKS) | Accuracy, F1 |
| **Regression**     | Continuous score    | dot product only           | none           | MSE, MAE, R²      |

*Under PHE, sigmoid is free (runs on client plaintext). Under CKKS, sigmoid is the most expensive step.*

**Key question:** Does removing the sigmoid (regression framing) make CKKS competitive with PHE? Or does PHE + bloom filter + hashing still win?

### Technology Stack (Phase 2 additions)

| Component          | Choice                              | Rationale                                           |
|--------------------|-------------------------------------|-----------------------------------------------------|
| PHE Library        | **python-paillier** (phe)           | Pure-Python Paillier; simple API; well-maintained   |
| Bloom Filter       | **pybloom_live** or custom impl     | Scalable bloom filter with configurable FP rate     |
| Consistent Hashing | **hashring** or custom impl         | Lightweight; ketama-compatible                      |
| LSH (optional)     | **datasketch** MinHash              | Locality-sensitive hashing for similar-input detection |
| Benchmarking       | **time**, **tracemalloc**, **psutil**| Wall-clock, CPU, memory measurement                 |

### Pipeline Steps (Phase 2)

```
1. TRAIN  (plaintext, offline — same as Phase 1)
   └─ Train logistic regression / linear regression on plaintext dataset.
   └─ Export weights (W, b).
   └─ For regression framing: retrain with continuous target or use raw logits.

2. SETUP  (client-side)
   └─ Generate Paillier keypair (public key, private key).
   └─ Initialize bloom filter (size m, hash count k).
   └─ Initialize consistent hash ring with N buckets.

3. PRE-FILTER  (client-side, per query)
   └─ Compute LSH / feature hash of input x.
   └─ Query bloom filter:
       ├─ HIT  → return cached result, skip encryption entirely.
       └─ MISS → continue to step 4.

4. ROUTE  (client-side)
   └─ Hash input onto consistent hash ring → get bucket ID.
   └─ Select corresponding weight shard / cache partition.

5. ENCRYPT  (client-side)
   └─ Encrypt each feature x_i with Paillier public key.
   └─ Send encrypted vector to server (or server partition).

6. INFERENCE  (server-side, on ciphertext)
   └─ For each feature: compute  enc(x_i) * w_i   (scalar mult)
   └─ Sum all:  enc(z) = Σ enc(x_i * w_i) + enc(b)
   └─ Return enc(z) to client.
   └─ (No polynomial sigmoid — not possible under Paillier.)

7. DECRYPT + POST-PROCESS  (client-side)
   └─ Decrypt z using private key.
   └─ Classification: apply sigmoid(z), threshold at 0.5.
   └─ Regression: use z directly as prediction.
   └─ Insert input hash into bloom filter + cache result.

8. VERIFY & BENCHMARK
   └─ Compare prediction to plaintext baseline.
   └─ Record: encryption time, inference time, decryption time,
              total latency, memory usage, ciphertext size.
```

### Project Structure (Phase 2 additions)

```
privacyML/
├── architecture.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── client.py                # Updated: Paillier encrypt/decrypt + post-process sigmoid
│   ├── server.py                # Updated: Paillier inference (additive only)
│   ├── model.py                 # Updated: support both classification & regression training
│   ├── crypto_context.py        # Updated: factory for CKKS or Paillier context
│   ├── poly_approx.py           # Phase 1 only (not used in Phase 2)
│   ├── bloom_filter.py          # Bloom filter with LSH-based keying
│   ├── hash_ring.py             # Consistent hashing ring + bucket management
│   ├── cache.py                 # Per-bucket result cache
│   └── benchmark.py             # Timing, memory, ciphertext-size measurement
├── tests/
│   ├── test_encryption.py       # Round-trip for both CKKS and Paillier
│   ├── test_inference.py        # Encrypted vs. plaintext parity (both schemes)
│   ├── test_model.py            # Classification + regression training
│   ├── test_bloom_filter.py     # FP rate, insert/query correctness
│   ├── test_hash_ring.py        # Distribution uniformity, add/remove node
│   └── test_benchmark.py        # Benchmark harness sanity checks
├── notebooks/
│   ├── demo.ipynb               # Phase 1 walkthrough
│   └── comparison.ipynb         # Phase 1 vs Phase 2 head-to-head
└── data/
```

---

## Phase 3: Comparative Study — Head-to-Head Evaluation

### Shared Experimental Setup

To ensure a fair comparison, both schemes share:

- **Same dataset** — same train/test split, same preprocessing, same feature scaling.
- **Same model weights** — logistic regression trained once in plaintext; weights reused by both encryption pipelines.
- **Same hardware** — all benchmarks on the same machine, single-threaded, no GPU.
- **Same evaluation harness** — `benchmark.py` wraps both pipelines with identical timing instrumentation.

### Metrics & Dimensions

```
┌─────────────────────────────────────────────────────────────────────┐
│                        COMPARISON MATRIX                            │
├──────────────────┬──────────────────┬────────────────────────────────┤
│  Metric          │  Phase 1 (CKKS)  │  Phase 2 (PHE+BF+CH)          │
├──────────────────┼──────────────────┼────────────────────────────────┤
│                  │                  │                                │
│  COMPUTE TIME    │                  │                                │
│  ─ Encryption    │  _____ ms        │  _____ ms                     │
│  ─ Inference     │  _____ ms        │  _____ ms                     │
│  ─ Decryption    │  _____ ms        │  _____ ms                     │
│  ─ Total E2E     │  _____ ms        │  _____ ms                     │
│  ─ Amortized*    │  _____ ms        │  _____ ms (with cache hits)   │
│                  │                  │                                │
│  ACCURACY        │                  │                                │
│  ─ vs plaintext  │  _____ %         │  _____ % (should be exact)    │
│  ─ Classification│  _____ F1        │  _____ F1                     │
│  ─ Regression    │  _____ MSE       │  _____ MSE                    │
│                  │                  │                                │
│  RESOURCE USAGE  │                  │                                │
│  ─ Ciphertext sz │  _____ KB        │  _____ KB                     │
│  ─ Peak memory   │  _____ MB        │  _____ MB                     │
│  ─ Key size      │  _____ KB        │  _____ KB                     │
│                  │                  │                                │
│  SCALABILITY     │                  │                                │
│  ─ 100 queries   │  _____ sec       │  _____ sec                    │
│  ─ 1000 queries  │  _____ sec       │  _____ sec                    │
│  ─ Cache hit %   │  N/A             │  _____ %                      │
│                  │                  │                                │
│  TASK FRAMING    │                  │                                │
│  ─ Classif. time │  _____ ms        │  _____ ms                     │
│  ─ Regress. time │  _____ ms        │  _____ ms                     │
│  ─ Speedup       │  _____ x         │  _____ x                      │
│                  │                  │                                │
└──────────────────┴──────────────────┴────────────────────────────────┘

* Amortized = total time / queries, accounting for bloom filter cache hits.
```

### Hypotheses to Test

| #  | Hypothesis | How We Test It |
|----|-----------|----------------|
| H1 | PHE (Paillier) is faster than FHE (CKKS) for linear inference because it avoids noise management and relinearization. | Compare single-query inference time (encryption + compute + decryption). |
| H2 | Bloom filter pre-filtering reduces amortized cost significantly when inputs repeat or cluster. | Run N queries with varying repeat rates (0%, 25%, 50%, 75%) and measure amortized time. |
| H3 | Consistent hashing improves cache hit rate over naive hashing by preserving locality. | Compare bloom filter hit rates with random hash vs. consistent hash routing. |
| H4 | Regression framing is faster than classification under CKKS because it eliminates the polynomial sigmoid. | Compare classification vs. regression inference time under CKKS (Phase 1). |
| H5 | Regression framing shows negligible speedup under PHE because sigmoid is already client-side. | Compare classification vs. regression inference time under Paillier (Phase 2). |
| H6 | The combined PHE + BF + CH pipeline is at least 3x faster than CKKS for batch inference. | Run 1000-query batch benchmark on both pipelines. |

### Comparison Notebook Outline (`comparison.ipynb`)

```
Cell 1:  Load dataset, train model, export weights.
Cell 2:  Run Phase 1 (CKKS) — classification — record metrics.
Cell 3:  Run Phase 1 (CKKS) — regression — record metrics.
Cell 4:  Run Phase 2 (PHE+BF+CH) — classification — record metrics.
Cell 5:  Run Phase 2 (PHE+BF+CH) — regression — record metrics.
Cell 6:  Run batch benchmark (100, 500, 1000 queries) for both.
Cell 7:  Tabulate results — fill in comparison matrix.
Cell 8:  Plot: bar charts, latency distributions, cache hit curves.
Cell 9:  Statistical significance tests (paired t-test on per-sample times).
Cell 10: Conclusions — which hypotheses hold?
```

---

## Implementation Order

```
Step  What                                      Depends On
────  ────────────────────────────────────────  ──────────
 1    Dataset loading + preprocessing            —
 2    Model training (classification + regr.)    Step 1
 3    CKKS encryption context + client/server    Step 2
 4    Phase 1 end-to-end (classification)        Step 3
 5    Phase 1 end-to-end (regression)            Step 3
 6    Paillier encryption context                Step 2
 7    Bloom filter module                        —
 8    Consistent hash ring module                —
 9    Phase 2 end-to-end (classification)        Steps 6,7,8
10    Phase 2 end-to-end (regression)            Steps 6,7,8
11    Benchmark harness                          Steps 4,5,9,10
12    Comparison notebook + plots                Step 11
13    Write-up: results, analysis, conclusions   Step 12
```

---

## Risks & Mitigations (Phase 2 specific)

| Risk | Mitigation |
|------|-----------|
| Paillier is slow for high-dimensional inputs (per-element encryption) | Start with low-dim dataset (13 features); batch encode if needed |
| Bloom filter FP causes stale/wrong cached result returned | FP only skips re-computation; cached result is still correct (same model, deterministic) |
| LSH bucketing too coarse — dissimilar inputs collide | Tune LSH parameters; fall back to exact hash if needed |
| Consistent hashing overhead exceeds savings for small workloads | Expect benefit only at ≥100 queries; document crossover point |
| Regression framing loses clinical interpretability | This is a compute study, not a deployment — note the tradeoff in write-up |
| python-paillier is pure Python and slow | Acceptable for study; note that C-backed libs would be faster |

---

## Future Phases (to be detailed later)

- **Phase 4**: Extend both schemes to a small neural network (1–2 hidden layers).
- **Phase 5**: Federated learning integration.
- **Phase 6**: Differential privacy layer.
- **Phase 7**: Deployment as a client-server microservice.

---

*This document is a living roadmap. Each phase will be expanded before implementation begins.*
