# Privacy-Preserving Machine Learning on Encrypted Data

## The Problem

Every time you send data to a cloud service for prediction — medical records to a diagnostic model, financial data to a fraud detector, biometric scans to an identity system — you are trusting that server with your plaintext data. The server sees everything. The cloud provider sees everything. Anyone who compromises that server sees everything.

**There is no way in standard compute infrastructure to process data without the processor seeing it.**

Kubernetes doesn't solve this. TLS doesn't solve this. TLS encrypts data *in transit*, but the moment it hits the server process, it's decrypted into plaintext memory. The server CPU operates on raw bytes. Any container on the same node, any compromised kubelet, any memory dump exposes it.

This project asks: **can we run ML inference on data that stays encrypted the entire time — from client to server and back — without the server ever decrypting it?**

---

## What is Privacy-Preserving ML?

Privacy-preserving ML is a family of techniques that let you compute on data without seeing it. The main approaches are:

| Technique | How it works | Trade-off |
|-----------|-------------|-----------|
| **Homomorphic Encryption (HE)** | Encrypt data, compute directly on ciphertexts. Server never decrypts. | Slow. Ciphertexts are large. Limited operations. |
| **Secure Multi-Party Computation (MPC)** | Split data across multiple parties. Each sees only their share. | Requires multiple non-colluding servers. High communication cost. |
| **Trusted Execution Environments (TEE)** | Run code inside hardware enclaves (SGX, TrustZone). | Requires special hardware. Side-channel attacks exist. |
| **Differential Privacy (DP)** | Add calibrated noise to outputs so individual records can't be recovered. | Degrades accuracy. Doesn't protect inputs during computation. |

We chose **Homomorphic Encryption** — specifically the **CKKS scheme** — because it's the only approach that requires zero trust in the server, zero special hardware, and zero changes to the deployment infrastructure. It works on standard CPUs, standard containers, standard Kubernetes.

---

## Why CKKS?

CKKS (Cheon-Kim-Kim-Song, 2017) is a homomorphic encryption scheme designed for approximate arithmetic on real numbers — exactly what ML inference needs.

| Property | CKKS | Paillier (PHE) | TFHE |
|----------|------|----------------|------|
| Operations on ciphertext | Add + Multiply | Add only | Add + Multiply + Compare |
| Data type | Approximate reals | Exact integers | Exact integers |
| Batching (SIMD) | 8,192 values per ciphertext | 1 value per ciphertext | 1 value per ciphertext |
| Speed (dot product, 30 features) | ~45 ms | ~2,000 ms | ~56,000 ms |
| Ciphertext size | ~856 KB | ~4 KB | ~128 KB |
| Noise management | Required (limited depth) | None | Bootstrapping |

**We tested all three.** CKKS won decisively:
- **44x faster** than Paillier for linear inference (vectorized C++ via TenSEAL vs. pure Python)
- **98x faster** than TFHE-rs for neural network inference (batching vs. per-value operations)
- TFHE's advantage (exact comparisons, ReLU) doesn't compensate for 1-value-per-ciphertext overhead

The key insight: **CKKS can pack 8,192 values into a single ciphertext** and operate on all of them simultaneously. This SIMD capability is what makes it practical.

---

## System Architecture

We built two complementary systems that together demonstrate the full pipeline:

```
┌─────────────────────────────────────────────────────────────────────┐
│                        secwork/                                     │
│                                                                     │
│  ckks_system/          privacyML/              tfhe_benchmark/      │
│  ┌──────────────┐      ┌──────────────────┐    ┌──────────────┐    │
│  │ Compressed   │      │ Distributed      │    │ TFHE-rs      │    │
│  │ CKKS Store   │─────▶│ Encrypted        │    │ Comparison   │    │
│  │              │      │ Inference        │    │ Benchmark    │    │
│  │ - Dictionary │      │                  │    └──────────────┘    │
│  │ - LSH Sort   │      │ - 4 gRPC servers │                        │
│  │ - Bit Pack   │      │ - Redis cache    │                        │
│  │ - Slot Pack  │      │ - Bloom filter   │                        │
│  │   (8192/CT)  │      │ - Hash ring      │                        │
│  └──────────────┘      │ - Slot packing   │                        │
│                        │   (integrated)   │                        │
│                        └──────────────────┘                        │
└─────────────────────────────────────────────────────────────────────┘
```

### 1. ckks_system — Compressed Encrypted Data Store

A column-oriented encrypted store optimized for batch operations on large datasets (50,000+ rows).

**Compression pipeline:**
```
Raw floats → Quantize (8-12 bit) → LSH row sort → Dictionary encode → Bit-pack indices → CKKS encrypt
```

This achieves **62% size reduction** and **14x faster single-record lookup** compared to naive encryption, with only 0.04% mean reconstruction error.

**Key innovation:** Row-interleaved packing. Instead of encrypting each column separately, we pack multiple dictionary indices into a single CKKS slot using base-N encoding. A 12-bit index needs 12 bits; a CKKS slot safely holds 36 bits; so we pack 3 indices per slot. This cuts ciphertext count by 3x.

### 2. privacyML — Distributed Encrypted Inference

A production-grade encrypted inference system deployed as Docker containers with gRPC communication.

**Original architecture (per-query):**
```
Client                              Server (x4)                 Redis
──────                              ───────────                 ─────
Encrypt(x) ──── gRPC ────▶ dot(W, enc(x)) + b        Bloom filter
   │                            │                      Result cache
   ◀────── gRPC ────────── enc(z)                      Hash ring
Decrypt(z)
sigmoid(z) → prediction
```

**Enhanced architecture (slot-packed, from ckks_system learnings):**
```
Client                              Server                      Redis
──────                              ──────                      ─────
Collect K queries
Pack feature j of all K             Receive 30 feature CTs
  into CKKS slot positions          For each feature j:
  (K of 8192 slots used)              result += enc_feat_j * w_j
30 encryptions ─── gRPC ───▶       result += bias               Cache
   │                                   │
   ◀────── gRPC ──────────── 1 result CT (K logits)
1 decryption → K predictions
```

### 3. tfhe_benchmark — TFHE-rs Comparison

A Rust benchmark using Zama's TFHE-rs library for exact integer homomorphic encryption. Tests both raw encryption throughput and neural network inference to establish baselines against CKKS.

---

## The Integration: What Made It 20x Faster

The original distributed system processed queries one at a time: encrypt 30 features → send 1 ciphertext → server does 1 dot product → return 1 result. Each ciphertext used **30 of 8,192 available slots (0.4% utilization)**.

The ckks_system project had already solved this problem for data storage: pack thousands of values across slots, process them all with a single operation. We applied the same principle to inference:

**Before (original):** 143 queries = 143 encryptions + 17 gRPC calls + 143 dot products + 143 decryptions

**After (slot-packed):** 143 queries = 30 encryptions + 1 gRPC call + 30 scalar-multiplies + 1 decryption

The math is identical. The result is identical (100% accuracy match). But the amortized cost drops from **60.58 ms/query to 3.01 ms/query**.

---

## Test Results

All benchmarks run on Apple Silicon (M-series), Docker Desktop, 4 inference server containers + Redis.

### Distributed Inference: Original vs Enhanced

| Metric | Original (per-query) | Enhanced (slot-packed) | Improvement |
|--------|---------------------|----------------------|-------------|
| Mean latency | 60.58 ms | **3.01 ms** | **20.1x** |
| Throughput | 16.5 QPS | **331.6 QPS** | **20.1x** |
| Encrypt (amortized) | 9.76 ms | 2.19 ms | 4.5x |
| Network RTT (amortized) | 48.16 ms | 0.80 ms | 60x |
| Server inference (amortized) | 43.34 ms | 0.51 ms | 85x |
| Decrypt (amortized) | 2.28 ms | 0.02 ms | 114x |
| Accuracy vs plaintext | 100% | 100% | — |

### Cache Effect (Original Pipeline)

| Repeat Rate | Cache Hit Rate | Amortized Latency | Speedup |
|-------------|---------------|-------------------|---------|
| 0% | 0% | 60.20 ms | 1.00x |
| 25% | 21.5% | 47.27 ms | 1.27x |
| 50% | 39.0% | 36.87 ms | 1.63x |
| 75% | 58.0% | 25.58 ms | 2.35x |

Cache hit latency: **0.17 ms** (353x faster than a cache miss).

### Multi-Tenant Scaling (4 servers, no cache)

| Concurrent Clients | Aggregate QPS | Mean Latency | Scaling Efficiency |
|-------------------|--------------|-------------|-------------------|
| 1 | 16.5 | 60.6 ms | 100% |
| 2 | 26.3 | 74.5 ms | 80% |
| 4 | 42.3 | 90.5 ms | 64% |

Sub-linear scaling due to CPU contention on the CKKS math (the bottleneck is `libseal` C++ computation, not I/O).

### CKKS Compressed Store (50,000 rows x 13 columns)

| Store Type | Ciphertexts | Size | Single-Record Lookup | Encrypt Time |
|-----------|------------|------|---------------------|-------------|
| Naive column | 98 | 83.86 MB | 35.40 ms | 0.77s |
| Compressed (dict+LSH+pack) | 37 | 31.66 MB | **2.48 ms** | 0.35s |
| Reduction | 62% fewer | **62% smaller** | **14.3x faster** | 2.2x faster |

Quantization fidelity: 0.04% mean relative error at 12-bit.

### CKKS vs TFHE-rs: Neural Network Inference (13→16→8→1 MLP)

| Metric | CKKS | TFHE-rs | Ratio |
|--------|------|---------|-------|
| Per-sample inference | 578.9 ms | 56,720 ms | **98x slower** |
| Accuracy vs plaintext | 100% agreement | 40% (i16 overflow) | CKKS wins |
| Encrypted add | ~0.001 ms | 45.6 ms | — |
| Encrypted multiply | ~0.01 ms | 228.6 ms | — |
| Activation | x² (polynomial) | ReLU (exact) | TFHE more flexible |

### CKKS vs TFHE-rs: Raw Encryption Throughput (50K rows)

| Metric | CKKS Compressed | TFHE-rs (extrapolated) |
|--------|----------------|----------------------|
| Encrypt time | 0.35s | ~16.7 min |
| Encrypted size | 31.66 MB | ~85.63 GB |
| Per-value encrypt | ~0.0005 ms | 1.54 ms |
| Accuracy | ~0.04% error | Exact (0%) |

---

## Why Privacy-Preserving Compute Doesn't Natively Exist in Kubernetes

Kubernetes provides strong primitives for isolation (namespaces, network policies, RBAC, pod security), but **none of them protect data during computation**:

| K8s Feature | What it protects | What it doesn't protect |
|-------------|-----------------|------------------------|
| **TLS / mTLS (Istio/Cilium)** | Data in transit between pods | Data in memory once received by the pod |
| **Secrets / CSI volumes** | Data at rest (etcd encryption) | Data after it's loaded into a container's memory |
| **Network Policies** | Who can talk to whom | What happens to data once it arrives |
| **RBAC** | Who can deploy/manage workloads | What workloads do with the data they process |
| **Pod Security Standards** | Container privilege escalation | Application-level data exposure |
| **Confidential Containers (kata/SGX)** | TEE-backed memory encryption | Requires special hardware; side-channel vulnerabilities |

The fundamental gap: **Kubernetes trusts the workload.** Once your encrypted medical record reaches the inference pod and gets decrypted for processing, any code in that pod — including compromised dependencies, supply-chain attacks, or a malicious operator — has full access to your plaintext data.

Homomorphic encryption closes this gap: **the server pod never has the plaintext.** It receives ciphertext, computes on ciphertext, and returns ciphertext. The secret key never leaves the client.

### How Our Learnings Extend to K8s

Our distributed system already runs on Kubernetes (Kind cluster with Cilium CNI). The architecture maps directly:

```
┌─────────────────────────── Kubernetes Cluster ──────────────────────────┐
│                                                                         │
│  ┌─────────────┐    ┌──────────────────────────────────────────────┐   │
│  │ Client Pod   │    │ Inference StatefulSet (2-8 replicas, HPA)   │   │
│  │              │    │                                              │   │
│  │ - Secret key │    │ - Public CKKS context only (no secret key)  │   │
│  │ - Encrypt    │───▶│ - Receives encrypted features               │   │
│  │ - Decrypt    │◀───│ - Computes dot(W, enc(x)) + b on ciphertext│   │
│  │ - Bloom/cache│    │ - Returns encrypted result                  │   │
│  │   check      │    │ - NEVER sees plaintext input data           │   │
│  └─────────────┘    └──────────────────────────────────────────────┘   │
│         │                              │                                │
│         ▼                              ▼                                │
│  ┌─────────────┐            ┌──────────────────┐                       │
│  │ Redis Pod    │            │ ConfigMap         │                       │
│  │ - Bloom bits │            │ - Model weights   │                       │
│  │ - Cached     │            │   (plaintext, the │                       │
│  │   logits     │            │   model is not    │                       │
│  │   (per-      │            │   secret — only   │                       │
│  │   bucket)    │            │   the data is)    │                       │
│  └─────────────┘            └──────────────────┘                       │
│                                                                         │
│  HPA: scales inference pods 2→8 based on CPU (>70%)                    │
│  Cilium: eBPF-based networking, kube-proxy replacement                 │
│  Headless Service: DNS-based pod discovery for gRPC                    │
└─────────────────────────────────────────────────────────────────────────┘
```

**What this enables that Kubernetes alone cannot:**

1. **Zero-trust inference.** The inference pods are untrusted. Even if an attacker gains root on every inference pod, reads all memory, and exfiltrates everything — they get ciphertext. Useless without the secret key, which is only on the client.

2. **Regulatory compliance by construction.** GDPR, HIPAA, and PCI-DSS require data protection during processing. With HE, "processing" never touches plaintext. The compliance argument is mathematical, not procedural.

3. **Multi-tenant isolation without namespaces.** Multiple clients can share the same inference pods. Each client's data is encrypted with their own key. Even if results get mixed up or logged, they're indistinguishable ciphertext.

4. **Auditability.** The public CKKS context (171 MB, baked into the server image) is verifiable. Anyone can confirm the server has no secret key by inspecting the context file. The server literally cannot decrypt.

### Extending Further

| Extension | How | Impact |
|-----------|-----|--------|
| **GPU acceleration** | TenSEAL supports CUDA; slot-packed batches are embarrassingly parallel | 10-50x speedup on inference |
| **Confidential containers + HE** | Run HE inside SGX enclaves for defense-in-depth | Protects against even side-channel attacks on the HE implementation itself |
| **Federated HE** | Multiple clients contribute encrypted data; server trains on the combined encrypted dataset | Privacy-preserving federated learning without any party seeing others' data |
| **HE-aware autoscaling** | Custom HPA metrics based on ciphertext queue depth instead of CPU | Better scaling decisions since CPU utilization doesn't capture crypto workload shape |
| **Service mesh integration** | Istio/Cilium policy: only accept encrypted (serialized CKKS) payloads on inference ports | Enforce encryption at the network policy level — plaintext requests are rejected |

---

## Key Learnings

### What Works

1. **CKKS batching is everything.** The single biggest optimization is packing multiple values into CKKS slots. Going from 30/8192 slot utilization to 143/8192 gave us 20x speedup with zero accuracy loss.

2. **Caching dominates repeated workloads.** A Redis bloom filter check costs 0.17 ms. A cache miss costs 60 ms. At 50%+ repeat rates, caching alone gives 2x+ speedup.

3. **Dictionary + quantization compresses well.** 8-12 bit quantization with dictionary encoding reduces encrypted store size by 62% with <0.1% accuracy impact.

4. **CKKS is production-viable for linear models.** 3 ms amortized latency per query with slot packing. That's fast enough for real-time serving.

5. **The math is the bottleneck, not the infrastructure.** Server-side CKKS dot product (45 ms) is 70% of end-to-end latency. Optimizing gRPC, serialization, or network gives marginal gains. Optimizing the math (batching, slot packing) gives 20x.

### What Doesn't Work

1. **CKKS for neural networks is marginal.** A 13→16→8→1 MLP takes 579 ms per encrypted inference. Practical for batch scoring, not real-time serving.

2. **TFHE is impractical for bulk data.** Exact arithmetic with per-value encryption produces 85 GB encrypted storage for 50K records and takes 17 minutes to encrypt. Good for small-input logic circuits, not data processing.

3. **Paillier is dead.** Pure-Python implementation is 44x slower than CKKS despite being a simpler scheme. If a C-backed Paillier library existed with SIMD batching, it might compete. It doesn't.

4. **Multi-process parallelism has diminishing returns.** 4 workers give 2.6x speedup (65% efficiency). The GIL isn't the issue — memory bandwidth and cache contention on the `libseal` C++ layer are.

5. **Polynomial activation approximations diverge.** Sigmoid approximated as `0.5 + 0.197x - 0.004x^3` works for |z| < 5 but explodes outside that range. Always apply sigmoid client-side after decryption.

---

## Repository Structure

```
secwork/
├── README.md                          # This file
├── ckks_system/                       # Compressed CKKS encrypted data store
│   ├── main.py                        # End-to-end CKKS benchmark
│   ├── main_v2.py                     # Naive vs compressed store comparison
│   ├── nn_benchmark.py                # CKKS encrypted neural network inference
│   ├── ckks_store.py                  # Column-oriented encrypted store
│   ├── compressed_store.py            # Dictionary + LSH + packing store
│   ├── bloom_filter.py                # CKKS-backed bloom filter
│   ├── redis_cache.py                 # Encrypted LRU cache
│   ├── gateway.py                     # Tiered lookup orchestrator
│   ├── dataset.py                     # Synthetic financial data generator
│   ├── REPORT.md                      # Iteration-by-iteration findings
│   └── requirements.txt
├── privacyML/                         # Distributed encrypted inference system
│   ├── run_benchmark.py               # Local CKKS vs CKKS+cache benchmark
│   ├── docker-compose.yml             # 4 servers + Redis + benchmark client
│   ├── architecture.md                # Design doc and roadmap
│   ├── REVIEW.md                      # Deployment review and results
│   ├── src/                           # Core library
│   │   ├── client.py                  # CKKS encrypt/decrypt client
│   │   ├── server.py                  # CKKS inference server
│   │   ├── model.py                   # ML model training and export
│   │   ├── crypto_context.py          # CKKS context factory
│   │   ├── poly_approx.py            # Polynomial sigmoid approximation
│   │   ├── bloom_filter.py            # Client-side bloom filter
│   │   ├── hash_ring.py              # Consistent hash ring
│   │   ├── cache.py                   # Per-bucket result cache
│   │   └── benchmark.py              # Benchmarking harness
│   ├── distributed/                   # Docker/K8s deployment
│   │   ├── grpc_server.py            # gRPC server (original + packed mode)
│   │   ├── grpc_client.py            # gRPC client (original + slot-packed)
│   │   ├── combined_benchmark.py     # Original vs enhanced comparison
│   │   ├── benchmark_distributed.py  # Full distributed benchmark
│   │   ├── redis_adapters.py         # Redis bloom filter + cache
│   │   ├── context_generator.py      # CKKS context serialization
│   │   ├── proto/                    # gRPC protobuf definitions
│   │   ├── docker/                   # Dockerfiles + baked contexts
│   │   ├── k8s/                      # Kubernetes manifests
│   │   └── scripts/                  # Cluster setup automation
│   └── tests/                        # pytest test suite
├── tfhe_benchmark/                    # TFHE-rs comparison (Rust)
│   ├── src/main.rs                   # Encrypted inference benchmark
│   └── Cargo.toml
└── tfhe-rs/                          # Zama TFHE-rs library (cloned)
```

---

## Running the Benchmarks

### Prerequisites

- Python 3.10+ with `tenseal`, `numpy`, `scikit-learn`, `rich`, `grpcio`, `redis`, `mmh3`, `phe`
- Docker Desktop (for distributed benchmarks)
- Rust toolchain (for TFHE-rs comparison)

### Local CKKS Benchmarks

```bash
cd ckks_system
python3 main.py       # End-to-end CKKS system
python3 main_v2.py    # Naive vs compressed store
```

### Distributed Encrypted Inference

```bash
cd privacyML
docker compose up -d redis inference-0 inference-1 inference-2 inference-3
sleep 5
docker compose run --rm combined-benchmark   # Original vs Enhanced comparison
docker compose down
```

### Full Kubernetes Deployment

```bash
cd privacyML
bash distributed/scripts/setup-cluster.sh    # Kind + Cilium + deploy
kubectl apply -f distributed/k8s/client-job.yaml
kubectl logs -f job/privacyml-benchmark
kind delete cluster --name privacyml         # Cleanup
```

### TFHE-rs Comparison

```bash
cd tfhe_benchmark
cargo run --release
```

---

## Threat Model

| Threat | Protected? | How |
|--------|-----------|-----|
| Server reads plaintext input data | Yes | Server only receives CKKS ciphertext; has no secret key |
| Server returns wrong result | Partially | Client can verify with known test inputs; ZK proofs possible (future) |
| Network eavesdropping | Yes | Data is CKKS-encrypted (stronger than TLS — remains encrypted at rest on server) |
| Compromised server memory dump | Yes | Memory contains only ciphertext and public context |
| Model weight extraction | No | Weights are plaintext on server (they're the server's IP, not the client's data) |
| Traffic analysis (query timing/size) | No | Ciphertexts are fixed-size (~856 KB) but timing leaks exist |
| Redis cache contains plaintext logits | Partial risk | Logits alone don't reveal input features; defense: encrypt cache values |

---

## Citation

This project uses:
- [TenSEAL](https://github.com/OpenMined/TenSEAL) — Python wrapper for Microsoft SEAL (CKKS)
- [TFHE-rs](https://github.com/zama-ai/tfhe-rs) — Rust implementation of TFHE by Zama
- [CKKS scheme](https://eprint.iacr.org/2016/421) — Cheon, Kim, Kim, Song (2017)
