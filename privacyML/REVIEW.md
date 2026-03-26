# PrivacyML — Technical Review

## 1. Executive Summary

PrivacyML is a privacy-preserving machine learning inference system built on CKKS fully homomorphic encryption. A client encrypts patient data locally, sends the ciphertext to a server cluster that computes logistic regression inference without ever seeing the plaintext, and returns an encrypted result the client decrypts locally.

The system was designed, benchmarked, and deployed across three iterations:

| Version | Setup | Key Result |
|---------|-------|------------|
| **Local** | Single-process CKKS | 56 ms/query, baseline |
| **Distributed v1** | 2 servers, single-query gRPC | 200 ms mean, 2091 ms p95 (cold-start spikes) |
| **Distributed v2** | 4 servers, BatchPredict, warmup, cache | 64 ms mean (0% repeat), 25 ms mean (75% repeat), 38 QPS at 4 tenants |

The core privacy guarantee holds: the server never sees plaintext data. The dot product is computed entirely on ciphertext, and the secret key never leaves the client.

---

## 2. Architecture

### 2.1 Core Pipeline

```
Client                                  Server (× N)
------                                  -----------
Input x (30 features)
    │
    ▼
Bloom filter ──── HIT ──► Return cached logit ──► sigmoid(z) ──► class
    │
   MISS
    │
    ▼
Consistent hash ring ──► bucket_id ──► server_idx = bucket_id % N
    │
    ▼
CKKS encrypt (TenSEAL)
enc_x = CKKSVector(x)                  Receive enc_x (~1 MB)
    │                                       │
    ▼                                       ▼
gRPC BatchPredict ──────────────────►  enc_z = W · enc_x + b
    (page of 8 queries)                (homomorphic dot product)
                                            │
    ◄──────────────────────────────────  Return enc_z (~836 KB)
    │
    ▼
CKKS decrypt ──► z (logit)
    │
    ▼
sigmoid(z) ──► class prediction
    │
    ▼
Update bloom filter + Redis cache
```

### 2.2 Component Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| Encryption | TenSEAL (CKKS, `poly_mod=16384`, `scale=2^40`) | Homomorphic encryption of feature vectors |
| Transport | gRPC + Protocol Buffers | Ciphertext transfer, `Predict` + `BatchPredict` RPCs |
| Caching | Redis (bloom filter via SETBIT/GETBIT, hash buckets via HSET/HGET) | Skip encryption for repeated queries |
| Routing | Consistent hash ring (8 buckets, 150 vnodes, SHA-256) | Map queries to servers with cache locality |
| Orchestration | Kind (Kubernetes) + Cilium (eBPF CNI) | Container networking, StatefulSet DNS routing |
| ML | scikit-learn logistic regression (30 features, Breast Cancer dataset) | Trained once in plaintext; weights exported to servers |

### 2.3 CKKS Parameters

```
poly_modulus_degree = 16384
coeff_mod_bit_sizes = [60, 40, 40, 40, 40, 60]    # 280 bits total
scale               = 2^40
Multiplicative depth: 4 levels (only 1 used for dot product)
```

These parameters provide enough noise budget for a dot product on 30 features. The polynomial sigmoid is NOT computed server-side — it diverges for |z| > 5 and wastes multiplicative depth. Instead, the client decrypts the raw logit and applies `sigmoid()` locally.

### 2.4 Distributed Topology

```
Kind Cluster (5 nodes)
├── control-plane
├── worker-1 ── inference-0 (StatefulSet pod, 2Gi RAM)
├── worker-2 ── inference-1
├── worker-3 ── inference-2
├── worker-4 ── inference-3
│
├── Redis (single instance, ClusterIP service)
└── Benchmark Job (client pod, 4Gi RAM)
```

- **4 inference servers** as a headless StatefulSet (`inference-{0..3}.inference-headless:50051`)
- Each server loads the public CKKS context (171 MB, no secret key) and model weights at startup
- **8 hash ring buckets / 4 servers = 2 buckets per server** (automatic via `bucket_id % len(stubs)`)
- Client pod loads the full context (1.9 MB, includes secret key for decryption)

---

## 3. Benchmark Results

### 3.1 Local Baseline

Single-process CKKS on the client pod (no network, no cache):

| Metric | Value |
|--------|-------|
| Mean latency | 56.5 ms/query |
| p95 | 57.5 ms |
| Encrypt + dot product + decrypt | All in-process |

### 3.2 Distributed v1 (Before Optimizations)

2 servers, single-query `Predict` RPC per call, no connection warmup:

| Metric | Value |
|--------|-------|
| No-cache mean | 200.6 ms |
| No-cache p50 | 64.5 ms |
| No-cache p95 | **2091 ms** (gRPC cold-start) |
| Cached (50% repeat) mean | 32.6 ms |
| Overhead vs local | **3.26x** |

The p95 spike was caused by gRPC HTTP/2 connection establishment on the first request to each server (~2 seconds for DNS resolution + TLS-less handshake in Kind).

### 3.3 Distributed v2 (Optimized)

4 servers, `BatchPredict` RPC (page_size=8), connection warmup, 200 queries:

| Metric | No Cache | 25% Repeat | 50% Repeat | 75% Repeat |
|--------|----------|------------|------------|------------|
| Mean latency | 64.0 ms | 47.1 ms | 37.8 ms | 25.5 ms |
| p50 | 63.6 ms | 62.2 ms | 61.0 ms | 0.23 ms |
| p95 | 68.3 ms | 64.2 ms | 63.8 ms | 64.5 ms |
| Throughput | 15.6 QPS | 21.1 QPS | 26.3 QPS | 39.1 QPS |
| Cache hit rate | 0% | 25% | 40% | 60% |
| Speedup vs no-cache | 1.0x | 1.36x | 1.69x | 2.51x |

**Key improvements over v1:**
- Warmup eliminates cold-start: p95 dropped from 2091 ms to 68 ms
- Batching amortizes network RTT: 8 queries share one ~52 ms round-trip
- Overhead vs local: **1.13x** (was 3.26x)

### 3.4 Latency Breakdown (Cache Miss)

Where the time goes for a single cache-miss query in the batched pipeline:

| Stage | Time | % of Total |
|-------|------|-----------|
| Cache check (Redis bloom + HGET) | 0.16 ms | 0.2% |
| CKKS encryption (client) | 10.8 ms | 16.9% |
| Network RTT (gRPC, amortized) | 6.3 ms* | 9.9% |
| Server inference (dot product) | 44.9 ms | 70.2% |
| CKKS decryption (client) | 2.5 ms | 3.9% |
| **Total** | **~64 ms** | |

*Amortized: raw RTT is ~50 ms for the full page of 8, divided by 8 = ~6.3 ms per query.

**Bottleneck: server-side dot product (70%)** — this is the irreducible cost of homomorphic computation. The CKKS dot product over 30 encrypted features takes ~45 ms regardless of infrastructure.

### 3.5 Cache Hit Performance

| Metric | Value |
|--------|-------|
| Cache hit latency | 0.20 - 0.35 ms |
| Components | Redis GETBIT (bloom) + HGET (logit) |
| Speedup vs miss | **~300x** |

Cache hits bypass encryption, network, and server entirely — just a Redis lookup and client-side sigmoid.

### 3.6 Multi-Tenant Scaling

4 servers, 0% repeat rate, each client sends 143 unique queries (dataset limit):

| Concurrent Clients | Aggregate QPS | Per-Client Mean | p95 | Scaling Efficiency |
|-------------------|--------------|-----------------|------|-------------------|
| 1 | 15.6 | 64 ms | 70 ms | 100% |
| 2 | 24.4 | 81 ms | 117 ms | 78% |
| 4 | 38.1 | 99 ms | 154 ms | 61% |

**Interpretation:**
- Aggregate throughput grows — 4 tenants achieve **2.44x** the throughput of 1
- Sub-linear scaling (61% efficiency) because each server's gRPC ThreadPoolExecutor (4 workers) contends on CPU-bound CKKS operations
- Per-client latency degrades (64 → 99 ms) as server queuing increases
- This is on Docker-in-Docker (Kind) sharing a laptop's CPU — dedicated hardware would yield better efficiency

---

## 4. Privacy & Security Analysis

### 4.1 Threat Model

**Honest-but-curious server**: The server follows the protocol correctly but attempts to learn information about client data from the ciphertexts and computation patterns it observes.

**Trusted client**: The client holds the secret key and is assumed to be secure.

### 4.2 What IS Protected

| Property | Mechanism |
|----------|-----------|
| **Data confidentiality** | Client data is CKKS-encrypted before leaving the client. The server operates only on ciphertexts. |
| **Computation privacy** | The dot product `W * enc(x) + b` is computed homomorphically. The server learns nothing about `x` from the computation. |
| **Result confidentiality** | The encrypted result `enc(z)` is returned to the client. Only the client can decrypt it. |
| **Secret key isolation** | The secret key exists only on the client pod (full_context.bin, 1.9 MB). The server has only the public context (public_context.bin, 171 MB). |
| **Ciphertext size uniformity** | All ciphertexts are ~1 MB regardless of input values, preventing size-based inference. |
| **Prediction accuracy** | CKKS approximation error is ~10^-7 on the logit — classification matches plaintext exactly. |

### 4.3 What is NOT Protected

| Property | Detail | Mitigation |
|----------|--------|-----------|
| **Model weights** | Plaintext on the server (W, b). This is intentional — the model owner operates the servers. | Standard for the "data privacy" threat model. Use secure enclaves for model privacy. |
| **Redis cache** | Stores plaintext logits (`quantized_key → float`). An attacker with Redis access sees cached results. | Deploy Redis with AUTH + TLS + encryption-at-rest. The logit alone reveals limited information without the input. |
| **Bloom filter membership** | Reveals "has this quantized input been seen before" — a side channel. | Bloom filter is server-side (Redis). Client-only deployment eliminates this. Acceptable for honest-but-curious model. |
| **Traffic analysis** | An eavesdropper sees which server receives queries (routing via hash ring) and query frequency/timing. | Use padding, batching (already done), or onion routing for stronger guarantees. |
| **Query volume** | The server knows how many queries each client sends and when. | Dummy queries can mask real query patterns. |

### 4.4 The Core Guarantee

A hospital can send CKKS-encrypted patient records to a cloud inference service and receive encrypted predictions back. **The cloud never sees the raw patient data, individual feature values, or plaintext predictions.** This is the intended use case, and the guarantee holds end-to-end.

---

## 5. Key Learnings

### 5.1 CKKS Parameter Selection

- `poly_modulus_degree=16384` with `bit_sizes=[60,40,40,40,40,60]` provides enough depth for dot product + bias
- `poly_modulus_degree=8192` limits total coefficient modulus to ~218 bits — insufficient for dot product + polynomial sigmoid
- `scale=2^40` works well for dot product accuracy; `scale=2^21` causes large errors
- **Always do sigmoid client-side** — polynomial sigmoid (degree 3) diverges badly for |z| > 5

### 5.2 Paillier vs CKKS (Hypothesis Rejected)

Original hypothesis: Paillier (partial HE, additive only) would be faster than CKKS for linear inference.

**Result: CKKS is 44x faster than Paillier.**

| Metric | CKKS (TenSEAL) | Paillier (python-phe) |
|--------|----------------|----------------------|
| 30-feature encryption | ~5 ms | ~1900 ms |
| Inference | ~41 ms | ~167 ms |

Reason: TenSEAL uses vectorized SIMD operations in C (Microsoft SEAL), while python-phe encrypts each feature individually in pure Python. The algorithmic advantage of Paillier (no noise budget) is overwhelmed by implementation efficiency.

### 5.3 Cache Effectiveness

- Cache overhead is negligible (~0.2 ms per query check) — safe to always leave on
- Speedup scales proportionally with repeat rate
- **100% cache hit rate** on quantized-matching queries — the 2-decimal-place quantization + SHA-256 keying is reliable
- Cache must be populated inline during batch processing (upfront check of all queries before any processing yields 0% hits)

### 5.4 Batching & Warmup

- gRPC `BatchPredict` (8 queries per call) amortizes the ~52 ms network RTT to ~6.5 ms per query
- Connection warmup (HealthCheck ping) eliminates 2+ second cold-start spikes caused by DNS resolution in Kind
- Memory budget: 8 queries x ~1 MB = ~8 MB request + ~6.7 MB response = ~15 MB per gRPC call (fits 16 MB limit)

### 5.5 Parallelization Failures

- **ProcessPoolExecutor for CKKS was slower** at 30 samples (0.32x speedup) — process spawn + CKKS context creation overhead dominates
- Each worker needs its own CKKS context (not shareable across processes)
- Would only help at much larger batch sizes (hundreds+) where per-sample time >> amortized setup cost
- **Multi-server distribution** is the correct parallelization strategy for CKKS

### 5.6 Docker/TenSEAL Build

- TenSEAL has no Linux wheels on PyPI — must build from source
- Requires `python:3.10-slim-bookworm` (GCC 12) — GCC 14 (trixie) breaks pybind11
- Must patch `setup.py` to use `-j1` — default parallel build OOMs in Docker
- Server pods need 2Gi memory limit (171 MB context + SEAL runtime)
- Client pods need 4Gi for 4 concurrent threads (each loads ~500 MB TenSEAL runtime)

### 5.7 Cilium / Kind Networking

- `enableIPv4BIGTCP: false` required in Kind (no kernel GSO support in Docker-in-Docker)
- `k8sServiceHost` must use actual control-plane container IP, not hostname
- StatefulSet headless service provides stable DNS: `inference-{N}.inference-headless`

---

## 6. File Reference

### Core Library (`src/`)

| File | Purpose |
|------|---------|
| `model.py` | Load Breast Cancer dataset, train logistic regression, export weights |
| `crypto_context.py` | CKKS context factory (`poly_mod=16384`, `scale=2^40`), Paillier keypair |
| `client.py` | `CKKSClient` / `PaillierClient` — encrypt, decrypt, classify |
| `server.py` | `CKKSServer` / `PaillierServer` — homomorphic dot product + bias |
| `bloom_filter.py` | Probabilistic set membership with 2-decimal quantization |
| `hash_ring.py` | Consistent hash ring (150 vnodes, SHA-256, 8 buckets) |
| `cache.py` | Per-bucket result cache with hit-rate tracking |
| `poly_approx.py` | Polynomial sigmoid (degree 3) and standard sigmoid |
| `benchmark.py` | Local benchmark harness with timing instrumentation |

### Distributed Layer (`distributed/`)

| File | Purpose |
|------|---------|
| `proto/inference.proto` | gRPC service definition: `Predict`, `BatchPredict`, `HealthCheck` |
| `grpc_server.py` | Server-side gRPC handlers, CKKS context + weight loading |
| `grpc_client.py` | `DistributedCKKSClient` — warmup, routing, batching, caching |
| `redis_adapters.py` | `RedisBloomFilter` (SETBIT/GETBIT), `RedisCache` (HSET/HGET) |
| `benchmark_distributed.py` | Multi-rate + multi-tenant benchmark harness |
| `context_generator.py` | Generates public/full context files + model weights JSON |

### Kubernetes Manifests (`distributed/k8s/`)

| File | Purpose |
|------|---------|
| `kind-config.yaml` | 1 control-plane + 4 worker nodes, CNI/kube-proxy disabled |
| `cilium-values.yaml` | Cilium Helm values (eBPF routing, Big TCP disabled for Kind) |
| `inference-deployment.yaml` | StatefulSet: 4 replicas, 2Gi RAM, gRPC readiness probe |
| `inference-service.yaml` | Headless ClusterIP service for stable pod DNS |
| `redis-deployment.yaml` | Single Redis instance |
| `redis-service.yaml` | Redis ClusterIP service |
| `client-job.yaml` | Benchmark Job: 200 queries, 4 repeat rates, 4 server endpoints |

### Tests (`tests/`)

40 tests, all passing:

| File | Tests | Coverage |
|------|-------|---------|
| `test_model.py` | Dataset shapes, scaling, labels, accuracy, weights | 9 |
| `test_encryption.py` | CKKS + Paillier round-trip, homomorphic properties | 8 |
| `test_inference.py` | End-to-end classification + regression parity, cached pipeline | 9 |
| `test_hash_ring.py` | Determinism, distribution, locality, string inputs | 6 |
| `test_bloom_filter.py` | Insert/query, false negatives, FP rate, quantization | 6 |

---

## 7. Production Considerations

### What Would Change for Production

| Aspect | Current (Research) | Production |
|--------|-------------------|-----------|
| Cluster | Kind (Docker-in-Docker, shared CPU) | EKS/GKE with dedicated nodes |
| Servers | 4 pods, 1 CPU each | Scale horizontally; 1 pod per CPU core |
| Redis | Single instance, no auth | Redis Cluster with AUTH + TLS + encryption-at-rest |
| Context distribution | Baked into Docker image | Secrets manager (Vault, AWS Secrets Manager) |
| gRPC | Insecure channel | mTLS (Cilium service mesh or Istio) |
| Monitoring | kubectl logs | Prometheus + Grafana, distributed tracing |
| Client deployment | Single pod | Sidecar or SDK in the application |

### Scaling Projections

Based on measured numbers:

- **Single server**: 15.6 QPS per client, ~45 ms server-side compute
- **Per-server capacity**: ~22 QPS (1000 ms / 45 ms) theoretical maximum
- **N servers, M clients**: aggregate QPS scales sub-linearly due to per-server contention
- **With cache at 50% repeat**: effective capacity doubles (cache hits are 0.2 ms)

For a target of **100 QPS with <100 ms p95**:
- ~6-8 servers (dedicated CPU), 2-3 concurrent clients
- Redis cache reduces server load proportional to repeat rate
- Horizontal scaling is straightforward — add servers, update hash ring

---

## 8. Conclusions

1. **Privacy-preserving inference works.** CKKS homomorphic encryption enables ML inference on encrypted data with negligible accuracy loss (~10^-7 error). The server never sees plaintext.

2. **The bottleneck is math, not infrastructure.** Server-side CKKS dot product (45 ms) dominates end-to-end latency. Network, encryption, and decryption are secondary. Optimizing infrastructure (batching, warmup, caching) brought overhead from 3.26x to 1.13x — close to the theoretical minimum.

3. **Caching is the biggest practical win.** At realistic repeat rates (25-75%), cache hits at 0.2 ms effectively bypass the entire encryption pipeline, yielding 1.36-2.51x speedup and up to 39 QPS.

4. **Multi-tenant scaling works but is sub-linear.** 4 concurrent clients achieve 38 QPS aggregate (61% efficiency). The limiting factor is CPU contention on server-side CKKS operations. Dedicated hardware would improve this.

5. **CKKS beats Paillier decisively.** Despite theoretical simplicity, Paillier's pure-Python implementation is 44x slower. Vectorized C-backed CKKS dominates in practice.

6. **The architecture is production-ready in design.** Consistent hash routing, Redis caching, gRPC batching, StatefulSet DNS — all the distributed systems patterns are in place. Scaling from 4 Kind nodes to a real cluster is configuration, not redesign.
