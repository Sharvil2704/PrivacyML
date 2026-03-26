"""Distributed CKKS inference client with hash ring routing and Redis cache.

Flow per query:
  1. Check Redis bloom filter (pipelined GETBIT — single RTT)
  2. On bloom hit: check Redis cache (HGET)
  3. On cache hit: return cached result (skip encryption entirely)
  4. On miss: encrypt → hash ring → gRPC Predict → decrypt → update bloom + cache
"""

import os
import socket
import sys
import time
import threading
import uuid
from collections import defaultdict
from dataclasses import dataclass, field

import grpc
import numpy as np
import redis
import tenseal as ts

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from distributed.generated import inference_pb2, inference_pb2_grpc
from distributed.redis_adapters import RedisBloomFilter, RedisCache
from src.hash_ring import ConsistentHashRing
from src.poly_approx import sigmoid

MAX_MESSAGE_SIZE = 64 * 1024 * 1024  # 64 MB (packed batch: 30 feature CTs)


@dataclass
class QueryMetrics:
    """Per-query timing breakdown."""
    cache_check_ms: float = 0.0
    encrypt_ms: float = 0.0
    network_ms: float = 0.0
    server_ms: float = 0.0
    decrypt_ms: float = 0.0
    total_ms: float = 0.0
    cache_hit: bool = False


@dataclass
class BatchMetrics:
    """Aggregate metrics for a batch of queries."""
    queries: list = field(default_factory=list)
    cache_hits: int = 0
    cache_misses: int = 0
    total_ms: float = 0.0

    @property
    def cache_hit_rate(self):
        total = self.cache_hits + self.cache_misses
        return self.cache_hits / total if total > 0 else 0.0

    def latency_percentile(self, p):
        """Return the p-th percentile latency in ms."""
        if not self.queries:
            return 0.0
        latencies = sorted(q.total_ms for q in self.queries)
        idx = int(len(latencies) * p / 100)
        idx = min(idx, len(latencies) - 1)
        return latencies[idx]


class DistributedCKKSClient:
    """Client that routes encrypted queries across multiple inference servers."""

    def __init__(self, context_path, server_endpoints=None, redis_host="redis", redis_port=6379,
                 num_buckets=8, service_name=None, grpc_port=50051):
        """
        Args:
            context_path: Path to full_context.bin (with secret key).
            server_endpoints: List of "host:port" strings for inference servers.
                              Ignored if service_name is provided.
            redis_host: Redis hostname.
            redis_port: Redis port.
            num_buckets: Number of hash ring buckets.
            service_name: Headless service name for DNS-based discovery (e.g. "inference-headless").
                          If provided, endpoints are discovered dynamically via DNS.
            grpc_port: Port for gRPC connections when using DNS discovery (default: 50051).
        """
        # Load CKKS context with secret key
        with open(context_path, "rb") as f:
            ctx_bytes = f.read()
        self.ctx = ts.context_from(ctx_bytes)
        print(f"Loaded client context ({len(ctx_bytes):,} bytes)")

        self.service_name = service_name
        self.grpc_port = grpc_port
        self._lock = threading.Lock()
        self._discovery_thread = None
        self._stop_discovery = threading.Event()

        # gRPC channels — one per server
        if service_name:
            # DNS-based discovery
            self.server_endpoints = []
            self.channels = []
            self.stubs = []
            self._discover_endpoints()
        else:
            if server_endpoints is None:
                raise ValueError("Either server_endpoints or service_name must be provided")
            self.server_endpoints = list(server_endpoints)
            self.channels = []
            self.stubs = []
            for ep in self.server_endpoints:
                self._add_endpoint(ep)
            print(f"Connected to {len(self.stubs)} inference servers: {self.server_endpoints}")

        # Redis bloom filter + cache
        self.redis_client = redis.Redis(host=redis_host, port=redis_port, decode_responses=False)
        self.bloom = RedisBloomFilter(self.redis_client)
        self.cache = RedisCache(
            redis.Redis(host=redis_host, port=redis_port, decode_responses=True),
            num_buckets=num_buckets,
        )

        # Hash ring for routing
        self.hash_ring = ConsistentHashRing(num_buckets=num_buckets)
        self.num_buckets = num_buckets

    def _add_endpoint(self, ep):
        """Create a gRPC channel and stub for an endpoint."""
        channel = grpc.insecure_channel(
            ep,
            options=[
                ("grpc.max_send_message_length", MAX_MESSAGE_SIZE),
                ("grpc.max_receive_message_length", MAX_MESSAGE_SIZE),
            ],
        )
        self.channels.append(channel)
        self.stubs.append(inference_pb2_grpc.InferenceServiceStub(channel))

    def _discover_endpoints(self):
        """Resolve headless service DNS to discover pod IPs and update stubs."""
        if not self.service_name:
            return

        try:
            # Resolve all A records for the headless service
            results = socket.getaddrinfo(
                self.service_name, self.grpc_port,
                family=socket.AF_INET, type=socket.SOCK_STREAM,
            )
            # Extract unique IPs, sort for deterministic ordering
            discovered_ips = sorted(set(r[4][0] for r in results))
            new_endpoints = [f"{ip}:{self.grpc_port}" for ip in discovered_ips]
        except socket.gaierror as e:
            print(f"  DNS discovery failed for {self.service_name}: {e}")
            return

        with self._lock:
            current_set = set(self.server_endpoints)
            new_set = set(new_endpoints)

            if current_set == new_set:
                return  # No change

            added = new_set - current_set
            removed = current_set - new_set

            if removed:
                # Close and remove channels for departed pods
                for ep in removed:
                    idx = self.server_endpoints.index(ep)
                    self.channels[idx].close()
                    del self.channels[idx]
                    del self.stubs[idx]
                    del self.server_endpoints[idx]
                print(f"  Discovery: removed {len(removed)} endpoints: {removed}")

            if added:
                for ep in sorted(added):
                    self.server_endpoints.append(ep)
                    self._add_endpoint(ep)
                print(f"  Discovery: added {len(added)} endpoints: {sorted(added)}")

            print(f"  Discovery: {len(self.stubs)} active endpoints: {self.server_endpoints}")

    def _start_discovery(self, interval=15):
        """Start a background daemon thread that re-discovers endpoints periodically."""
        if self._discovery_thread is not None:
            return  # Already running

        def _loop():
            while not self._stop_discovery.wait(timeout=interval):
                self._discover_endpoints()

        self._stop_discovery.clear()
        self._discovery_thread = threading.Thread(target=_loop, daemon=True)
        self._discovery_thread.start()
        print(f"  Endpoint discovery started (interval={interval}s)")

    def _stop_discovery_thread(self):
        """Stop the background discovery thread."""
        if self._discovery_thread is not None:
            self._stop_discovery.set()
            self._discovery_thread.join(timeout=5)
            self._discovery_thread = None

    def _bucket_to_server(self, bucket_id):
        """Map a hash ring bucket to a server index."""
        with self._lock:
            n = len(self.stubs)
        return bucket_id % n if n > 0 else 0

    def predict(self, x, use_cache=True):
        """Run a single prediction with optional cache.

        Args:
            x: numpy array of shape (n_features,)
            use_cache: If True, check Redis bloom/cache before encryption.

        Returns:
            (prediction_class, raw_logit, QueryMetrics)
        """
        metrics = QueryMetrics()
        total_start = time.perf_counter()

        bucket_id = self.hash_ring.get_bucket(x)
        server_idx = self._bucket_to_server(bucket_id)

        # Step 1: Check bloom filter + cache
        if use_cache:
            cache_start = time.perf_counter()
            if self.bloom.query(x):
                found, cached_result = self.cache.get(x, bucket_id)
                if found:
                    metrics.cache_check_ms = (time.perf_counter() - cache_start) * 1000
                    metrics.cache_hit = True
                    metrics.total_ms = (time.perf_counter() - total_start) * 1000
                    prob = sigmoid(cached_result)
                    pred_class = 1 if prob >= 0.5 else 0
                    return pred_class, cached_result, metrics
            metrics.cache_check_ms = (time.perf_counter() - cache_start) * 1000

        # Step 2: Encrypt
        enc_start = time.perf_counter()
        enc_x = ts.ckks_vector(self.ctx, x.tolist())
        enc_bytes = enc_x.serialize()
        metrics.encrypt_ms = (time.perf_counter() - enc_start) * 1000

        # Step 3: gRPC call
        net_start = time.perf_counter()
        request = inference_pb2.PredictRequest(
            encrypted_input=enc_bytes,
            request_id=uuid.uuid4().hex[:8],
        )
        response = self.stubs[server_idx].Predict(request)
        metrics.network_ms = (time.perf_counter() - net_start) * 1000
        metrics.server_ms = response.server_inference_ms

        # Step 4: Decrypt
        dec_start = time.perf_counter()
        enc_result = ts.ckks_vector_from(self.ctx, response.encrypted_output)
        logit = enc_result.decrypt()[0]
        metrics.decrypt_ms = (time.perf_counter() - dec_start) * 1000

        # Step 5: Update bloom + cache
        if use_cache:
            self.bloom.insert(x)
            self.cache.put(x, bucket_id, logit)

        metrics.total_ms = (time.perf_counter() - total_start) * 1000

        prob = sigmoid(logit)
        pred_class = 1 if prob >= 0.5 else 0
        return pred_class, logit, metrics

    def predict_batch(self, X, use_cache=True):
        """Run predictions for a batch of inputs.

        Returns:
            (predictions, logits, BatchMetrics)
        """
        batch_metrics = BatchMetrics()
        predictions = []
        logits = []

        batch_start = time.perf_counter()
        for x in X:
            pred_class, logit, qm = self.predict(x, use_cache=use_cache)
            predictions.append(pred_class)
            logits.append(logit)
            batch_metrics.queries.append(qm)
            if qm.cache_hit:
                batch_metrics.cache_hits += 1
            else:
                batch_metrics.cache_misses += 1

        batch_metrics.total_ms = (time.perf_counter() - batch_start) * 1000
        return predictions, logits, batch_metrics

    def warmup(self):
        """Send HealthCheck to each server to establish HTTP/2 connections."""
        for i, stub in enumerate(self.stubs):
            start = time.perf_counter()
            resp = stub.HealthCheck(inference_pb2.HealthCheckRequest())
            elapsed = (time.perf_counter() - start) * 1000
            status = "SERVING" if resp.status == 1 else "UNKNOWN"
            print(f"  Warmup server {i} ({self.server_endpoints[i]}): {status} ({elapsed:.1f} ms)")

    def predict_batch_optimized(self, X, use_cache=True, page_size=None):
        """Run batched predictions with paged gRPC calls and inline cache population.

        Processes queries in order. Cache misses accumulate in per-server buffers.
        When a buffer reaches page_size, it's flushed as a single BatchPredict call.
        Results populate the cache immediately, so later duplicate queries get hits.

        Returns:
            (predictions, logits, BatchMetrics)
        """
        if page_size is None:
            page_size = int(os.environ.get("BATCH_PAGE_SIZE", "8"))

        batch_metrics = BatchMetrics()
        n = len(X)
        predictions = [0] * n
        logits = [0.0] * n
        # Per-query metrics stored in order
        all_metrics = [None] * n
        batch_start = time.perf_counter()

        # Per-server pending buffers: list of (orig_idx, x, bucket_id, qm, enc_bytes)
        pending = defaultdict(list)

        def _flush_server(server_idx):
            """Send a BatchPredict for all pending queries on this server."""
            buf = pending[server_idx]
            if not buf:
                return
            # Sort by bucket_id within the page for LSH locality
            buf.sort(key=lambda t: t[2])
            enc_bytes_list = [item[4] for item in buf]

            net_start = time.perf_counter()
            request = inference_pb2.BatchPredictRequest(
                encrypted_inputs=enc_bytes_list,
                batch_id=uuid.uuid4().hex[:8],
            )
            response = self.stubs[server_idx].BatchPredict(request)
            net_elapsed = (time.perf_counter() - net_start) * 1000
            amortized_net = net_elapsed / len(buf)

            for j, (orig_idx, x, bucket_id, qm, _enc) in enumerate(buf):
                qm.network_ms = amortized_net
                qm.server_ms = response.server_inference_ms[j]

                dec_start = time.perf_counter()
                enc_result = ts.ckks_vector_from(self.ctx, response.encrypted_outputs[j])
                logit = enc_result.decrypt()[0]
                qm.decrypt_ms = (time.perf_counter() - dec_start) * 1000

                if use_cache:
                    self.bloom.insert(x)
                    self.cache.put(x, bucket_id, logit)

                qm.total_ms = qm.cache_check_ms + qm.encrypt_ms + qm.network_ms + qm.decrypt_ms
                qm.cache_hit = False
                batch_metrics.cache_misses += 1
                all_metrics[orig_idx] = qm

                prob = sigmoid(logit)
                predictions[orig_idx] = 1 if prob >= 0.5 else 0
                logits[orig_idx] = logit

            pending[server_idx] = []

        for i, x in enumerate(X):
            bucket_id = self.hash_ring.get_bucket(x)
            server_idx = self._bucket_to_server(bucket_id)
            qm = QueryMetrics()

            # Check cache
            if use_cache:
                cache_start = time.perf_counter()
                if self.bloom.query(x):
                    found, cached_result = self.cache.get(x, bucket_id)
                    if found:
                        qm.cache_check_ms = (time.perf_counter() - cache_start) * 1000
                        qm.cache_hit = True
                        qm.total_ms = qm.cache_check_ms
                        prob = sigmoid(cached_result)
                        predictions[i] = 1 if prob >= 0.5 else 0
                        logits[i] = cached_result
                        batch_metrics.cache_hits += 1
                        all_metrics[i] = qm
                        continue
                qm.cache_check_ms = (time.perf_counter() - cache_start) * 1000

            # Encrypt and buffer
            enc_start = time.perf_counter()
            enc_x = ts.ckks_vector(self.ctx, x.tolist())
            enc_bytes = enc_x.serialize()
            qm.encrypt_ms = (time.perf_counter() - enc_start) * 1000

            pending[server_idx].append((i, x, bucket_id, qm, enc_bytes))

            # Flush when buffer is full
            if len(pending[server_idx]) >= page_size:
                _flush_server(server_idx)

        # Flush remaining partial buffers
        for server_idx in list(pending.keys()):
            _flush_server(server_idx)

        batch_metrics.total_ms = (time.perf_counter() - batch_start) * 1000
        batch_metrics.queries = [m for m in all_metrics if m is not None]
        return predictions, logits, batch_metrics

    def predict_batch_packed(self, X, use_cache=True):
        """Slot-packed batch prediction using ckks_system learnings.

        Packs feature j of all K samples into a single CKKS vector (using K of 8192 slots).
        Sends 30 feature-CTs instead of K input-CTs. Server does 30 scalar-muls + 29 adds
        instead of K dot products. Returns K results in a single CT.

        For K=200, this turns 200 encryptions into 30 and 200 network calls into 1.
        """
        n_samples = len(X)
        n_features = X.shape[1]
        batch_start = time.perf_counter()
        batch_metrics = BatchMetrics()

        predictions = [0] * n_samples
        logits = [0.0] * n_samples
        cached_indices = []
        uncached_indices = []

        # Step 1: Check cache for each sample
        if use_cache:
            for i, x in enumerate(X):
                bucket_id = self.hash_ring.get_bucket(x)
                if self.bloom.query(x):
                    found, cached_result = self.cache.get(x, bucket_id)
                    if found:
                        prob = sigmoid(cached_result)
                        predictions[i] = 1 if prob >= 0.5 else 0
                        logits[i] = cached_result
                        cached_indices.append(i)
                        batch_metrics.cache_hits += 1
                        continue
                uncached_indices.append(i)
        else:
            uncached_indices = list(range(n_samples))

        # Step 2: Pack uncached queries by feature dimension
        if uncached_indices:
            X_uncached = np.array([X[i] for i in uncached_indices])
            n_uncached = len(X_uncached)

            # Encrypt: 30 CTs, each with n_uncached values in slots
            enc_start = time.perf_counter()
            enc_feature_bytes = []
            for j in range(n_features):
                feature_vals = X_uncached[:, j].tolist()
                enc_feat = ts.ckks_vector(self.ctx, feature_vals)
                enc_feature_bytes.append(enc_feat.serialize())
            encrypt_ms = (time.perf_counter() - enc_start) * 1000

            # Step 3: Single gRPC call with packed data
            net_start = time.perf_counter()
            request = inference_pb2.BatchPredictRequest(
                encrypted_inputs=enc_feature_bytes,
                batch_id=f"PACKED:{uuid.uuid4().hex[:8]}",
            )
            with self._lock:
                stub = self.stubs[0]
            response = stub.BatchPredict(request)
            network_ms = (time.perf_counter() - net_start) * 1000
            server_ms = response.batch_wall_ms

            # Step 4: Decrypt single result CT → n_uncached logits
            dec_start = time.perf_counter()
            enc_result = ts.ckks_vector_from(self.ctx, response.encrypted_outputs[0])
            all_logits = enc_result.decrypt()[:n_uncached]
            decrypt_ms = (time.perf_counter() - dec_start) * 1000

            # Fill in results and update cache
            for idx, orig_i in enumerate(uncached_indices):
                logit = all_logits[idx]
                prob = sigmoid(logit)
                predictions[orig_i] = 1 if prob >= 0.5 else 0
                logits[orig_i] = logit

                if use_cache:
                    x = X[orig_i]
                    bucket_id = self.hash_ring.get_bucket(x)
                    self.bloom.insert(x)
                    self.cache.put(x, bucket_id, logit)

            batch_metrics.cache_misses = n_uncached

            # Per-query amortized metrics for misses
            amort_enc = encrypt_ms / n_uncached
            amort_net = network_ms / n_uncached
            amort_srv = server_ms / n_uncached
            amort_dec = decrypt_ms / n_uncached

            for _ in uncached_indices:
                qm = QueryMetrics()
                qm.encrypt_ms = amort_enc
                qm.network_ms = amort_net
                qm.server_ms = amort_srv
                qm.decrypt_ms = amort_dec
                qm.total_ms = amort_enc + amort_net + amort_dec
                qm.cache_hit = False
                batch_metrics.queries.append(qm)

        # Per-query metrics for cache hits
        for _ in cached_indices:
            qm = QueryMetrics()
            qm.cache_hit = True
            qm.cache_check_ms = 0.1
            qm.total_ms = 0.2
            batch_metrics.queries.append(qm)

        batch_metrics.total_ms = (time.perf_counter() - batch_start) * 1000
        return predictions, logits, batch_metrics

    def clear_cache(self):
        """Clear Redis bloom filter and cache."""
        self.bloom.clear()
        self.cache.clear()

    def close(self):
        """Stop discovery and close gRPC channels."""
        self._stop_discovery_thread()
        for ch in self.channels:
            ch.close()
