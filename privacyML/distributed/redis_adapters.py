"""Redis-backed bloom filter and result cache for distributed CKKS inference.

Mirrors the local BloomFilter (src/bloom_filter.py) and ResultCache (src/cache.py)
but stores state in Redis so it's shared across client pods.
"""

import hashlib
import math

import mmh3
import numpy as np
import redis


class RedisBloomFilter:
    """Bloom filter backed by Redis SETBIT/GETBIT.

    Uses the same hashing scheme as src/bloom_filter.py:
    - 2-decimal quantization for feature vector keys
    - mmh3 with per-hash-function seeds

    All bit checks for a single query are pipelined into one Redis RTT.
    """

    REDIS_KEY = "bloom:filter"

    def __init__(self, redis_client, expected_items=10000, fp_rate=0.01):
        self.redis = redis_client
        self.expected_items = expected_items
        self.fp_rate = fp_rate
        self.size = self._optimal_size(expected_items, fp_rate)
        self.num_hashes = self._optimal_hashes(self.size, expected_items)

    @staticmethod
    def _optimal_size(n, p):
        return int(-n * math.log(p) / (math.log(2) ** 2))

    @staticmethod
    def _optimal_hashes(m, n):
        return max(1, int((m / n) * math.log(2)))

    def _get_key(self, x):
        if isinstance(x, np.ndarray):
            return np.round(x, decimals=2).tobytes()
        return str(x).encode()

    def _hash_positions(self, key):
        positions = []
        for i in range(self.num_hashes):
            h = mmh3.hash(key, seed=i, signed=False)
            positions.append(h % self.size)
        return positions

    def insert(self, x):
        """Insert a feature vector into the bloom filter."""
        key = self._get_key(x)
        pipe = self.redis.pipeline(transaction=False)
        for pos in self._hash_positions(key):
            pipe.setbit(self.REDIS_KEY, pos, 1)
        pipe.execute()

    def query(self, x):
        """Check if a feature vector might be in the filter.

        Returns True if probably present, False if definitely absent.
        """
        key = self._get_key(x)
        positions = self._hash_positions(key)
        pipe = self.redis.pipeline(transaction=False)
        for pos in positions:
            pipe.getbit(self.REDIS_KEY, pos)
        results = pipe.execute()
        return all(results)

    def clear(self):
        """Delete the bloom filter bitmap from Redis."""
        self.redis.delete(self.REDIS_KEY)


class RedisCache:
    """Per-bucket result cache backed by Redis hashes.

    Each bucket is a Redis hash: cache:bucket:{id}
    Field keys are SHA-256 hex of quantized input, values are JSON-encoded results.
    """

    KEY_PREFIX = "cache:bucket:"

    def __init__(self, redis_client, num_buckets=8, ttl_seconds=None):
        self.redis = redis_client
        self.num_buckets = num_buckets
        self.ttl_seconds = ttl_seconds
        self.hits = 0
        self.misses = 0

    def _make_field_key(self, x):
        """Convert feature vector to a SHA-256 hex field key."""
        if isinstance(x, np.ndarray):
            raw = np.round(x, decimals=2).tobytes()
        else:
            raw = str(x).encode()
        return hashlib.sha256(raw).hexdigest()

    def _bucket_key(self, bucket_id):
        return f"{self.KEY_PREFIX}{bucket_id}"

    def get(self, x, bucket_id):
        """Look up a cached result.

        Returns (True, float_result) if found, (False, None) if not.
        """
        field = self._make_field_key(x)
        value = self.redis.hget(self._bucket_key(bucket_id), field)
        if value is not None:
            self.hits += 1
            return True, float(value)
        self.misses += 1
        return False, None

    def put(self, x, bucket_id, result):
        """Store a result in the cache."""
        field = self._make_field_key(x)
        bkey = self._bucket_key(bucket_id)
        self.redis.hset(bkey, field, str(result))
        if self.ttl_seconds:
            self.redis.expire(bkey, self.ttl_seconds)

    @property
    def hit_rate(self):
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0

    def clear(self):
        """Delete all cache buckets from Redis."""
        for i in range(self.num_buckets):
            self.redis.delete(self._bucket_key(i))
        self.hits = 0
        self.misses = 0
