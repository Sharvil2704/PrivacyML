"""Consistent hashing ring for compute routing and cache partitioning (Phase 2)."""

import hashlib
import bisect
import numpy as np


class ConsistentHashRing:
    """A consistent hash ring that maps inputs to buckets.

    Used to:
    1. Route similar inputs to the same bucket (cache locality).
    2. Partition computation across logical shards.
    3. Scale gracefully — adding/removing nodes remaps ~1/N of keys.
    """

    def __init__(self, num_buckets=8, virtual_nodes=150):
        """
        Args:
            num_buckets: Number of logical buckets.
            virtual_nodes: Virtual nodes per bucket for uniform distribution.
        """
        self.num_buckets = num_buckets
        self.virtual_nodes = virtual_nodes
        self.ring = []        # sorted list of (hash_value, bucket_id)
        self.hash_keys = []   # sorted hash values for binary search

        for bucket_id in range(num_buckets):
            self._add_bucket(bucket_id)

    def _hash(self, key):
        """SHA-256 based hash to integer."""
        h = hashlib.sha256(key.encode() if isinstance(key, str) else key)
        return int.from_bytes(h.digest()[:8], 'big')

    def _add_bucket(self, bucket_id):
        """Add a bucket with its virtual nodes to the ring."""
        for i in range(self.virtual_nodes):
            vnode_key = f"bucket-{bucket_id}-vnode-{i}"
            h = self._hash(vnode_key)
            idx = bisect.bisect_left(self.hash_keys, h)
            self.hash_keys.insert(idx, h)
            self.ring.insert(idx, (h, bucket_id))

    def get_bucket(self, x):
        """Map a feature vector to a bucket ID.

        Args:
            x: numpy array (feature vector) or bytes/string.
        Returns:
            int — bucket ID in [0, num_buckets).
        """
        if isinstance(x, np.ndarray):
            key = np.round(x, decimals=2).tobytes()
        elif isinstance(x, str):
            key = x.encode()
        else:
            key = x

        h = self._hash(key)
        # Find the first virtual node with hash >= h (clockwise walk)
        idx = bisect.bisect_left(self.hash_keys, h)
        if idx >= len(self.hash_keys):
            idx = 0  # wrap around
        return self.ring[idx][1]

    def get_distribution(self, samples):
        """Check how uniformly samples distribute across buckets.

        Args:
            samples: list of feature vectors.
        Returns:
            dict mapping bucket_id → count.
        """
        dist = {i: 0 for i in range(self.num_buckets)}
        for x in samples:
            bucket = self.get_bucket(x)
            dist[bucket] += 1
        return dist
