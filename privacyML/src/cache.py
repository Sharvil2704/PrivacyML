"""Per-bucket result cache for the Phase 2 pipeline."""

import numpy as np


class ResultCache:
    """A simple cache that stores decrypted results keyed by input hash.

    Works with the bloom filter and consistent hash ring:
    - Bloom filter checks "might we have seen this?" in O(1).
    - If yes, the cache provides the actual stored result.
    - Keyed by quantized feature vector for exact match within bucket.
    """

    def __init__(self, num_buckets=8):
        self.num_buckets = num_buckets
        # One dict per bucket
        self.buckets = [{} for _ in range(num_buckets)]
        self.hits = 0
        self.misses = 0

    def _make_key(self, x):
        """Convert feature vector to a hashable cache key."""
        if isinstance(x, np.ndarray):
            return np.round(x, decimals=2).tobytes()
        return str(x)

    def get(self, x, bucket_id):
        """Look up a cached result.

        Returns:
            (True, result) if found.
            (False, None)  if not found.
        """
        key = self._make_key(x)
        if key in self.buckets[bucket_id]:
            self.hits += 1
            return True, self.buckets[bucket_id][key]
        self.misses += 1
        return False, None

    def put(self, x, bucket_id, result):
        """Store a result in the cache."""
        key = self._make_key(x)
        self.buckets[bucket_id][key] = result

    @property
    def hit_rate(self):
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0

    @property
    def total_entries(self):
        return sum(len(b) for b in self.buckets)

    def clear(self):
        self.buckets = [{} for _ in range(self.num_buckets)]
        self.hits = 0
        self.misses = 0
