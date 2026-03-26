"""Bloom filter for pre-filtering repeated/similar inputs (Phase 2)."""

import math
import hashlib
import struct
import numpy as np
import mmh3


class BloomFilter:
    """A probabilistic set membership filter.

    Used client-side to detect if an input (or similar input) has been
    seen before, avoiding redundant encryption + inference.
    """

    def __init__(self, expected_items=10000, fp_rate=0.01):
        """
        Args:
            expected_items: Expected number of unique items.
            fp_rate: Target false positive rate.
        """
        self.expected_items = expected_items
        self.fp_rate = fp_rate

        # Optimal bit array size: m = -(n * ln(p)) / (ln(2))^2
        self.size = self._optimal_size(expected_items, fp_rate)
        # Optimal number of hash functions: k = (m/n) * ln(2)
        self.num_hashes = self._optimal_hashes(self.size, expected_items)

        self.bit_array = bytearray(math.ceil(self.size / 8))
        self.count = 0

    @staticmethod
    def _optimal_size(n, p):
        return int(-n * math.log(p) / (math.log(2) ** 2))

    @staticmethod
    def _optimal_hashes(m, n):
        return max(1, int((m / n) * math.log(2)))

    def _get_key(self, x):
        """Convert a feature vector to a hashable key.

        Quantizes to 2 decimal places so that very similar inputs
        map to the same key (poor-man's LSH).
        """
        if isinstance(x, np.ndarray):
            # Quantize to reduce sensitivity to floating point noise
            quantized = np.round(x, decimals=2)
            return quantized.tobytes()
        return str(x).encode()

    def _hash_positions(self, key):
        """Generate k hash positions using double hashing with mmh3."""
        positions = []
        for i in range(self.num_hashes):
            h = mmh3.hash(key, seed=i, signed=False)
            positions.append(h % self.size)
        return positions

    def _set_bit(self, pos):
        byte_idx = pos // 8
        bit_idx = pos % 8
        self.bit_array[byte_idx] |= (1 << bit_idx)

    def _get_bit(self, pos):
        byte_idx = pos // 8
        bit_idx = pos % 8
        return (self.bit_array[byte_idx] >> bit_idx) & 1

    def insert(self, x):
        """Insert a feature vector into the filter."""
        key = self._get_key(x)
        for pos in self._hash_positions(key):
            self._set_bit(pos)
        self.count += 1

    def query(self, x):
        """Check if a feature vector might be in the filter.

        Returns:
            True  → item is PROBABLY in the set (may be false positive).
            False → item is DEFINITELY NOT in the set.
        """
        key = self._get_key(x)
        return all(self._get_bit(pos) for pos in self._hash_positions(key))

    def __len__(self):
        return self.count

    def __contains__(self, x):
        return self.query(x)
