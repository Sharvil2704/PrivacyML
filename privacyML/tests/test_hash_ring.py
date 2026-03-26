"""Tests for the consistent hash ring."""

import numpy as np
import pytest

from src.hash_ring import ConsistentHashRing


class TestConsistentHashRing:
    def test_deterministic(self):
        """Same input always maps to same bucket."""
        ring = ConsistentHashRing(num_buckets=8)
        x = np.array([1.0, 2.0, 3.0])
        bucket1 = ring.get_bucket(x)
        bucket2 = ring.get_bucket(x)
        assert bucket1 == bucket2

    def test_valid_bucket_ids(self):
        """All bucket IDs should be in [0, num_buckets)."""
        ring = ConsistentHashRing(num_buckets=4)
        for _ in range(100):
            x = np.random.randn(10)
            bucket = ring.get_bucket(x)
            assert 0 <= bucket < 4

    def test_distribution_uniformity(self):
        """Buckets should have roughly uniform distribution."""
        ring = ConsistentHashRing(num_buckets=4, virtual_nodes=200)
        samples = [np.random.randn(10) for _ in range(1000)]
        dist = ring.get_distribution(samples)

        # Each bucket should get ~250 ± 100 samples
        for bucket_id, count in dist.items():
            assert count > 100, f"Bucket {bucket_id} has only {count} samples (too few)"
            assert count < 500, f"Bucket {bucket_id} has {count} samples (too many)"

    def test_similar_inputs_same_bucket(self):
        """Quantized-similar inputs should go to the same bucket."""
        ring = ConsistentHashRing(num_buckets=8)
        x1 = np.array([1.001, 2.002, 3.003])
        x2 = np.array([1.004, 2.001, 3.002])  # all round to [1.00, 2.00, 3.00]
        assert ring.get_bucket(x1) == ring.get_bucket(x2)

    def test_different_inputs_spread(self):
        """Very different inputs should not all map to the same bucket."""
        ring = ConsistentHashRing(num_buckets=8)
        buckets = set()
        for i in range(50):
            x = np.array([float(i * 100)])
            buckets.add(ring.get_bucket(x))
        # Should use at least 3 of 8 buckets
        assert len(buckets) >= 3

    def test_string_input(self):
        ring = ConsistentHashRing(num_buckets=4)
        bucket = ring.get_bucket("test_input")
        assert 0 <= bucket < 4
