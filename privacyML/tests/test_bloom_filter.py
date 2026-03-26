"""Tests for the bloom filter module."""

import numpy as np
import pytest

from src.bloom_filter import BloomFilter


class TestBloomFilter:
    def test_insert_and_query(self):
        bf = BloomFilter(expected_items=100, fp_rate=0.01)
        x = np.array([1.0, 2.0, 3.0])
        assert not bf.query(x)
        bf.insert(x)
        assert bf.query(x)

    def test_no_false_negatives(self):
        """Bloom filters guarantee zero false negatives."""
        bf = BloomFilter(expected_items=500, fp_rate=0.01)
        vectors = [np.random.randn(10) for _ in range(200)]
        for v in vectors:
            bf.insert(v)
        for v in vectors:
            assert bf.query(v), "False negative detected — bloom filter is broken"

    def test_false_positive_rate(self):
        """Empirical FP rate should be close to target."""
        bf = BloomFilter(expected_items=1000, fp_rate=0.05)

        # Insert 1000 items
        for i in range(1000):
            bf.insert(np.array([float(i)]))

        # Test 1000 items that were NOT inserted
        false_positives = 0
        n_test = 5000
        for i in range(1000, 1000 + n_test):
            if bf.query(np.array([float(i)])):
                false_positives += 1

        fp_rate = false_positives / n_test
        # Allow 3x target rate — bloom filters are probabilistic
        assert fp_rate < 0.15, f"FP rate {fp_rate:.3f} is too high (target 0.05)"

    def test_count(self):
        bf = BloomFilter(expected_items=100, fp_rate=0.01)
        for i in range(50):
            bf.insert(np.array([float(i)]))
        assert len(bf) == 50

    def test_contains_operator(self):
        bf = BloomFilter(expected_items=100, fp_rate=0.01)
        x = np.array([42.0])
        assert x not in bf
        bf.insert(x)
        assert x in bf

    def test_similar_inputs_quantized(self):
        """Very similar inputs (within quantization) should match."""
        bf = BloomFilter(expected_items=100, fp_rate=0.01)
        x1 = np.array([1.001, 2.002, 3.003])
        x2 = np.array([1.004, 2.001, 3.002])  # all round to [1.00, 2.00, 3.00]
        bf.insert(x1)
        assert bf.query(x2), "Quantized inputs should match"
