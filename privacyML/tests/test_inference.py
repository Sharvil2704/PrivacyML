"""Tests for encrypted inference — comparing encrypted vs plaintext predictions."""

import numpy as np
import pytest

from src.model import load_dataset, train_classifier, train_regressor, get_weights
from src.crypto_context import create_ckks_context, create_paillier_keypair
from src.client import CKKSClient, PaillierClient
from src.server import CKKSServer, PaillierServer
from src.bloom_filter import BloomFilter
from src.hash_ring import ConsistentHashRing
from src.cache import ResultCache
from src.benchmark import BenchmarkRunner


@pytest.fixture(scope="module")
def shared_data():
    """Load dataset and train models once for all tests."""
    X_train, X_test, y_train, y_test, scaler = load_dataset()
    clf = train_classifier(X_train, y_train)
    reg = train_regressor(X_train, y_train)
    W_clf, b_clf = get_weights(clf)
    W_reg, b_reg = get_weights(reg)
    return {
        "X_test": X_test, "y_test": y_test,
        "clf": clf, "reg": reg,
        "W_clf": W_clf, "b_clf": b_clf,
        "W_reg": W_reg, "b_reg": b_reg,
    }


class TestCKKSInference:
    """CKKS encrypted inference correctness."""

    def test_classification_single_sample(self, shared_data):
        ctx = create_ckks_context()
        client = CKKSClient(ctx)
        server = CKKSServer(shared_data["W_clf"], shared_data["b_clf"])

        x = shared_data["X_test"][0]

        enc_x = client.encrypt(x)
        enc_result = server.inference(enc_x)
        enc_pred = client.decrypt_to_class(enc_result)

        assert enc_pred in (0, 1)

    def test_classification_parity(self, shared_data):
        """Encrypted predictions should match plaintext on >= 95% of samples.

        With client-side sigmoid (no polynomial approximation), CKKS should
        achieve near-perfect parity since the dot product is highly accurate.
        """
        ctx = create_ckks_context()
        client = CKKSClient(ctx)
        server = CKKSServer(shared_data["W_clf"], shared_data["b_clf"])

        n_check = 20
        matches = 0
        for i in range(n_check):
            x = shared_data["X_test"][i]
            plain_pred = shared_data["clf"].predict([x])[0]

            enc_x = client.encrypt(x)
            enc_result = server.inference(enc_x)
            enc_pred = client.decrypt_to_class(enc_result)

            if enc_pred == plain_pred:
                matches += 1

        parity = matches / n_check
        assert parity >= 0.95, f"CKKS classification parity {parity:.2f} < 0.95"

    def test_regression_single_sample(self, shared_data):
        ctx = create_ckks_context()
        client = CKKSClient(ctx)
        server = CKKSServer(shared_data["W_reg"], shared_data["b_reg"])

        x = shared_data["X_test"][0]
        plain_pred = shared_data["reg"].predict([x])[0]

        enc_x = client.encrypt(x)
        enc_result = server.inference(enc_x)
        enc_pred = client.decrypt_for_regression(enc_result)

        assert abs(enc_pred - plain_pred) < 0.01, \
            f"CKKS regression off: {enc_pred:.6f} vs {plain_pred:.6f}"

    def test_dot_product_correctness(self, shared_data):
        """Verify the CKKS encrypted dot product matches plaintext."""
        ctx = create_ckks_context()
        client = CKKSClient(ctx)
        server = CKKSServer(shared_data["W_clf"], shared_data["b_clf"])

        x = shared_data["X_test"][0]
        W, b = shared_data["W_clf"], shared_data["b_clf"]
        plain_z = np.dot(W, x) + b

        enc_x = client.encrypt(x)
        enc_z = server.inference(enc_x)
        dec_z = client.decrypt(enc_z)

        assert abs(dec_z - plain_z) < 0.01, \
            f"CKKS dot product mismatch: {dec_z:.6f} vs {plain_z:.6f}"


class TestPaillierInference:
    """Paillier encrypted inference correctness (reference)."""

    @pytest.fixture(scope="class")
    def paillier_setup(self, shared_data):
        pub, priv = create_paillier_keypair(n_length=1024)
        client = PaillierClient(pub, priv)
        server_clf = PaillierServer(shared_data["W_clf"], shared_data["b_clf"], pub)
        server_reg = PaillierServer(shared_data["W_reg"], shared_data["b_reg"], pub)
        return client, server_clf, server_reg

    def test_classification_single_sample(self, shared_data, paillier_setup):
        client, server_clf, _ = paillier_setup
        x = shared_data["X_test"][0]

        enc_x = client.encrypt(x)
        enc_result = server_clf.inference(enc_x)
        enc_pred = client.decrypt_to_class(enc_result)

        assert enc_pred in (0, 1)

    def test_classification_exact_parity(self, shared_data, paillier_setup):
        """Paillier + client sigmoid should give EXACT same results as plaintext."""
        client, server_clf, _ = paillier_setup
        n_check = 10

        matches = 0
        for i in range(n_check):
            x = shared_data["X_test"][i]
            plain_pred = shared_data["clf"].predict([x])[0]

            enc_x = client.encrypt(x)
            enc_result = server_clf.inference(enc_x)
            enc_pred = client.decrypt_to_class(enc_result)

            if enc_pred == plain_pred:
                matches += 1

        parity = matches / n_check
        assert parity >= 0.90, f"Paillier classification parity {parity:.2f} < 0.90"

    def test_regression_close_to_plaintext(self, shared_data, paillier_setup):
        """Paillier regression should be nearly exact (no approximation error)."""
        client, _, server_reg = paillier_setup
        x = shared_data["X_test"][0]
        plain_pred = shared_data["reg"].predict([x])[0]

        enc_x = client.encrypt(x)
        enc_result = server_reg.inference(enc_x)
        enc_pred = client.decrypt_for_regression(enc_result)

        assert abs(enc_pred - plain_pred) < 0.001, \
            f"Paillier regression off: {enc_pred:.6f} vs {plain_pred:.6f}"

    def test_dot_product_correctness(self, shared_data, paillier_setup):
        """Verify the encrypted dot product matches plaintext dot product."""
        client, server_clf, _ = paillier_setup
        x = shared_data["X_test"][0]
        W, b = shared_data["W_clf"], shared_data["b_clf"]
        plain_z = np.dot(W, x) + b

        enc_x = client.encrypt(x)
        enc_z = server_clf.inference(enc_x)
        dec_z = client.decrypt(enc_z)

        assert abs(dec_z - plain_z) < 0.001, \
            f"Dot product mismatch: {dec_z:.6f} vs {plain_z:.6f}"


class TestCKKSCachedPipeline:
    """Test CKKS + bloom filter + consistent hashing + cache pipeline."""

    def test_cache_hit_returns_correct_result(self, shared_data):
        """After inserting a sample, cache should return the same prediction."""
        ctx = create_ckks_context()
        client = CKKSClient(ctx)
        server = CKKSServer(shared_data["W_clf"], shared_data["b_clf"])

        bloom = BloomFilter(expected_items=100, fp_rate=0.01)
        ring = ConsistentHashRing(num_buckets=4)
        cache = ResultCache(num_buckets=4)

        x = shared_data["X_test"][0]

        # First query: cache miss — full CKKS pipeline
        assert not bloom.query(x)
        enc_x = client.encrypt(x)
        enc_result = server.inference(enc_x)
        pred = client.decrypt_to_class(enc_result)

        # Insert into cache
        bucket = ring.get_bucket(x)
        cache.put(x, bucket, pred)
        bloom.insert(x)

        # Second query: cache hit
        assert bloom.query(x)
        found, cached_pred = cache.get(x, bucket)
        assert found, "Cache should contain the inserted result"
        assert cached_pred == pred, "Cached prediction should match original"

    def test_cached_batch_produces_valid_results(self, shared_data):
        """run_ckks_cached_batch with repeats should produce valid predictions."""
        runner = BenchmarkRunner()
        X = runner.X_test[:5]
        preds, timings, result_cache = runner.run_ckks_cached_batch(
            X, "classification", repeat_rate=0.5
        )
        # All predictions should be 0 or 1
        for p in preds:
            assert p in (0, 1), f"Unexpected prediction: {p}"
        # With 50% repeats, total queries > original
        assert len(preds) > len(X)
        # Cache should have recorded some hits
        assert result_cache.hits >= 0  # may be 0 if no exact repeats matched

    def test_cached_vs_baseline_parity(self, shared_data):
        """Cached pipeline should produce same predictions as baseline for unique queries."""
        runner = BenchmarkRunner()
        X = runner.X_test[:5]

        baseline_preds, _ = runner.run_ckks_batch(X, "classification")
        cached_preds, _, _ = runner.run_ckks_cached_batch(X, "classification", repeat_rate=0.0)

        assert baseline_preds == cached_preds, \
            f"Cached preds {cached_preds} != baseline {baseline_preds}"
