"""Tests for encryption round-trips (CKKS and Paillier)."""

import numpy as np
import pytest

from src.crypto_context import create_ckks_context, create_paillier_keypair
from src.client import CKKSClient, PaillierClient


class TestCKKSRoundTrip:
    @pytest.fixture(scope="class")
    def client(self):
        ctx = create_ckks_context()
        return CKKSClient(ctx)

    def test_single_value(self, client):
        x = np.array([3.14])
        enc = client.encrypt(x)
        dec = client.decrypt(enc)
        assert abs(dec - 3.14) < 0.01, f"Decrypted {dec}, expected 3.14"

    def test_feature_vector(self, client):
        x = np.random.randn(30)
        enc = client.encrypt(x)
        dec_all = enc.decrypt()
        for orig, dec in zip(x, dec_all):
            assert abs(orig - dec) < 0.01, f"Mismatch: {orig:.4f} vs {dec:.4f}"

    def test_zero_vector(self, client):
        x = np.zeros(10)
        enc = client.encrypt(x)
        dec_all = enc.decrypt()
        for val in dec_all:
            assert abs(val) < 0.01


class TestPaillierRoundTrip:
    @pytest.fixture(scope="class")
    def client(self):
        pub, priv = create_paillier_keypair(n_length=1024)  # smaller for speed
        return PaillierClient(pub, priv)

    def test_single_value(self, client):
        x = np.array([3.14])
        enc = client.encrypt(x)
        dec = client.decrypt(enc[0])
        assert abs(dec - 3.14) < 1e-6

    def test_feature_vector(self, client):
        x = np.random.randn(10)  # smaller for Paillier speed
        enc = client.encrypt(x)
        for orig, enc_val in zip(x, enc):
            dec = client.decrypt(enc_val)
            assert abs(orig - dec) < 1e-6, f"Mismatch: {orig:.6f} vs {dec:.6f}"

    def test_negative_values(self, client):
        x = np.array([-5.5, -0.001, -100.0])
        enc = client.encrypt(x)
        for orig, enc_val in zip(x, enc):
            dec = client.decrypt(enc_val)
            assert abs(orig - dec) < 1e-4

    def test_additive_homomorphism(self, client):
        """Verify enc(a) + enc(b) = enc(a + b)."""
        a, b = 3.0, 7.0
        enc_a = client.public_key.encrypt(a)
        enc_b = client.public_key.encrypt(b)
        enc_sum = enc_a + enc_b
        dec_sum = client.decrypt(enc_sum)
        assert abs(dec_sum - 10.0) < 1e-6

    def test_scalar_multiplication(self, client):
        """Verify enc(a) * k = enc(a * k)."""
        a, k = 5.0, 3.0
        enc_a = client.public_key.encrypt(a)
        enc_prod = enc_a * k
        dec_prod = client.decrypt(enc_prod)
        assert abs(dec_prod - 15.0) < 1e-6
