"""Client-side encryption and decryption for both CKKS and Paillier schemes."""

import numpy as np
import tenseal as ts

from .poly_approx import sigmoid


class CKKSClient:
    """Client for Phase 1 — CKKS full homomorphic encryption."""

    def __init__(self, context):
        self.context = context

    def encrypt(self, x):
        """Encrypt a feature vector using CKKS.

        Args:
            x: numpy array of shape (n_features,)
        Returns:
            TenSEAL CKKSVector (encrypted)
        """
        return ts.ckks_vector(self.context, x.tolist())

    def decrypt(self, enc_result):
        """Decrypt a CKKS ciphertext back to plaintext.

        Args:
            enc_result: TenSEAL CKKSVector
        Returns:
            float — the decrypted scalar value
        """
        return enc_result.decrypt()[0]

    def decrypt_to_class(self, enc_result, threshold=0.5):
        """Decrypt, apply sigmoid client-side, threshold.

        Server returns enc(z) = enc(W·x + b). Client decrypts z,
        applies sigmoid locally, and thresholds.
        """
        z = self.decrypt(enc_result)
        prob = sigmoid(z)
        return 1 if prob >= threshold else 0

    def decrypt_for_regression(self, enc_result):
        """Decrypt raw logit for regression framing."""
        return self.decrypt(enc_result)


class PaillierClient:
    """Client for Phase 2 — Paillier partial homomorphic encryption."""

    def __init__(self, public_key, private_key):
        self.public_key = public_key
        self.private_key = private_key

    def encrypt(self, x):
        """Encrypt a feature vector using Paillier (element-wise).

        Args:
            x: numpy array of shape (n_features,)
        Returns:
            list of phe.EncryptedNumber
        """
        return [self.public_key.encrypt(float(xi)) for xi in x]

    def decrypt(self, enc_result):
        """Decrypt a single Paillier ciphertext.

        Args:
            enc_result: phe.EncryptedNumber
        Returns:
            float
        """
        return self.private_key.decrypt(enc_result)

    def decrypt_to_class(self, enc_result, threshold=0.5):
        """Decrypt, apply sigmoid client-side, threshold."""
        z = self.decrypt(enc_result)
        prob = sigmoid(z)
        return 1 if prob >= threshold else 0

    def decrypt_for_regression(self, enc_result):
        """Decrypt raw logit for regression framing."""
        return self.decrypt(enc_result)
