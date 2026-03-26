"""Server-side encrypted inference for both CKKS and Paillier schemes."""

import numpy as np


class CKKSServer:
    """Server for Phase 1 — inference on CKKS ciphertext.

    Holds plaintext model weights. Computes the linear part (dot product + bias)
    entirely on encrypted data. The nonlinear activation (sigmoid) is applied
    client-side after decryption — this is standard practice because polynomial
    sigmoid approximations diverge for large logit values (|z| > 5).
    """

    def __init__(self, weights, bias):
        """
        Args:
            weights: numpy array of shape (n_features,)
            bias: float scalar
        """
        self.weights = weights.tolist()
        self.bias = float(bias)

    def inference(self, enc_x):
        """Compute encrypted linear prediction: enc(z) = W · enc(x) + b.

        Used for both classification and regression. The client decides
        how to interpret z (apply sigmoid for classification, use raw for regression).

        Args:
            enc_x: TenSEAL CKKSVector (encrypted feature vector)
        Returns:
            TenSEAL CKKSVector (encrypted logit z)
        """
        enc_z = enc_x.dot(self.weights) + self.bias
        return enc_z


class PaillierServer:
    """Server for Phase 2 — inference on Paillier ciphertext.

    Holds plaintext model weights. Computes dot product using
    additive homomorphism (ciphertext + plaintext scalar multiplication).
    """

    def __init__(self, weights, bias, public_key):
        """
        Args:
            weights: numpy array of shape (n_features,)
            bias: float scalar
            public_key: Paillier public key (for encrypting bias)
        """
        self.weights = weights.astype(np.float64)
        self.bias = float(bias)
        self.public_key = public_key

    def inference(self, enc_x):
        """Compute encrypted linear prediction: enc(z) = Σ(w_i * enc(x_i)) + enc(b).

        Args:
            enc_x: list of phe.EncryptedNumber (one per feature)
        Returns:
            phe.EncryptedNumber (encrypted logit z = W·x + b)
        """
        enc_z = self.public_key.encrypt(self.bias)
        for w_i, enc_xi in zip(self.weights, enc_x):
            enc_z = enc_z + enc_xi * float(w_i)
        return enc_z
