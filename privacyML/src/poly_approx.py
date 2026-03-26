"""Polynomial approximations for activation functions (used in CKKS)."""

import numpy as np


def poly_sigmoid(x, degree=3):
    """Polynomial approximation of sigmoid, works on plain floats or CKKS vectors.

    Degree 3:  0.5 + 0.197x - 0.004x^3
    Degree 5:  0.5 + 0.197x - 0.004x^3 + 0.0000214x^5

    These coefficients approximate sigmoid well in the range [-5, 5].
    """
    if degree == 3:
        # σ(x) ≈ 0.5 + 0.197*x - 0.004*x^3
        x2 = x * x
        x3 = x2 * x
        return 0.5 + 0.197 * x - 0.004 * x3
    elif degree == 5:
        x2 = x * x
        x3 = x2 * x
        x5 = x3 * x2
        return 0.5 + 0.197 * x - 0.004 * x3 + 0.0000214 * x5
    else:
        raise ValueError(f"Unsupported degree: {degree}. Use 3 or 5.")


def sigmoid(x):
    """Standard sigmoid for reference/verification."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))
