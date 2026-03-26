"""Encryption context factories for CKKS (TenSEAL) and Paillier (phe)."""

import tenseal as ts
import phe as paillier


def create_ckks_context(poly_modulus_degree=16384, bit_sizes=None, scale_power=40):
    """Create a TenSEAL CKKS context suitable for linear inference + poly sigmoid.

    Parameters:
        poly_modulus_degree: Ring dimension (16384 for enough depth).
        bit_sizes: Coefficient modulus bit sizes. Controls multiplicative depth.
                   Default gives 4 multiplicative levels (dot product + degree-3 poly).
        scale_power: Scaling factor = 2^scale_power.

    Returns a TenSEAL context with galois and relin keys generated.
    """
    if bit_sizes is None:
        # [60, 40, 40, 40, 40, 60] → 4 levels, fits poly_modulus_degree=16384
        bit_sizes = [60, 40, 40, 40, 40, 60]

    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=poly_modulus_degree,
        coeff_mod_bit_sizes=bit_sizes,
    )
    context.global_scale = 2 ** scale_power
    context.generate_galois_keys()
    context.generate_relin_keys()
    return context


def create_paillier_keypair(n_length=2048):
    """Create a Paillier public/private keypair.

    Parameters:
        n_length: Key size in bits. 2048 is standard security level.

    Returns (public_key, private_key).
    """
    public_key, private_key = paillier.generate_paillier_keypair(n_length=n_length)
    return public_key, private_key
