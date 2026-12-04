"""Chaos-based pseudo-random bit generator on the Code 8 fractal structure.

Deterministic for a given seed. Not cryptographically secure: do not use
for key material or any security-sensitive purpose.

SPDX-License-Identifier: CC-BY-NC-SA-4.0
Copyright (c) 2026 Loïc Bachetta
"""

import numpy as np

PHI = (1 + np.sqrt(5)) / 2

F_ABC = {
    (1, 2, 3): 1.0,
    (1, 4, 7): 0.5, (1, 5, 6): 0.5,
    (2, 4, 6): 0.5, (2, 5, 7): 0.5,
    (3, 4, 5): 0.5, (3, 6, 7): 0.5,
    (4, 5, 8): np.sqrt(3) / 2, (6, 7, 8): np.sqrt(3) / 2,
}


def get_f(a, b, c):
    """SU(3) structure constant f_abc (fully antisymmetric)."""
    if (a, b, c) in F_ABC:
        return F_ABC[(a, b, c)]
    if (b, c, a) in F_ABC:
        return F_ABC[(b, c, a)]
    if (c, a, b) in F_ABC:
        return F_ABC[(c, a, b)]
    if (a, c, b) in F_ABC:
        return -F_ABC[(a, c, b)]
    if (b, a, c) in F_ABC:
        return -F_ABC[(b, a, c)]
    if (c, b, a) in F_ABC:
        return -F_ABC[(c, b, a)]
    return 0.0


def evolution_matrix():
    """Evolution matrix A_ij = sum_m f_mij (8x8, antisymmetric)."""
    A = np.zeros((8, 8))
    for i in range(8):
        for j in range(8):
            for m in range(8):
                A[i, j] += get_f(m + 1, i + 1, j + 1)
    return A


A = evolution_matrix()
H = np.array([8.0, 0, 0, 0, 0, 0, 0, 0])


def step(v):
    """One evolution step.

    v: array of shape (..., 8, 8): 8 vectors of dimension 8
    (leading axes are batched).
    Returns the next state after tanh normalization.
    """
    rot = np.einsum("ij,...jk->...ik", A, v)
    total = v.sum(axis=-2)
    delta = (H - total) / 8.0
    return np.tanh(rot / PHI + delta[..., None, :])


def extract_bits(v, num_bits=512):
    """Extracts a bit sequence from a state v of shape (8, 8)."""
    bits = []
    for i in range(8):
        for d in range(8):
            x = v[i, d]
            y = (x + 1.0) / 2.0
            k = int(y * 65536)
            for j in range(8):
                bits.append((k >> j) & 1)
    return bits[:num_bits]


def generate_random_bits(seed=None, iterations=100, num_bits=1024):
    """Generates a deterministic pseudo-random bit sequence from a seed.

    Each round of `iterations` evolution steps yields up to 512 bits; the
    state keeps evolving until `num_bits` bits are collected.
    """
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((8, 8)) * 0.1
    bits = []
    while len(bits) < num_bits:
        for _ in range(iterations):
            v = step(v)
        bits.extend(extract_bits(v, 512))
    return bits[:num_bits]
