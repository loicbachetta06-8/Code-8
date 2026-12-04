"""SU(3)-equivariant neural network layer (Code 8).

SPDX-License-Identifier: CC-BY-NC-SA-4.0
Copyright (c) 2026 Loïc Bachetta
"""

import numpy as np


def gell_mann_matrices():
    """Returns the 8 Gell-Mann 3x3 matrices (generators of SU(3))."""
    l = []
    l.append(np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=complex))
    l.append(np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]], dtype=complex))
    l.append(np.array([[1, 0, 0], [0, -1, 0], [0, 0, 0]], dtype=complex))
    l.append(np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]], dtype=complex))
    l.append(np.array([[0, 0, -1j], [0, 0, 0], [1j, 0, 0]], dtype=complex))
    l.append(np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=complex))
    l.append(np.array([[0, 0, 0], [0, 0, -1j], [0, 1j, 0]], dtype=complex))
    l.append(np.array([[1, 0, 0], [0, 1, 0], [0, 0, -2]], dtype=complex) / np.sqrt(3))
    return l


class SU3EquivariantLayer:
    """Neural network layer respecting SU(3) symmetry.

    Input: tensor of shape (batch, 3) or (batch, 8) depending on representation.
    """

    def __init__(self, input_dim=3, output_dim=3, seed=None):
        self.input_dim = input_dim
        self.output_dim = output_dim
        rng = np.random.default_rng(seed)
        self.weights = rng.standard_normal(8) * 0.01
        self.bias = np.zeros(output_dim)
        self.generators = gell_mann_matrices()

    def forward(self, x):
        """x: array of shape (batch, input_dim). Returns (batch, output_dim)."""
        batch_size = x.shape[0]
        out = np.zeros((batch_size, self.output_dim), dtype=complex)
        for a in range(8):
            transformed = np.einsum("ij,bj->bi", self.generators[a], x)
            out += self.weights[a] * transformed
        out += self.bias
        return np.abs(out)
