"""Fractal Code 8 neural network model.

SPDX-License-Identifier: CC-BY-NC-SA-4.0
Copyright (c) 2026 Loïc Bachetta
"""

import numpy as np

from .su3 import SU3EquivariantLayer

PHI = (1 + np.sqrt(5)) / 2


class FractalCode8Model:
    """Fractal model of the Code 8: 8 branches, each a stack of
    SU(3)-equivariant layers, with golden-ratio mixing weights.

    Input: tensor of shape (batch, 8). Output: tensor of shape (batch, 8).
    """

    def __init__(self, depth=2, hidden_dim=3, lr=0.01, seed=None):
        rng = np.random.default_rng(seed)
        self.depth = depth
        self.lr = lr
        self.branches = []
        for branch in range(8):
            layers = []
            in_dim = 3
            for d in range(depth):
                out_dim = hidden_dim if d < depth - 1 else 3
                layers.append(SU3EquivariantLayer(input_dim=in_dim,
                                                  output_dim=out_dim,
                                                  seed=rng.integers(0, 2**32)))
                in_dim = out_dim
            self.branches.append(layers)
        self.mixing = np.ones(8) / PHI
        self.history = []

    def _split(self, x):
        """Splits an 8-dim Code 8 state into 8 complex 3-dim vectors."""
        return [np.concatenate([x[:, i % 8:i % 8 + 1],
                                x[:, (i + 3) % 8:(i + 3) % 8 + 1],
                                x[:, (i + 6) % 8:(i + 6) % 8 + 1]], axis=1)
                + 0j for i in range(8)]

    def forward(self, x):
        """x: array of shape (batch, 8). Returns (batch, 8)."""
        parts = self._split(x)
        out = np.zeros((x.shape[0], 8))
        for i in range(8):
            h = parts[i]
            for layer in self.branches[i]:
                h = layer.forward(h)
            out[:, i] = self.mixing[i] * np.mean(h.real, axis=1)
        return out

    def loss(self, x, y):
        """Mean squared error over the batch."""
        pred = self.forward(x)
        return float(np.mean((pred - y) ** 2))

    def train_step(self, x, y):
        """One gradient descent step (numerical gradients). Returns the loss."""
        params = []
        for branch in self.branches:
            for layer in branch:
                params.append(layer.weights)
                params.append(layer.bias)
        params.append(self.mixing)

        l0 = self.loss(x, y)
        eps = 1e-5
        for p in params:
            flat = p.reshape(-1)
            grad = np.zeros_like(flat)
            for k in range(flat.size):
                orig = flat[k]
                flat[k] = orig + eps
                lp = self.loss(x, y)
                flat[k] = orig - eps
                lm = self.loss(x, y)
                flat[k] = orig
                grad[k] = (lp - lm) / (2 * eps)
            flat -= self.lr * grad
        self.history.append(l0)
        return l0

    def fit(self, x, y, epochs=10, verbose=False):
        """Trains the model for a number of epochs. Returns the loss history."""
        for e in range(epochs):
            l = self.train_step(x, y)
            if verbose:
                print(f"Epoch {e + 1}/{epochs} - loss: {l:.6f}")
        return self.history
