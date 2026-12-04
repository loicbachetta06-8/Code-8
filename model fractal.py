"""
Fractal neural network model based on the Code 8 structure.
Stacks SU(3)-equivariant layers (see "ia fractale.py") in an 8-branch fractal architecture,
with golden-ratio (phi) scaling between levels.
Author: Loïc Bachetta
Licence Creative Commons Attribution – Pas d’Utilisation Commerciale – Partage dans les Mêmes Conditions 4.0 International (CC BY-NC-SA 4.0)

Vous êtes autorisé à :

- Partager — reproduire, distribuer et communiquer le matériel par tous moyens et sous tous formats
- Adapter — remixer, transformer et créer à partir du matériel

Selon les conditions suivantes :

- Attribution — Vous devez donner le crédit approprié, fournir un lien vers la licence et indiquer si des modifications ont été effectuées. Vous pouvez le faire de manière raisonnable, sans toutefois suggérer que l'offrant vous soutient ou soutient l'utilisation que vous en faites.
- Pas d’Utilisation Commerciale — Vous n'êtes pas autorisé à utiliser le matériel à des fins commerciales, sauf autorisation expresse de l'auteur.
- Partage dans les Mêmes Conditions — Si vous remixez, transformez ou créez à partir du matériel, vous devez distribuer votre contribution sous la même licence que l'original.

Pas de restrictions supplémentaires — Vous n'êtes pas autorisé à appliquer des conditions légales ou des mesures techniques qui restreindraient légalement autrui à utiliser le matériel dans les conditions de la licence.

La licence ne peut pas vous octroyer toutes les permissions nécessaires pour l'utilisation que vous envisagez. Par exemple, d'autres droits (publicité, vie privée, droits moraux) peuvent nécessiter une autorisation supplémentaire.

Pour plus d'informations : https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.fr

© 2026 Loïc Bachetta. Ce code est mis à disposition sous les termes de la licence CC BY-NC-SA 4.0.
"""

import importlib.machinery
import importlib.util

import numpy as np

# Loads the SU(3)-equivariant layer from "ia fractale.py" (module name contains a space).
_spec = importlib.util.spec_from_loader(
    "ia_fractale",
    importlib.machinery.SourceFileLoader("ia_fractale", "ia fractale.py"),
)
_ia_fractale = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ia_fractale)
SU3EquivariantLayer = _ia_fractale.SU3EquivariantLayer

phi = (1 + np.sqrt(5)) / 2


class FractalCode8Model:
    """
    Fractal model of the Code 8: 8 branches, each a stack of SU(3)-equivariant layers.
    Input: tensor of shape (batch, 8) (8-dimensional Code 8 state).
    Output: tensor of shape (batch, 8).
    """
    def __init__(self, depth=2, hidden_dim=3, lr=0.01, seed=None):
        if seed is not None:
            np.random.seed(seed)
        self.depth = depth
        self.lr = lr
        # One branch per Code 8 dimension; each branch is a stack of equivariant layers.
        self.branches = []
        for _ in range(8):
            layers = []
            in_dim = 3
            for d in range(depth):
                out_dim = hidden_dim if d < depth - 1 else 3
                layers.append(SU3EquivariantLayer(input_dim=in_dim, output_dim=out_dim))
                in_dim = out_dim
            self.branches.append(layers)
        # Fractal mixing weights (one per branch), scaled by the golden ratio.
        self.mixing = np.ones(8) / phi
        self.history = []

    def _split(self, x):
        """Splits an 8-dim Code 8 state into 8 complex 3-dim vectors (cyclic padding)."""
        return [np.concatenate([x[:, i % 8:i % 8 + 1],
                                x[:, (i + 3) % 8:(i + 3) % 8 + 1],
                                x[:, (i + 6) % 8:(i + 6) % 8 + 1]], axis=1)
                + 0j for i in range(8)]

    def forward(self, x):
        """
        x : array of shape (batch, 8)
        Returns : array of shape (batch, 8)
        """
        parts = self._split(x)
        out = np.zeros((x.shape[0], 8))
        for i in range(8):
            h = parts[i]
            for layer in self.branches[i]:
                h = layer.forward(h)
            # Reduce each 3-dim branch output to one Code 8 coordinate.
            out[:, i] = self.mixing[i] * np.mean(h.real, axis=1)
        return out

    def loss(self, x, y):
        """Mean squared error over the batch."""
        pred = self.forward(x)
        return float(np.mean((pred - y) ** 2))

    def train_step(self, x, y):
        """
        One gradient descent step (numerical gradients on all trainable weights).
        Returns the loss before the step.
        """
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

    def fit(self, x, y, epochs=10, verbose=True):
        """Trains the model for a number of epochs."""
        for e in range(epochs):
            l = self.train_step(x, y)
            if verbose:
                print(f"Epoch {e + 1}/{epochs} - loss: {l:.6f}")
        return self.history


# Example usage
if __name__ == "__main__":
    # Dummy dataset: identity-like mapping on the 8-dim Code 8 state
    np.random.seed(0)
    x = np.random.randn(16, 8)
    y = np.tanh(x)
    model = FractalCode8Model(depth=2, hidden_dim=3, lr=0.5, seed=42)
    print("Initial loss:", model.loss(x, y))
    model.fit(x, y, epochs=20)
    print("Final loss:", model.loss(x, y))
    print("Sample prediction:\n", model.forward(x[:2]))
