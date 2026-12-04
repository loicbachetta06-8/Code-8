import numpy as np

from code8 import FractalCode8Model


def _dataset(n=8, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 8))
    return x, np.tanh(x)


def test_forward_shape():
    x, _ = _dataset()
    model = FractalCode8Model(depth=1, seed=42)
    y = model.forward(x)
    assert y.shape == (x.shape[0], 8)
    assert np.all(np.isfinite(y))


def test_deterministic_with_seed():
    x, _ = _dataset()
    m1 = FractalCode8Model(depth=1, seed=7)
    m2 = FractalCode8Model(depth=1, seed=7)
    assert np.allclose(m1.forward(x), m2.forward(x))


def test_training_reduces_loss():
    x, y = _dataset(n=16)
    model = FractalCode8Model(depth=1, hidden_dim=3, lr=0.5, seed=42)
    l0 = model.loss(x, y)
    model.fit(x, y, epochs=3)
    l1 = model.history[-1]
    assert l1 < l0, f"loss must decrease: {l0} -> {l1}"


def test_fit_returns_history():
    x, y = _dataset()
    model = FractalCode8Model(depth=1, seed=0)
    hist = model.fit(x, y, epochs=4)
    assert len(hist) == 4
    assert all(np.isfinite(h) for h in hist)
