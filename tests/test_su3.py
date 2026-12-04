import numpy as np
import pytest

from code8 import SU3EquivariantLayer, gell_mann_matrices


def test_gell_mann_matrices():
    gen = gell_mann_matrices()
    assert len(gen) == 8
    for g in gen:
        assert g.shape == (3, 3)
        assert np.allclose(g, g.conj().T), "generators must be Hermitian"
        assert np.isclose(np.trace(g), 0), "generators must be traceless"


def test_layer_forward_shape():
    layer = SU3EquivariantLayer(input_dim=3, output_dim=3, seed=0)
    x = np.random.default_rng(1).standard_normal((5, 3))
    y = layer.forward(x)
    assert y.shape == (5, 3)
    assert np.all(y >= 0), "output is an absolute value, hence non-negative"


def test_layer_deterministic_with_seed():
    x = np.random.default_rng(2).standard_normal((4, 3)) + 0j
    y1 = SU3EquivariantLayer(seed=7).forward(x)
    y2 = SU3EquivariantLayer(seed=7).forward(x)
    assert np.allclose(y1, y2)


def test_layer_batched():
    layer = SU3EquivariantLayer(seed=3)
    x = np.random.default_rng(4).standard_normal((64, 3))
    y = layer.forward(x)
    assert y.shape == (64, 3)


@pytest.mark.parametrize("batch", [1, 8])
def test_layer_complex_input(batch):
    layer = SU3EquivariantLayer(seed=5)
    rng = np.random.default_rng(6)
    x = rng.standard_normal((batch, 3)) + 1j * rng.standard_normal((batch, 3))
    y = layer.forward(x)
    assert y.shape == (batch, 3)
    assert np.all(np.isfinite(y))
