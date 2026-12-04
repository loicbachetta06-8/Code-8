import numpy as np

from code8 import generate_random_bits, get_f, step
from code8.generator import A, PHI


def test_phi_value():
    assert np.isclose(PHI, (1 + np.sqrt(5)) / 2)


def test_evolution_matrix_antisymmetric():
    assert A.shape == (8, 8)
    assert np.allclose(A, -A.T), "A_ij = sum_m f_mij must be antisymmetric"


def test_structure_constant_antisymmetry():
    assert get_f(1, 2, 3) == 1.0
    assert get_f(2, 1, 3) == -1.0
    assert get_f(3, 1, 2) == 1.0
    assert get_f(1, 1, 2) == 0.0


def test_step_output_range():
    rng = np.random.default_rng(0)
    v = rng.standard_normal((8, 8)) * 0.1
    v_next = step(v)
    assert v_next.shape == (8, 8)
    assert np.all(v_next > -1) and np.all(v_next < 1), "tanh keeps values in (-1, 1)"


def test_step_batched():
    rng = np.random.default_rng(1)
    v = rng.standard_normal((7, 8, 8)) * 0.1
    out = step(v)
    assert out.shape == (7, 8, 8)
    for k in range(7):
        assert np.allclose(out[k], step(v[k]))


def test_generate_random_bits_length_and_values():
    bits = generate_random_bits(seed=42, num_bits=1024)
    assert len(bits) == 1024
    assert set(bits) <= {0, 1}


def test_generate_random_bits_deterministic():
    b1 = generate_random_bits(seed=123, iterations=50, num_bits=256)
    b2 = generate_random_bits(seed=123, iterations=50, num_bits=256)
    assert b1 == b2


def test_generate_random_bits_different_seeds():
    b1 = generate_random_bits(seed=1, num_bits=256)
    b2 = generate_random_bits(seed=2, num_bits=256)
    assert b1 != b2


def test_dynamics_converge_to_fixed_point():
    v = np.zeros((8, 8))
    for _ in range(50):
        v = step(v)
    assert np.allclose(step(v), v, atol=1e-9), "dynamics must reach a stable state"
    total = v.sum(axis=0)
    assert np.all(total[1:] == 0), "symmetric components must stay at zero"
    assert 0 < total[0] < 8
