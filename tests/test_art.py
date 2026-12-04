import struct

import numpy as np

from code8 import generate_art, render, save_png


def test_render_shape_and_range():
    pixels = render(size=16, depth=4, seed=0)
    assert pixels.shape == (16, 16, 3)
    assert pixels.dtype == np.uint8


def test_render_deterministic():
    p1 = render(size=8, depth=4, seed=1)
    p2 = render(size=8, depth=4, seed=1)
    assert np.array_equal(p1, p2)


def test_save_png(tmp_path):
    pixels = render(size=8, depth=4, seed=0)
    path = tmp_path / "out.png"
    save_png(path, pixels)
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", data[16:24])
    assert (w, h) == (8, 8)


def test_tileable_periodic_field():
    from code8.art import _initial_field

    size = 16
    coords = np.arange(size) * (2 * np.pi / size)
    field = _initial_field(size, tileable=True).reshape(size, size, 8, 8)
    k = np.arange(1, 9)
    col0 = field[:, 0]
    wrapped = (np.sin(k[None, :, None] * (2 * np.pi)
                      + k[None, None, :] * coords[:, None, None]))
    assert np.allclose(col0, wrapped), "field must be exactly 2*pi-periodic in x"

    pixels = render(size=16, depth=6, seed=5, tileable=True)
    assert pixels.shape == (16, 16, 3)
    flat = render(size=16, depth=6, seed=5, tileable=False)
    assert not np.array_equal(flat[:, 0], flat[:, -1]), "non-tileable must differ"


def test_generate_art(tmp_path):
    path = tmp_path / "art.png"
    pixels = generate_art(path, size=8, depth=4, seed=3)
    assert path.exists()
    assert path.stat().st_size > 0
    assert pixels.shape == (8, 8, 3)
