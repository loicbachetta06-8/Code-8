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


def test_generate_art(tmp_path):
    path = tmp_path / "art.png"
    pixels = generate_art(path, size=8, depth=4, seed=3)
    assert path.exists()
    assert path.stat().st_size > 0
    assert pixels.shape == (8, 8, 3)
