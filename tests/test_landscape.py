import struct

import numpy as np

from code8 import heightmap, parallax
from code8.landscape import save_png_gray


def test_heightmap_shape_and_range():
    hm = heightmap(size=32, seed=1)
    assert hm.shape == (32, 32)
    assert hm.dtype == np.uint16
    assert hm.min() == 0 and hm.max() == 65535


def test_heightmap_8bit():
    hm = heightmap(size=32, seed=1, bit_depth=8)
    assert hm.dtype == np.uint8
    assert hm.max() == 255


def test_heightmap_deterministic():
    h1 = heightmap(size=16, seed=9)
    h2 = heightmap(size=16, seed=9)
    assert np.array_equal(h1, h2)


def test_heightmap_seeds_differ():
    h1 = heightmap(size=16, seed=9)
    h2 = heightmap(size=16, seed=10)
    assert not np.array_equal(h1, h2)


def test_heightmap_smooth_terrain():
    e = heightmap(size=128, seed=101).astype(float) / 65535.0
    assert 0.05 < e.std() < 0.4, "relief must be well spread"
    diff = np.abs(np.diff(e, axis=1)).mean()
    assert diff < 0.05, "terrain must be smooth, not noise"


def test_save_png_gray_16bit(tmp_path):
    hm = heightmap(size=16, seed=3)
    path = tmp_path / "hm.png"
    save_png_gray(path, hm, bit_depth=16)
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", data[16:24])
    bit_depth, color_type = data[24], data[25]
    assert (w, h) == (16, 16)
    assert bit_depth == 16 and color_type == 0


def test_parallax_shape_and_dtype():
    img = parallax(width=64, height=48, depth=4, seed=2, n_layers=4)
    assert img.shape == (48, 64, 3)
    assert img.dtype == np.uint8


def test_parallax_deterministic():
    p1 = parallax(width=32, height=24, depth=4, seed=5, n_layers=3)
    p2 = parallax(width=32, height=24, depth=4, seed=5, n_layers=3)
    assert np.array_equal(p1, p2)


def test_parallax_periodic_in_x():
    img = parallax(width=64, height=48, depth=4, seed=6, n_layers=3)
    assert not np.array_equal(img[:, 0], img[:, -1]), "adjacent samples differ"
    seam = np.abs(img[:, 0].astype(int) - img[:, -1].astype(int)).mean()
    step_mean = np.mean([np.abs(img[:, i + 1].astype(int) - img[:, i].astype(int)).mean()
                         for i in range(63)])
    assert seam <= step_mean * 1.6, "tiled continuation must be reasonably smooth"
