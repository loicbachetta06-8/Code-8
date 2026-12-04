"""Tests for the deterministic avatar generator.

SPDX-License-Identifier: CC-BY-NC-SA-4.0
Copyright (c) 2026 Loïc Bachetta
"""

import numpy as np
import pytest

from code8 import generate_avatar, render_avatar


def test_avatar_is_deterministic():
    a = render_avatar(size=64, seed=42)
    b = render_avatar(size=64, seed=42)
    assert np.array_equal(a, b)


def test_avatar_different_seeds_differ():
    a = render_avatar(size=64, seed=42)
    b = render_avatar(size=64, seed=777)
    assert not np.array_equal(a, b)


def test_avatar_is_horizontally_symmetric():
    pixels = render_avatar(size=64, cells=8, seed=42, shape="square")
    assert np.array_equal(pixels, pixels[:, ::-1])


def test_avatar_circle_mask_covers_corners():
    bg = (10, 20, 30)
    pixels = render_avatar(size=64, seed=42, shape="circle", bg=bg)
    assert tuple(pixels[0, 0]) == bg
    assert tuple(pixels[0, -1]) == bg
    assert tuple(pixels[-1, 0]) == bg
    assert tuple(pixels[-1, -1]) == bg


def test_avatar_square_has_no_background():
    bg = (10, 20, 30)
    pixels = render_avatar(size=64, seed=42, shape="square", bg=bg)
    assert not np.any(np.all(pixels == np.array(bg), axis=-1))


def test_avatar_invalid_args():
    with pytest.raises(ValueError):
        render_avatar(size=64, cells=7)
    with pytest.raises(ValueError):
        render_avatar(size=64, shape="hexagon")


def test_generate_avatar_writes_png(tmp_path):
    path = tmp_path / "avatar.png"
    pixels = generate_avatar(str(path), size=64, seed=1618)
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert pixels.shape == (64, 64, 3)
