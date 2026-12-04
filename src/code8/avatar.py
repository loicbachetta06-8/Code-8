"""Deterministic avatar generator: symmetrical Code 8 identicons.

Each seed produces a unique, reproducible avatar: the left half of a
cells x cells grid evolves the Code 8 chaos dynamics, the right half is
mirrored, and colors come from the golden-ratio cosine palette used by
the fractal renderer.

No third-party imaging dependency: writes PNG files directly.

SPDX-License-Identifier: CC-BY-NC-SA-4.0
Copyright (c) 2026 Loïc Bachetta
"""

import numpy as np

from .art import save_png
from .generator import PHI, step


def _avatar_field(cells, seed):
    """Builds the batched (half*cells, 8, 8) initial state for the left half."""
    half = cells // 2
    coords = np.arange(cells) * (2 * np.pi / cells)
    xx, yy = np.meshgrid(coords, coords)
    x = xx[:, :half].ravel()
    y = yy[:, :half].ravel()
    k = np.arange(8) + 1
    ai = k[None, :, None]
    bj = k[None, None, :]
    v = np.sin(ai * x[:, None, None] + bj * y[:, None, None])
    v = v + 0.15 * np.random.default_rng(seed).standard_normal((1, 8, 8))
    return v


def render_avatar(size=512, cells=8, depth=8, seed=None, shape="circle",
                  bg=(16, 18, 27)):
    """Renders a size x size symmetric avatar (uint8 RGB array).

    The left half of a cells x cells grid is evolved through the Code 8
    dynamics for `depth` steps, colored with the golden-ratio cosine
    palette and mirrored horizontally. With shape="circle" the pixels
    outside the inscribed disk take the background color `bg`.
    """
    if cells % 2:
        raise ValueError("cells must be even")
    if shape not in ("circle", "square"):
        raise ValueError("shape must be 'circle' or 'square'")

    v = _avatar_field(cells, seed)
    for _ in range(depth):
        v = step(v)
    t = v.sum(axis=-2)

    phase = (seed if seed is not None else 0) * PHI % 1.0
    left = np.empty((cells * cells // 2, 3))
    for k in range(3):
        c = 0.5 + 0.5 * np.cos(2 * np.pi * (t[:, k] * 0.6 * PHI + k / 3.0 + phase))
        left[:, k] = c * 255
    left = left.reshape(cells, cells // 2, 3)
    grid = np.concatenate([left, left[:, ::-1]], axis=1)

    idx = np.round(np.linspace(0, cells - 1, size)).astype(int)
    pixels = grid[idx][:, idx]

    if shape == "circle":
        yy, xx = np.mgrid[0:size, 0:size]
        cy = (size - 1) / 2.0
        mask = (xx - cy) ** 2 + (yy - cy) ** 2 <= (size / 2.0) ** 2
        pixels = np.where(mask[:, :, None], pixels, np.array(bg, dtype=np.uint8))
    return pixels.astype(np.uint8)


def generate_avatar(path, size=512, cells=8, depth=8, seed=None, shape="circle",
                    bg=(16, 18, 27)):
    """Renders the avatar and saves it as a PNG. Returns the pixel array."""
    pixels = render_avatar(size=size, cells=cells, depth=depth, seed=seed,
                           shape=shape, bg=bg)
    save_png(path, pixels)
    return pixels
