"""Fractal art renderer: visualizes Code 8 chaos dynamics as PNG images.

No third-party imaging dependency: writes PNG files directly.

SPDX-License-Identifier: CC-BY-NC-SA-4.0
Copyright (c) 2026 Loïc Bachetta
"""

import struct
import zlib

import numpy as np

from .generator import PHI, step


def _initial_field(size, seed=None, tileable=False):
    """Builds the batched (size*size, 8, 8) initial state from pixel coordinates.

    Each of the 64 state components is a sinusoidal interference pattern of
    the pixel coordinates, with integer frequencies 1..8 — the chaos dynamics
    then folds these patterns into fractal structures.

    With tileable=True the coordinates span [0, 2*pi) with integer
    frequencies, so the field is exactly periodic; since the dynamics are
    per-pixel, the rendered image is seamlessly tileable.
    """
    if tileable:
        coords = np.arange(size) * (2 * np.pi / size)
        xx, yy = np.meshgrid(coords, coords)
    else:
        xs = np.linspace(-2.0, 2.0, size)
        ys = np.linspace(-2.0, 2.0, size)
        xx, yy = np.meshgrid(xs, ys)
    x = xx.ravel()
    y = yy.ravel()
    k = np.arange(8) + 1
    ai = k[None, :, None]
    bj = k[None, None, :]
    v = np.sin(ai * x[:, None, None] + bj * y[:, None, None])
    if seed is not None:
        v = v + 0.05 * np.random.default_rng(seed).standard_normal((1, 8, 8))
    return v


def render(size=512, depth=8, seed=None, tileable=False):
    """Renders a size x size RGB image (uint8 array) of the Code 8 dynamics.

    Each pixel evolves an 8x8 state for `depth` steps; the final state is
    mapped to color through a golden-ratio cosine palette.
    With tileable=True the image tiles seamlessly.
    """
    v = _initial_field(size, seed, tileable=tileable)
    for _ in range(depth):
        v = step(v)
    t = v.sum(axis=-2)
    channels = []
    for k in range(3):
        c = 0.5 + 0.5 * np.cos(2 * np.pi * (t[:, k] * 0.6 * PHI + k / 3.0))
        channels.append((c * 255).astype(np.uint8))
    pixels = np.stack(channels, axis=-1).reshape(size, size, 3)
    return pixels


def png_bytes(pixels):
    """Serializes an (H, W, 3) uint8 array as PNG bytes."""
    pixels = np.ascontiguousarray(pixels, dtype=np.uint8)
    h, w, _ = pixels.shape
    raw = b"".join(b"\x00" + row.tobytes() for row in pixels)
    compressed = zlib.compress(raw, 9)

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", compressed)
            + chunk(b"IEND", b""))


def save_png(path, pixels):
    """Writes an (H, W, 3) uint8 array as a PNG file."""
    with open(path, "wb") as f:
        f.write(png_bytes(pixels))


def generate_art(path, size=512, depth=8, seed=None, tileable=False):
    """Renders the fractal and saves it as a PNG. Returns the pixel array."""
    pixels = render(size=size, depth=depth, seed=seed, tileable=tileable)
    save_png(path, pixels)
    return pixels
