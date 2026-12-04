"""Landscape generators: terrain heightmaps and 2D parallax backgrounds.

Both are seed-reproducible and can tile seamlessly in X (periodic field).

SPDX-License-Identifier: CC-BY-NC-SA-4.0
Copyright (c) 2026 Loïc Bachetta
"""

import struct
import zlib

import numpy as np

from .generator import step


def _terrain_field(size, seed, tileable, beta=0.7):
    """Fractal Brownian terrain on the Code 8 frequency lattice (8x8 waves).

    Each of the 64 components is a plane wave with integer frequency 1..8
    per axis, amplitude decaying as 1/f^beta and a per-seed phase, so the
    field is exactly periodic in [0, 2*pi) when tileable=True.
    Normalization is percentile-based (2nd-98th) for well-spread relief.
    """
    if tileable:
        coords = np.arange(size) * (2 * np.pi / size)
    else:
        coords = np.linspace(0.0, 2 * np.pi, size)
    xx, yy = np.meshgrid(coords, coords)
    if seed is None:
        i = np.arange(8.0)[:, None]
        j = np.arange(8.0)[None, :]
        phases = 0.6 * np.sin(i * 2.399963229728653 + j * 1.618033988749895)
    else:
        phases = 2 * np.pi * np.random.default_rng(seed).random((8, 8))
    elevation = np.zeros((size, size))
    for i in range(8):
        for j in range(8):
            amp = 1.0 / ((i + 1) * (j + 1)) ** beta
            elevation += amp * np.sin((i + 1) * xx + (j + 1) * yy
                                      + phases[i, j])
    lo, hi = np.percentile(elevation, 2.0), np.percentile(elevation, 98.0)
    if hi - lo < 1e-12:
        return np.zeros_like(elevation)
    return np.clip((elevation - lo) / (hi - lo), 0.0, 1.0)


def heightmap(size=512, seed=None, tileable=False, bit_depth=16, beta=0.7):
    """Generates a terrain heightmap on the Code 8 frequency lattice.

    Returns a (size, size) array: uint16 in [0, 65535] (bit_depth=16, the
    format Unity/Unreal/Godot importers expect) or uint8 (bit_depth=8).
    With tileable=True, edges match seamlessly for infinite terrains.
    Each seed yields a different, reproducible landscape.
    """
    e = _terrain_field(size, seed, tileable, beta=beta)
    if bit_depth == 16:
        return (e * 65535.0).astype(np.uint16)
    return (e * 255.0).astype(np.uint8)


def save_png_gray(path, pixels, bit_depth=8):
    """Writes a 2D array as a grayscale PNG (color type 0)."""
    pixels = np.ascontiguousarray(pixels)
    h, w = pixels.shape
    if bit_depth == 16:
        raw = b"".join(b"\x00" + row.astype(">u2").tobytes() for row in pixels)
    else:
        raw = b"".join(b"\x00" + row.astype(np.uint8).tobytes() for row in pixels)
    compressed = zlib.compress(raw, 9)

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, bit_depth, 0, 0, 0, 0))
           + chunk(b"IDAT", compressed)
           + chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(png)


HYPSO_STOPS = np.array([
    [38, 70, 120],     # deep water
    [70, 130, 160],    # shallow water
    [194, 178, 128],   # sand
    [86, 140, 80],     # plains
    [60, 100, 60],     # forest
    [128, 128, 120],   # rock
    [235, 235, 235],   # snow
])


def colorize_heightmap(e):
    """Maps a [0, 1] elevation array to a hypsometric RGB image (uint8)."""
    e = np.asarray(e, dtype=float)
    xs = np.linspace(0.0, 1.0, len(HYPSO_STOPS))
    return np.stack([np.interp(e, xs, HYPSO_STOPS[:, k])
                     for k in range(3)], axis=-1).astype(np.uint8)


def generate_heightmap(path, size=512, seed=None, tileable=False,
                       bit_depth=16, beta=0.7):
    """Generates a terrain heightmap and saves it as grayscale PNG."""
    hm = heightmap(size=size, seed=seed, tileable=tileable,
                   bit_depth=bit_depth, beta=beta)
    save_png_gray(path, hm, bit_depth=bit_depth)
    return hm


def _ridge_signal(width, depth, seed):
    """Per-column terrain height signal in [-1, 1], periodic in X."""
    coords = np.arange(width) * (2 * np.pi / width)
    k = np.arange(8) + 1
    phase = np.cos(np.pi * (3 - np.sqrt(5)) * k)
    v = k[None, :, None] * coords[:, None, None] \
        + k[None, None, :] * phase[None, None, :]
    v = np.sin(v)
    if seed is not None:
        v = v + 0.05 * np.random.default_rng(seed).standard_normal((1, 8, 8))
    for _ in range(depth):
        v = step(v)
    r = v.sum(axis=-2)[:, 0]
    rmin, rmax = float(r.min()), float(r.max())
    if rmax - rmin < 1e-12:
        return np.zeros_like(r)
    return 2.0 * (r - rmin) / (rmax - rmin) - 1.0


def parallax(width=1024, height=512, depth=8, seed=None, n_layers=4):
    """Generates a layered 2D game background (synthwave-style mountains).

    The sky gradient holds a soft sun; n_layers mountain ridges stack from
    hazy (far) to dark (near). Periodic in X: the image tiles seamlessly.
    Returns an (height, width, 3) uint8 array.
    """
    r = _ridge_signal(width, depth, seed)
    img = np.empty((height, width, 3), dtype=np.uint8)

    top = np.array([43, 30, 78], dtype=float)
    horizon_col = np.array([232, 146, 90], dtype=float)
    t = (np.arange(height) / max(height - 1, 1))[:, None, None]
    img[:] = (top + (horizon_col - top) * t).astype(np.uint8)

    sun_x = int((seed * 0.6180339887) % 1.0 * width) if seed else width // 2
    sun_y, sun_r = int(height * 0.38), max(height // 14, 4)
    yy, xx = np.mgrid[0:height, 0:width]
    dist = np.sqrt((xx - sun_x) ** 2 + (yy - sun_y) ** 2)
    glow = np.clip(1.0 - dist / (sun_r * 4.0), 0.0, 1.0) ** 2
    core = np.clip(1.0 - dist / sun_r, 0.0, 1.0)[:, :, None]
    sun = ((255 - img.astype(float)) * (core + 0.35 * glow[:, :, None])).clip(0, 255)
    img = np.clip(img.astype(float) + sun, 0, 255).astype(np.uint8)

    horizon = int(height * 0.55)
    far = np.array([142, 166, 201], dtype=float)
    near = np.array([16, 18, 38], dtype=float)
    yy = np.arange(height)[:, None]
    for j in range(n_layers):
        tj = j / max(n_layers - 1, 1)
        amp = height * (0.10 + 0.28 * tj)
        base = horizon - int(height * 0.02) + int(height * 0.11 * j)
        ridge = np.clip(base - (amp * (r * 0.5 + 0.5)).astype(int), 0, height - 1)
        color = (far + (near - far) * tj).astype(np.uint8)
        img[yy >= ridge[None, :], :] = color[None, None, :]
    return img


def generate_parallax(path, width=1024, height=512, depth=8, seed=None,
                      n_layers=4):
    """Generates a parallax background and saves it as a PNG."""
    from .art import save_png

    pixels = parallax(width=width, height=height, depth=depth, seed=seed,
                      n_layers=n_layers)
    save_png(path, pixels)
    return pixels
