"""Provenance verification: prove an image was rendered by this engine.

Pixel-exact comparison against a re-rendered reference. Verification is
only valid within the same implementation (same noise RNG): Python-rendered
works are verified here, browser-rendered works in verify.html.

SPDX-License-Identifier: CC-BY-NC-SA-4.0
Copyright (c) 2026 Loïc Bachetta
"""

import hashlib
import struct
import zlib

import numpy as np

from .art import render
from .generator import PHI, step


def decode_png(data):
    """Decodes PNG bytes (8-bit, color types 0/2/6) into an (h, w, 3) uint8 array."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG file")
    pos, idat, meta = 8, b"", None
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        tag = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + length]
        if tag == b"IHDR":
            meta = struct.unpack(">IIBBBBB", chunk)
        elif tag == b"IDAT":
            idat += chunk
        elif tag == b"IEND":
            break
        pos += 12 + length
    w, h, bit_depth, color_type = meta[0], meta[1], meta[2], meta[3]
    if bit_depth != 8 or color_type not in (0, 2, 6):
        raise ValueError("unsupported PNG (needs 8-bit gray/RGB/RGBA)")
    bpp = {0: 1, 2: 3, 6: 4}[color_type]
    raw = zlib.decompress(idat)
    stride = w * bpp
    out = bytearray(h * stride)
    prev = bytearray(stride)
    pos = 0
    for row in range(h):
        ftype = raw[pos]
        pos += 1
        line = bytearray(raw[pos:pos + stride])
        pos += stride
        if ftype == 1:
            for i in range(bpp, stride):
                line[i] = (line[i] + line[i - bpp]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                a = line[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pred = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[i] = (line[i] + pred) & 0xFF
        elif ftype != 0:
            raise ValueError("unsupported PNG filter")
        out[row * stride:(row + 1) * stride] = line
        prev = line
    arr = np.frombuffer(bytes(out), dtype=np.uint8).reshape(h, stride)
    if color_type == 0:
        rgb = np.stack([arr] * 3, axis=-1)
    else:
        rgb = arr.reshape(h, w, bpp)[:, :, :3]
    return rgb.copy()


def read_png_rgb(path):
    """Reads a PNG file into an (h, w, 3) uint8 array."""
    return decode_png(open(path, "rb").read())


def _initial_rows(size, depth, seed, tileable, n_rows):
    """Renders only the first n_rows pixel rows (cheap seed pre-filter)."""
    if tileable:
        coords = np.arange(size) * (2 * np.pi / size)
        xx, yy = np.meshgrid(coords, coords)
    else:
        xs = np.linspace(-2.0, 2.0, size)
        ys = np.linspace(-2.0, 2.0, size)
        xx, yy = np.meshgrid(xs, ys)
    x = xx[:n_rows].ravel()
    y = yy[:n_rows].ravel()
    k = np.arange(8) + 1
    v = np.sin(k[None, :, None] * x[:, None, None]
               + k[None, None, :] * y[:, None, None])
    if seed is not None:
        noise = np.random.default_rng(seed).standard_normal((1, 8, 8))
        v = v + 0.05 * noise
    for _ in range(depth):
        v = step(v)
    t = v.sum(axis=-2)
    chans = [(0.5 + 0.5 * np.cos(2 * np.pi * (t[:, kk] * 0.6 * PHI + kk / 3.0))) * 255
             for kk in range(3)]
    return np.stack(chans, axis=-1).reshape(n_rows, size, 3).astype(np.uint8)


def _core_verify(img, seed, depth, tileable, sha256):
    h, w, _ = img.shape
    if h != w:
        return {"ok": False, "reason": f"image {w}x{h}: seule une image carrée "
                                        "peut être une œuvre Code 8"}
    ref = render(size=w, depth=depth, seed=seed, tileable=tileable)
    matches = int((ref == img).all(axis=-1).sum())
    return {
        "ok": matches == w * h,
        "match_pct": 100.0 * matches / (w * h),
        "size": w,
        "depth": depth,
        "seed": seed,
        "tileable": tileable,
        "sha256": sha256,
    }


def verify_image(path, seed, depth=8, tileable=False):
    """Pixel-exact verification of a claim (seed, depth, tileable).

    Returns a dict: ok, match_pct, size, depth, seed, tileable, sha256.
    """
    data = open(path, "rb").read()
    return verify_bytes(data, seed, depth=depth, tileable=tileable)


def verify_bytes(data, seed, depth=8, tileable=False):
    """Same as verify_image, from raw PNG bytes."""
    img = decode_png(data)
    return _core_verify(img, seed, depth, tileable,
                        hashlib.sha256(data).hexdigest())


def _core_search(img, depth, tileable, max_seed, verify_one):
    h, w, _ = img.shape
    if h != w:
        raise ValueError("seule une image carrée peut être vérifiée")
    target = img[:8]
    matches = []
    for seed in range(max_seed + 1):
        probe = _initial_rows(w, depth, seed, tileable, 8)
        if not np.array_equal(probe, target):
            continue
        full = verify_one(seed)
        if full["ok"]:
            matches.append(full)
    return matches


def search_seed(path, depth=8, tileable=False, max_seed=999):
    """Finds seeds whose render matches the image pixel-exactly.

    Cheap first-8-rows pre-filter, then full-image confirmation.
    Returns a list of result dicts.
    """
    return search_bytes(open(path, "rb").read(), depth=depth,
                        tileable=tileable, max_seed=max_seed)


def search_bytes(data, depth=8, tileable=False, max_seed=999):
    """Same as search_seed, from raw PNG bytes."""
    img = decode_png(data)
    return _core_search(
        img, depth, tileable, max_seed,
        lambda s: _core_verify(img, s, depth, tileable,
                               hashlib.sha256(data).hexdigest()))


def certificate(result, source="Python code8-fractal"):
    """Formats a verification result as a copy-paste certificate block."""
    lines = [
        "=== Certificat de provenance Code 8 ===",
        f"Moteur       : {source} v{__import__('code8').__version__}",
        f"Graine       : {result['seed']}",
        f"Taille       : {result['size']} x {result['size']}",
        f"Profondeur   : {result['depth']}",
        f"Tuilable     : {'oui' if result.get('tileable') else 'non'}",
        f"Correspondance : {result['match_pct']:.1f} % (pixel-exact)",
        f"SHA-256      : {result['sha256']}",
        "Vérificateur : code8 verify / verify.html — github.com/loicbachetta06-8/Code-8",
    ]
    return "\n".join(lines)
