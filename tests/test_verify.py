import hashlib

import numpy as np

from code8 import generate_art, render, save_png
from code8.verify import (certificate, read_png_rgb, search_seed,
                          verify_image)


def test_read_png_rgb_roundtrip(tmp_path):
    pixels = render(size=12, depth=3, seed=5)
    path = tmp_path / "img.png"
    save_png(path, pixels)
    decoded = read_png_rgb(path)
    assert decoded.shape == (12, 12, 3)
    assert np.array_equal(decoded, pixels)


def test_verify_exact_match(tmp_path):
    path = tmp_path / "art.png"
    generate_art(path, size=32, depth=6, seed=42)
    res = verify_image(path, seed=42, depth=6)
    assert res["ok"]
    assert res["match_pct"] == 100.0
    assert res["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_verify_rejects_wrong_seed(tmp_path):
    path = tmp_path / "art.png"
    generate_art(path, size=32, depth=6, seed=42)
    res = verify_image(path, seed=43, depth=6)
    assert not res["ok"]
    assert res["match_pct"] < 1.0


def test_verify_rejects_wrong_depth(tmp_path):
    path = tmp_path / "art.png"
    generate_art(path, size=32, depth=6, seed=42)
    res = verify_image(path, seed=42, depth=7)
    assert not res["ok"]


def test_verify_tileable(tmp_path):
    path = tmp_path / "tile.png"
    generate_art(path, size=32, depth=5, seed=9, tileable=True)
    assert verify_image(path, seed=9, depth=5, tileable=True)["ok"]
    assert not verify_image(path, seed=9, depth=5, tileable=False)["ok"]


def test_search_seed_finds_origin(tmp_path):
    path = tmp_path / "art.png"
    generate_art(path, size=32, depth=6, seed=37)
    matches = search_seed(path, depth=6, max_seed=100)
    assert [m["seed"] for m in matches] == [37]
    assert matches[0]["ok"]
    assert certificate(matches[0]).startswith("=== Certificat")


def test_search_no_match(tmp_path):
    path = tmp_path / "art.png"
    generate_art(path, size=32, depth=6, seed=900)
    matches = search_seed(path, depth=6, max_seed=50)
    assert matches == []


def test_verify_rejects_non_square(tmp_path):
    from code8.verify import read_png_rgb as _

    path = tmp_path / "art.png"
    generate_art(path, size=32, depth=6, seed=1)
    pixels = render(size=32, depth=6, seed=1)
    save_png(path, pixels[:16])
    res = verify_image(path, seed=1, depth=6)
    assert not res["ok"] and "reason" in res
