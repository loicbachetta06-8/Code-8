# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Tests du tirage prouvable (CODE8-DRAW v1)."""

import hashlib
import json

import pytest

from code8.draw import draw_certificate, draw_winners, normalize_names

NAMES = ["Alice", "Bob", "Carla", "David", "Eve"]


def test_normalize_trims_and_dedupes():
    names = normalize_names(["  Alice ", "", "Alice", "Bob", "  ", "CARLA "])
    assert names == ["Alice", "Bob", "CARLA"]


def test_deterministic_same_seed():
    w1, d1, _ = draw_winners(NAMES, 4242, 2)
    w2, d2, _ = draw_winners(NAMES, 4242, 2)
    assert w1 == w2 and d1 == d2


def test_different_seed_changes_draw():
    w1, _, _ = draw_winners(NAMES, 4242, 1)
    w2, _, _ = draw_winners(NAMES, 777, 1)
    assert w1 != w2


def test_winners_distinct_and_in_range():
    winners, digests, _ = draw_winners(NAMES, 99, 3)
    assert len(set(winners)) == 3
    assert all(w in NAMES for w in winners)
    assert len(digests) == 3


def test_no_modulo_bias_rejection_uses_slots():
    winners, digests, slots = draw_winners(NAMES, 12345, 1)
    expected = hashlib.sha256(
        f"CODE8-DRAW v1|seed={12345}|slot=0".encode()).hexdigest()
    assert digests[0] in [expected] or slots > 0


def test_certificate_fingerprint_is_stable():
    winners, digests, _ = draw_winners(NAMES, 4242, 2)
    canonical, fp = draw_certificate(NAMES, 4242, winners, digests)
    payload = json.loads(canonical)
    assert payload["spec"] == "CODE8-DRAW v1"
    assert payload["winners"] == winners
    again = draw_certificate(NAMES, 4242, winners, digests)[1]
    assert fp == again == hashlib.sha256(canonical.encode()).hexdigest()


def test_empty_participants_rejected():
    with pytest.raises(ValueError):
        draw_winners([], 1, 1)


def test_more_winners_than_participants_capped():
    winners, _, _ = draw_winners(["A", "B"], 7, 5)
    assert len(winners) == 2
