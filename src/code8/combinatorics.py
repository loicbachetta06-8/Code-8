"""Combinatorial foundations of the Code 8 (research module).

This module contains only what is mechanically verifiable, independently
of any human interpretation:

- C(8,3) = 56 triplets on 8 elements;
- the extended binary Hamming code [8,4,4] has 16 codewords, 14 of
  which have weight 4;
- those 14 weight-4 codewords are exactly the blocks of the Steiner
  system S(3,4,8): every 3-element subset of the 8 points lies in
  exactly one block.

Run as a script to print the full verification report:

    python -m code8.combinatorics

SPDX-License-Identifier: CC-BY-NC-SA-4.0
Copyright (c) 2026 Loïc Bachetta
"""

from itertools import combinations

POINTS = tuple(range(1, 9))


def triplets():
    """All 3-element subsets of the 8 Code 8 points: exactly C(8,3) = 56."""
    return list(combinations(POINTS, 3))


def _parity_check():
    """Rows of the 3x7 parity-check matrix of the [7,4,3] Hamming code.

    Column i (for i = 1..7) is the binary representation of i.
    """
    return [[(i >> shift) & 1 for i in range(1, 8)] for shift in (2, 1, 0)]


def extended_hamming_codewords():
    """The 16 codewords of the extended Hamming [8,4,4] code.

    A codeword is (u, p) where u has length 7 and satisfies H u = 0,
    and p is the overall parity bit making the total weight even.
    Returns tuples of 8 bits (0/1), position 1..8.
    """
    h = _parity_check()
    words = []
    for u in _bit_vectors(7):
        if all(sum(row[j] * u[j] for j in range(7)) % 2 == 0 for row in h):
            parity = sum(u) % 2
            words.append(tuple(u) + (parity,))
    return words


def _bit_vectors(length):
    if length == 0:
        yield ()
        return
    for head in _bit_vectors(length - 1):
        yield head + (0,)
        yield head + (1,)


def steiner_blocks():
    """The 14 weight-4 codewords as blocks (tuples of point labels 1..8).

    These form the Steiner system S(3,4,8).
    """
    return [tuple(i + 1 for i, bit in enumerate(word) if bit)
            for word in extended_hamming_codewords() if sum(word) == 4]


def weight_distribution():
    """Weight histogram of the [8,4,4] code: {0: 1, 4: 14, 8: 1}."""
    dist = {}
    for word in extended_hamming_codewords():
        dist[sum(word)] = dist.get(sum(word), 0) + 1
    return dict(sorted(dist.items()))


def minimum_distance():
    """Minimum Hamming distance between two distinct codewords."""
    words = extended_hamming_codewords()
    return min(sum(a != b for a, b in zip(w1, w2))
               for i, w1 in enumerate(words) for w2 in words[i + 1:])


def block_pairwise_intersections():
    """Sizes of pairwise intersections of Steiner blocks (each 0 or 2)."""
    blocks = steiner_blocks()
    return {len(set(b1) & set(b2))
            for b1, b2 in combinations(blocks, 2)}


def point_replication():
    """Number of blocks containing each point (must be 7 for all)."""
    blocks = steiner_blocks()
    return {p: sum(p in b for b in blocks) for p in POINTS}


def triplet_coverage():
    """For each 3-subset, the number of blocks containing it (must be 1)."""
    blocks = [frozenset(b) for b in steiner_blocks()]
    return {t: sum(set(t) <= b for b in blocks) for t in triplets()}


def verify():
    """Run all checks. Returns a list of (name, ok, detail)."""
    cov = triplet_coverage()
    checks = [
        ("C(8,3) = 56 triplets", len(triplets()) == 56,
         f"{len(triplets())} triplets"),
        ("[8,4,4] code has 16 codewords",
         len(extended_hamming_codewords()) == 16,
         f"{len(extended_hamming_codewords())} codewords"),
        ("weight distribution {0: 1, 4: 14, 8: 1}",
         weight_distribution() == {0: 1, 4: 14, 8: 1},
         str(weight_distribution())),
        ("minimum distance = 4", minimum_distance() == 4,
         f"d_min = {minimum_distance()}"),
        ("14 Steiner blocks of size 4",
         len(steiner_blocks()) == 14 and all(len(b) == 4 for b in steiner_blocks()),
         f"{len(steiner_blocks())} blocks"),
        ("every 3-subset lies in exactly one block",
         all(n == 1 for n in cov.values()),
         f"{len(cov)} triplets covered, "
         f"deviations: {sorted(set(cov.values()) - {1}) or 'none'}"),
        ("any two blocks intersect in 0 or 2 points",
         block_pairwise_intersections() <= {0, 2},
         f"intersection sizes: {sorted(block_pairwise_intersections())}"),
        ("each point lies in exactly 7 blocks",
         set(point_replication().values()) == {7},
         str(point_replication())),
    ]
    return checks


def _report():
    lines = ["Code 8 — verification of the combinatorial foundations", ""]
    for name, ok, detail in verify():
        lines.append(f"[{'PASS' if ok else 'FAIL'}] {name}  ({detail})")
    ok_all = all(ok for _, ok, _ in verify())
    lines.append("")
    lines.append("All checks passed." if ok_all else "SOME CHECKS FAILED.")
    return "\n".join(lines), ok_all


if __name__ == "__main__":
    text, ok = _report()
    print(text)
    raise SystemExit(0 if ok else 1)
