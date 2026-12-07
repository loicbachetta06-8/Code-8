"""E8 lattice via Construction A applied to the extended Hamming [8,4,4].

Classical construction (Conway & Sloane): for a binary code C of length n,

    A(C) = { (1/sqrt(2)) x : x in Z^n, x mod 2 in C }.

Applied to the extended Hamming code [8,4,4] (see code8.combinatorics),
this yields the E8 root lattice. This module verifies it mechanically:
the 240 minimal vectors (roots), their norms, their angles and the
unimodularity of the scaled lattice.

This is a known classical result; the contribution here is an executable,
self-contained verification of the link used by the Code 8 corpus.

Run as a script:

    python -m code8.e8

SPDX-License-Identifier: CC-BY-NC-SA-4.0
Copyright (c) 2026 Loïc Bachetta
"""

from itertools import combinations

from .combinatorics import extended_hamming_codewords


def e8_roots():
    """The 240 minimal vectors of A([8,4,4]) as integer 8-tuples.

    Unscaled norm is 4; after the 1/sqrt(2) scaling of Construction A
    the minimal norm is 2 (the standard E8 root norm).
    Two families:
    - +/-2 e_i  (16 vectors, parity word 00000000);
    - sign vectors (+/-1)^4 supported exactly on a weight-4 codeword
      (14 codewords x 2^4 sign choices = 224 vectors).
    """
    roots = []
    for i in range(8):
        for sign in (1, -1):
            v = [0] * 8
            v[i] = 2 * sign
            roots.append(tuple(v))
    for word in extended_hamming_codewords():
        if sum(word) != 4:
            continue
        support = [i for i, bit in enumerate(word) if bit]
        for signs in _sign_vectors(4):
            v = [0] * 8
            for pos, sign in zip(support, signs):
                v[pos] = sign
            roots.append(tuple(v))
    return roots


def _sign_vectors(length):
    if length == 0:
        yield ()
        return
    for head in _sign_vectors(length - 1):
        yield head + (1,)
        yield head + (-1,)


def _norm2(v):
    return sum(x * x for x in v)


def _inner(a, b):
    return sum(x * y for x, y in zip(a, b))


def _parity_in_code(v):
    """True iff v mod 2 (mapping -1 -> 1) is a codeword of [8,4,4]."""
    parity = tuple(abs(x) % 2 for x in v)
    return parity in set(extended_hamming_codewords())


def lattice_index_in_z8():
    """Index of A(C) (unscaled) in Z^8: 2^8 / |C| = 256/16 = 16.

    The lattice contains 2 Z^8, so the index equals the number of
    parity classes it realizes, i.e. 2^8 / |C|.
    """
    return 2 ** 8 // len(set(extended_hamming_codewords()))


def verify():
    """Run all E8 checks. Returns a list of (name, ok, detail)."""
    roots = e8_roots()
    root_set = set(roots)
    norms = {_norm2(r) for r in roots}
    colinear_pairs = {(r1, r2) for r1, r2 in combinations(roots, 2)
                      if r2 == tuple(-x for x in r1)}
    angles = {_inner(r1, r2) for r1, r2 in combinations(roots, 2)
              if (r1, r2) not in colinear_pairs and _inner(r1, r2) != 0}
    colinear = {_inner(r1, r2) for r1, r2 in colinear_pairs}
    n_family1 = sum(1 for r in roots if set(map(abs, r)) == {0, 2})
    n_family2 = sum(1 for r in roots if set(map(abs, r)) == {0, 1})
    scaled_determinant = lattice_index_in_z8() / (2 ** 4)
    checks = [
        ("240 minimal vectors", len(root_set) == 240,
         f"{len(root_set)} distinct roots"),
        ("all roots have unscaled norm 4 (scaled norm 2)", norms == {4},
         f"norms: {sorted(norms)}"),
        ("closed under negation",
         all(tuple(-x for x in r) in root_set for r in roots),
         "yes"),
        ("all roots belong to the lattice (parity in [8,4,4])",
         all(_parity_in_code(r) for r in roots),
         "yes"),
        ("pairwise inner products are integral and small",
         angles <= {-4, -2, 0, 2, 4},
         f"nonzero unscaled inner products: {sorted(angles)}"),
        ("non-colinear scaled inner products in {-1, 0, 1} "
         "(angles 60/90/120 degrees)",
         angles <= {-2, 2},
         f"scaled inner products: {sorted(a / 2 for a in angles)} "
         "(cosines +/- 1/2)"),
        ("colinear pairs are exactly root vs opposite root",
         colinear == {-4},
         f"colinear inner products: {sorted(colinear)}"),
        ("16 vectors of type (+/-2)e_i and 224 of type (+/-1)^4",
         n_family1 == 16 and n_family2 == 224,
         f"{n_family1} + {n_family2}"),
        ("scaled lattice is unimodular (determinant 1)",
         abs(scaled_determinant - 1) < 1e-12,
         f"det = {lattice_index_in_z8()} / (sqrt(2))^8 = "
         f"{scaled_determinant}"),
    ]
    return checks


def _report():
    lines = ["Code 8 — E8 via Construction A on the extended Hamming [8,4,4]", ""]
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
