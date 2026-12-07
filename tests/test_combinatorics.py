from itertools import combinations

from code8.combinatorics import (extended_hamming_codewords,
                                 minimum_distance, point_replication,
                                 steiner_blocks, triplet_coverage,
                                 triplets, verify, weight_distribution)


def test_56_triplets():
    ts = triplets()
    assert len(ts) == 56
    assert len(set(ts)) == 56
    assert ts == list(combinations(range(1, 9), 3))


def test_extended_hamming_code():
    words = extended_hamming_codewords()
    assert len(words) == 16
    assert weight_distribution() == {0: 1, 4: 14, 8: 1}
    assert minimum_distance() == 4


def test_steiner_system_s_3_4_8():
    blocks = steiner_blocks()
    assert len(blocks) == 14
    assert all(len(b) == 4 for b in blocks)
    cov = triplet_coverage()
    assert len(cov) == 56
    assert all(n == 1 for n in cov.values())
    assert set(point_replication().values()) == {7}


def test_verify_all_pass():
    checks = verify()
    assert len(checks) == 8
    assert all(ok for _, ok, _ in checks)
