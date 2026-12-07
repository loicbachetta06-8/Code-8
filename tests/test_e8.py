from code8.e8 import e8_roots, lattice_index_in_z8, verify


def test_240_roots():
    roots = e8_roots()
    assert len(roots) == 240
    assert len(set(roots)) == 240
    assert all(sum(x * x for x in r) == 4 for r in roots)


def test_roots_closed_under_negation():
    root_set = set(e8_roots())
    assert all(tuple(-x for x in r) in root_set for r in root_set)


def test_construction_a_membership():
    from code8.combinatorics import extended_hamming_codewords

    code = set(extended_hamming_codewords())
    assert all(tuple(abs(x) % 2 for x in r) in code for r in e8_roots())


def test_lattice_index():
    assert lattice_index_in_z8() == 16


def test_verify_all_pass():
    checks = verify()
    assert len(checks) == 9
    assert all(ok for _, ok, _ in checks)
