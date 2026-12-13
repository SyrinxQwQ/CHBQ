#!/usr/bin/env python3
"""The 21 whole-Mat solutions reduce to exactly three unitary orbits."""

from pathlib import Path
from itertools import product
import json, time
import numpy as np
import e6_finite_model as m
from full_matrix_tools import commuting_basis
from search_y333 import P

ROOT = Path(__file__).parent
TAGS = ["a", "b1", "c1", "d1", "b2", "c2", "d2", "b3", "c3", "d3"]


def main():
    start = time.monotonic()
    ys = np.load(ROOT / "search_y333.npz")["coxeter_tuples"]
    inp = json.loads((ROOT / "full_matrix_slice_certificate.json").read_text())
    sol = np.array([x["matrix"] for x in inp["solutions"]], dtype=np.uint8)
    index = {g.tobytes(): i for i, g in enumerate(sol)}
    fixed = [g for t, g in zip(TAGS, ys[0]) if t != "b3"]
    basis = commuting_basis(fixed)
    assert len(basis) == 3
    units = []
    perms = []
    coefficients = []
    pscalars = []
    selfadjoint = []
    for co in product(range(4), repeat=len(basis)):
        g = np.bitwise_xor.reduce(m.MUL[np.array(co)[:, None, None], basis], axis=0)
        if np.array_equal(m.mm(m.BAR[g].T, m.H), m.mm(m.H, g)):
            selfadjoint.append({"coefficients": co, "rank": m.rank(g)})
        if not m.preserves_H(g):
            continue
        inv = m.inverse(g)
        assert all(np.array_equal(m.mm(g, x), m.mm(x, g)) for x in fixed)
        assert not np.any(g[np.ix_([i for i in range(27) if i not in P], P)])
        scalar = m.scalar(g[np.ix_(P, P)])
        assert scalar in [1, 2, 3]
        perm = [index[m.mm(m.mm(g, x), inv).tobytes()] for x in sol]
        units.append(g)
        perms.append(perm)
        coefficients.append(co)
        pscalars.append(scalar)
    assert len(units) == 27
    assert len(selfadjoint) == 8
    assert [x["coefficients"] for x in selfadjoint if x["rank"] == 27] == [(1, 1, 1)]
    assert np.array_equal(np.bitwise_xor.reduce(basis, axis=0), m.I)
    for i in range(3):
        for j in range(3):
            assert np.array_equal(
                m.mm(basis[i], basis[j]), basis[i] if i == j else np.zeros_like(m.I)
            )
    assert [m.rank(g) for g in basis] == [1, 12, 14]
    orbits = []
    seen = set()
    transports = []
    for branch, y in enumerate(ys):
        rep = index[y[7].tobytes()]
        orbit = sorted({p[rep] for p in perms})
        assert not set(orbit) & seen
        seen.update(orbit)
        orbits.append({"branch": branch, "representative": rep, "indices": orbit})
        for i in orbit:
            k = next(k for k, p in enumerate(perms) if p[i] == rep)
            transports.append({"solution_index": i, "branch": branch, "centralizer_index": k})
    assert len(seen) == 21
    assert [len(o["indices"]) for o in orbits] == [9, 3, 9]
    print("Full commutant F4 dimension 3; all 64 elements enumerated.", flush=True)
    print("Unitary centralizer order 27; every restriction to P is scalar.", flush=True)
    print(
        "Three orthogonal idempotent ranks 1,12,14; unique nondegenerate invariant Hermitian form.",
        flush=True,
    )
    print(
        "All 21 solutions have exactly three unitary orbits:",
        [len(o["indices"]) for o in orbits],
        flush=True,
    )
    result = {
        "commutant_F4_dimension": 3,
        "unitary_order": 27,
        "orbits": orbits,
        "coefficients": coefficients,
        "P_scalars": pscalars,
        "permutations": perms,
        "primitive_idempotent_ranks": [1, 12, 14],
        "selfadjoint_commutant_elements": selfadjoint,
        "transports": sorted(transports, key=lambda x: x["solution_index"]),
        "seconds": time.monotonic() - start,
        "conclusion": "No standard-cubic or E6-Lie assumption is needed to normalize the missing b3: all whole-matrix solutions are equivalent to the three displayed branches. The initial nine-node normalization remains a geometric hypothesis.",
    }
    (ROOT / "full_matrix_orbit_certificate.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(
        ROOT / "full_matrix_orbit_data.npz",
        commutant_basis=basis,
        unitary_matrices=np.array(units, dtype=np.uint8),
    )
    print(
        "Saved exact conjugators for every solution; seconds",
        round(time.monotonic() - start, 3),
        flush=True,
    )


if __name__ == "__main__":
    main()
