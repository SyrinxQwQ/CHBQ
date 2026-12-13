#!/usr/bin/env python3
"""Solve the missing node in all Mat27(F4), without imposing the E6 Lie space.

Necessary linear sandwiches C*N*C=C follow from N^2=0, commuting with an
opposite root D, and braid with C. In the D/C block decomposition, the lower
left block of the braid gives C0=I+A^2=I. This avoids assuming root membership.
"""

from pathlib import Path
from itertools import product
import json, time
import numpy as np
import e6_finite_model as m

ROOT = Path(__file__).parent
TAGS = ["a", "b1", "c1", "d1", "b2", "c2", "d2", "b3", "c3", "d3"]


def combine(co, basis):
    ix = np.flatnonzero(co)
    return (
        np.bitwise_xor.reduce(basis[ix], axis=0) if len(ix) else np.zeros((27, 27), dtype=np.uint8)
    )


def main():
    t0 = time.monotonic()
    Y = np.load(ROOT / "search_y333.npz")["coxeter_tuples"][0]
    tab = dict(zip(TAGS, Y))
    commuting = ["d1", "c1", "b1", "b2", "c2", "d2", "d3"]
    space = np.eye(729, dtype=np.uint8)
    for tag in commuting:
        g = tab[tag]
        assert np.all(g < 2)
        mats = space.T.reshape(-1, 27, 27)
        eq = ((mats @ g) ^ (g @ mats)) & 1
        ker = m.kernel2(eq.reshape(len(mats), 729).T)
        space = (space @ ker) & 1
        print("Commute", tag, "Mat27(F4) dimension", space.shape[1], flush=True)
    binary_basis = space.T.reshape(-1, 27, 27)
    coefficient_basis = np.concatenate([binary_basis, m.MUL[2, binary_basis]])
    herr = np.array([m.mm(m.BAR[x].T, m.H) ^ m.mm(m.H, x) for x in coefficient_basis])
    realco = m.kernel2(m.binary_equations(herr))
    real_basis = np.array([combine(co, coefficient_basis) for co in realco.T])
    print("Self-adjoint real slice F2 dimension", len(real_basis), flush=True)
    targets = []
    equations = []
    for c, d in [("c3", "d3"), ("a", "b1")]:
        C = tab[c] ^ m.I
        D = tab[d] ^ m.I
        assert np.array_equal(m.mm(m.mm(C, D), C), C)
        assert np.array_equal(m.mm(m.mm(D, C), D), D)
        matrices = np.array([m.mm(m.mm(C, x), C) for x in real_basis])
        equations.append(m.binary_equations(matrices))
        targets.extend(np.concatenate([C.ravel() & 1, C.ravel() >> 1]))
    target = np.array(targets, dtype=np.uint8)
    eq = np.vstack(equations)
    aug = m.kernel2(np.column_stack([eq, target]))
    nz = np.flatnonzero(aug[-1])
    assert len(nz)
    q = int(nz[0])
    base = aug[:-1, q]
    others = [i for i in range(aug.shape[1]) if i != q]
    directions = aug[:-1, others] ^ np.outer(base, aug[-1, others])
    base_matrix = combine(base, real_basis)
    directions = np.array([combine(co, real_basis) for co in directions.T])
    print("Necessary two braid sandwiches: affine F2 dimension", len(directions), flush=True)
    assert len(directions) <= 25
    counts = {
        "enumerated": 0,
        "square_zero": 0,
        "rank6": 0,
        "two_braids": 0,
        "preserve_cubic": 0,
        "in_E6_Lie": 0,
    }
    answers = []
    lie = m.LIE_BINARY
    inv = m.LIE_COORDINATES
    piv = m.LIE_PIVOTS
    for bits in product([0, 1], repeat=len(directions)):
        counts["enumerated"] += 1
        N = base_matrix ^ combine(np.array(bits, dtype=np.uint8), directions)
        if np.any(m.mm(N, N)):
            continue
        counts["square_zero"] += 1
        if m.rank(N) != 6:
            continue
        counts["rank6"] += 1
        g = m.I ^ N
        if not all(np.array_equal(m.power(m.mm(g, tab[t]), 3), m.I) for t in ["a", "c3"]):
            continue
        counts["two_braids"] += 1
        assert m.preserves_H(g)
        cub = m.preserves_cubic(g)
        counts["preserve_cubic"] += int(cub)
        v = np.concatenate([N.ravel() & 1, N.ravel() >> 1])
        co = inv @ v[piv] & 1
        inlie = bool(np.array_equal(lie @ co & 1, v))
        counts["in_E6_Lie"] += int(inlie)
        matches = [
            i
            for i, ys in enumerate(np.load(ROOT / "search_y333.npz")["coxeter_tuples"])
            if np.array_equal(g, ys[7])
        ]
        answers.append(
            {
                "parameters": list(bits),
                "preserves_cubic": cub,
                "in_E6_Lie": inlie,
                "matches_previous_branch": matches,
                "matrix": g.tolist(),
            }
        )
    print("Full-matrix counts:", counts, flush=True)
    print("Previous-branch matches:", [x["matches_previous_branch"] for x in answers], flush=True)
    result = {
        "complex_commuting_dimension": len(binary_basis),
        "selfadjoint_F2_dimension": len(real_basis),
        "affine_sandwich_dimension": len(directions),
        "counts": counts,
        "solutions": answers,
        "seconds": time.monotonic() - t0,
        "scope": "Exhaustive all-Mat27(F4) search after fixing the displayed nine-node matrices. Does not prove the geometric nine-node normalization.",
    }
    (ROOT / "full_matrix_slice_certificate.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(
        ROOT / "full_matrix_slice_data.npz",
        commuting_basis=binary_basis,
        selfadjoint_basis=real_basis,
        affine_base=base_matrix,
        affine_directions=directions,
    )
    print("Saved complete full-matrix slice; seconds", round(time.monotonic() - t0, 3), flush=True)


if __name__ == "__main__":
    main()
