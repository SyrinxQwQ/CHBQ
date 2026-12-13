#!/usr/bin/env python3
"""Full Mat_27(F4) commutants after deleting each d_i from a good Y333.

This is a 729-variable linear calculation, with no Lie, unitary or cubic
restriction on the unknown matrix. It does not assert based half-loop
transport or any result about an enlarged geometric marking quotient.
"""

from pathlib import Path
import json
import time

import numpy as np

D = Path(__file__).resolve().parent
MUL = np.array([[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]], dtype=np.uint8)
INV = np.array([0, 1, 3, 2], dtype=np.uint8)
LABELS = ["a", "b1", "c1", "d1", "b2", "c2", "d2", "b3", "c3", "d3"]
I = np.eye(27, dtype=np.uint8)


def multiply(a, b):
    a0, a1, b0, b1 = a & 1, a >> 1, b & 1, b >> 1
    p, q, r = a0 @ b0, a1 @ b1, (a0 ^ a1) @ (b0 ^ b1)
    return ((p ^ q) & 1) | (((r ^ p) & 1) << 1)


def commutant_rank(gens):
    # Row-major vec(X): vec(Xg+gX)=(I tensor g^T + g tensor I)vec(X).
    equations = np.vstack([np.kron(I, g.T) ^ np.kron(g, I) for g in gens])
    identity_vector = I.reshape(-1)
    # Check the upper bound independently: I is a nonzero kernel vector.
    assert not np.any(np.bitwise_xor.reduce(MUL[equations, identity_vector], axis=1))
    original_shape = equations.shape
    row_ids = np.arange(len(equations), dtype=np.int32)
    pivot_columns, pivot_rows = [], []
    for column in range(729):
        r = len(pivot_columns)
        nz = np.flatnonzero(equations[r:, column])
        if not len(nz):
            continue
        other = r + int(nz[0])
        equations[[r, other]] = equations[[other, r]]
        row_ids[[r, other]] = row_ids[[other, r]]
        equations[r, column:] = MUL[INV[equations[r, column]], equations[r, column:]]
        targets = np.flatnonzero(equations[r + 1 :, column]) + r + 1
        if len(targets):
            factors = equations[targets, column].copy()
            equations[targets, column:] ^= MUL[factors[:, None], equations[r, column:]]
        pivot_columns.append(column)
        pivot_rows.append(int(row_ids[r]))
        if len(pivot_columns) == 728:
            break
    assert len(pivot_columns) == 728
    # A nonzero scalar always commutes, so the lower bound 728 is exact.
    return {
        "equation_shape": list(original_shape),
        "rank_over_F4": 728,
        "commutant_dimension_over_F4": 1,
        "commutant_basis": "I_27",
        "pivot_columns": pivot_columns,
        "independent_original_equation_rows": pivot_rows,
    }


def main():
    started = time.monotonic()
    source = D / "search_y333.npz"
    tuples = np.load(source)["tuples"]
    assert tuples.shape == (2, 10, 27, 27)
    results = []
    for branch, generators in enumerate(tuples):
        assert all(np.array_equal(multiply(g, g), I) for g in generators)
        for arm, missing in enumerate((3, 6, 9), 1):
            keep = [i for i in range(10) if i != missing]
            local_started = time.monotonic()
            record = commutant_rank(generators[keep])
            record.update(
                {
                    "good_branch": branch,
                    "deleted_label": f"d{arm}",
                    "retained_labels": [LABELS[i] for i in keep],
                    "seconds": time.monotonic() - local_started,
                }
            )
            results.append(record)
            print(
                "PASS branch",
                branch,
                "delete",
                f"d{arm}",
                ": rank728, scalar commutant; seconds",
                record["seconds"],
                flush=True,
            )
    out = {
        "verified": True,
        "field": "F4=F2[w]/(w^2+w+1), encoding 0,1,w,w+1",
        "coordinate_order": "row-major 27 by 27 matrices in the standard minuscule basis",
        "source_array": "tuples (the two good Y333 branches)",
        "cases": results,
        "projective_centralizer_trivial": True,
        "projective_reason": "For any involution lift t, gtg^-1=lambda*t with lambda in F4^x implies lambda^2=1, hence lambda=1. Thus projective centralization of these nine involutions is strict centralization, whose only matrices are scalars.",
        "seconds": time.monotonic() - started,
        "scope": "Finite centralizer calculation only. It does not prove that a geometric sign half-loop commutes with these based meridians, nor does it determine relations among several such half-loops.",
    }
    (D / "y332_commutant_certificate.json").write_text(json.dumps(out, indent=2) + "\n")
    print("ALL SIX FULL MATRIX COMMUTANTS ARE F4*I; projective centralizers trivial.", flush=True)


if __name__ == "__main__":
    main()
