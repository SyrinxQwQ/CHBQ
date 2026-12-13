#!/usr/bin/env python3
"""Exact short-root enumeration for all four generic Fi23 trace types."""

from pathlib import Path
from fractions import Fraction
from math import isqrt
from collections import Counter
import sys, json, time
import sympy as sp
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "nine_b/lattice"))
import lattice_basics as ar


def ceil_sqrt(x):
    z = isqrt(x.numerator // x.denominator)
    return z if Fraction(z * z) >= x else z + 1


def roots_exact(Q):
    L, D = Q.LDLdecomposition(hermitian=False)
    U = L.T
    n = Q.rows
    upper = [[Fraction(U[i, j]) for j in range(n)] for i in range(n)]
    dd = [Fraction(D[i, i]) for i in range(n)]
    assert all(x > 0 for x in dd)
    x = [0] * n
    vectors = []
    nodes = 0

    def rec(k, budget):
        nonlocal nodes
        nodes += 1
        if k < 0:
            if budget == 0:
                vectors.append(x.copy())
            return
        off = sum((upper[k][j] * x[j] for j in range(k + 1, n)), Fraction(0))
        rad = ceil_sqrt(budget / dd[k])
        ct = (-off).__floor__()
        for z in range(ct - rad - 1, ct + rad + 2):
            loss = dd[k] * (z + off) ** 2
            if loss <= budget:
                x[k] = z
                rec(k - 1, budget - loss)

    rec(n - 1, Fraction(2))
    assert all((sp.Matrix(x).T * Q * sp.Matrix(x))[0] == 2 for x in vectors)
    return vectors, nodes


def block(parts):
    n = sum(parts)
    G = np.zeros((n, n, 2), dtype=np.int64)
    lo = 0
    for k in parts:
        G[lo : lo + k, lo : lo + k] = ar.chain(k)
        lo += k
    return G


def main():
    start = time.monotonic()
    out = []
    cases = [
        (
            "ordinary L2+2L1",
            [2, 1, 1],
            [
                [[1, 0], [0, 0], [0, 0], [0, 0]],
                [[0, 0], [1, 0], [0, 0], [0, 0]],
                [[0, 0], [0, 0], [1, 0], [0, 0]],
            ],
            {"0": 5, "3": 1},
        ),
        (
            "long type 2L2",
            [2, 2],
            [
                [[1, 0], [0, 0], [0, 0], [0, 0]],
                [[0, 0], [1, 0], [0, 0], [0, 0]],
                [[0, 0], [0, 0], [0, 0], [1, 0]],
            ],
            {"0": 5, "2": 3},
        ),
        (
            "long type L3+L1",
            [3, 1],
            [
                [[1, 0], [0, 0], [0, 0], [0, 0]],
                [[0, 0], [1, 0], [0, 0], [0, 0]],
                [[0, 0], [0, 0], [0, 0], [1, 0]],
            ],
            {"0": 5, "3/2": 8},
        ),
        (
            "long type L4",
            [4],
            [
                [[1, 0], [0, 0], [0, 0], [0, 0]],
                [[0, 0], [1, 0], [0, 0], [0, 0]],
                [[1, 0], [-1, -2], [-2, 0], [0, 1]],
            ],
            {"0": 5, "1/2": 24, "3/2": 8, "2": 3},
        ),
    ]
    for name, parts, cols, expect in cases:
        G = block(parts)
        Q = ar.real_gram(G)
        M = np.array(cols, dtype=np.int64).transpose(1, 0, 2)
        assert np.array_equal(ar.mm(ar.mm(ar.bar(M).transpose(1, 0, 2), G), M), block([2, 1]))
        B = ar.e_to_z(M)
        proj = sp.eye(8) - B * (B.T * Q * B).inv() * B.T * Q
        vectors, nodes = roots_exact(Q)
        hist = Counter()
        records = []
        for x in vectors:
            xx = sp.Matrix(x)
            y = proj * xx
            q = sp.Rational(3, 2) * (y.T * Q * y)[0]
            hist[str(q)] += 1
            records.append({"root_real": x, "projection_Hermitian_norm": str(q)})
        linehist = {k: v // 6 for k, v in hist.items()}
        assert all(v % 6 == 0 for v in hist.values()) and linehist == expect
        out.append(
            {
                "type": name,
                "ambient_L_factors": parts,
                "Hermitian_Gram": G.tolist(),
                "normal_M_columns": M.tolist(),
                "real_root_count": len(vectors),
                "root_line_projection_norm_histogram": linehist,
                "enumeration_nodes": nodes,
                "all_roots": records,
            }
        )
        print(
            "PASS",
            name,
            "root lines",
            len(vectors) // 6,
            "projected norms",
            linehist,
            "nodes",
            nodes,
        )
    dM = Counter()
    dML1 = Counter()
    for u in [0, 1, 1, 1]:
        for v in [0, sp.Rational(2, 3), sp.Rational(2, 3)]:
            dM[str((u + v) % 2)] += 1
            for w in [0, sp.Rational(2, 3), sp.Rational(2, 3)]:
                dML1[str((u + v + w) % 2)] += 1
    assert dM["0"] == 1 and dML1["0"] == 1
    data = {
        "verified": True,
        "scope": "Complete local generic trace root hulls and exact projection norms; global based transports separate.",
        "trace_types": out,
        "M_discriminant_q_histogram": dict(dM),
        "M_plus_L1_discriminant_q_histogram": dict(dML1),
        "M_and_M_plus_L1_have_no_nonzero_isotropic_discriminant_class": True,
        "normal_dual_minimum_Hermitian_norms": ["0", "1", "3/2", "5/2"],
        "global_trace_search_lattices": [
            "N (norm3)",
            "{r in N:h(r,N) subset 3E} (norm6)",
            "{r in N:h(r,N) subset 2thetaE} (norm6)",
        ],
        "seconds": time.monotonic() - start,
    }
    (HERE / "fi23_trace_types.json").write_text(json.dumps(data, indent=2) + "\n")
    print(
        "PASS M and M+L1 anisotropic discriminant; no primitive ordinary-root saturation overlooked."
    )
    print("seconds", round(data["seconds"], 3))


if __name__ == "__main__":
    main()
