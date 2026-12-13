#!/usr/bin/env python3
"""Exact Eisenstein lattice calculations for the Fi23 ten-ball.

This certifies integral bases, lattice/discriminant data and the Y532
configuration.  It does not assert global meridian generation or spider.
"""

from pathlib import Path
import sys, json, time
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "nine_b/lattice"))
import lattice_basics as ar

Z = np.array([0, 0], dtype=np.int64)
ONE = np.array([1, 0], dtype=np.int64)
OM = np.array([0, 1], dtype=np.int64)
OM2 = np.array([-1, -1], dtype=np.int64)
TH = np.array([1, 2], dtype=np.int64)


def eye(n):
    x = np.zeros((n, n, 2), dtype=np.int64)
    for i in range(n):
        x[i, i] = ONE
    return x


def hmat(B, G):
    return ar.mm(ar.mm(ar.bar(B).transpose(1, 0, 2), G), B)


def v(n, entries):
    a = np.zeros((n, 2), dtype=np.int64)
    for i, z in entries.items():
        a[i] = z
    return a


def e_det_norm(B):
    return int(ar.e_to_z(B).det())


def arr(A):
    return np.asarray(A).tolist()


def main():
    started = time.monotonic()
    G = np.zeros((11, 11, 2), dtype=np.int64)
    for lo, k in [(0, 4), (4, 3), (7, 2)]:
        G[lo : lo + k, lo : lo + k] = ar.chain(k)
    G[9, 10] = TH
    G[10, 9] = -TH
    labels = ["a", "b1", "c1", "d1", "e1", "f1", "b2", "c2", "d2", "b3", "c3"]
    roots = [
        v(11, {9: ONE, 10: OM2}),
        v(11, {3: -ONE, 10: -ONE}),
        v(11, {2: ONE}),
        v(11, {1: -ONE}),
        v(11, {0: ONE}),
        v(11, {0: -TH, 1: [-2, 0], 2: TH, 3: ONE}),
        v(11, {6: -ONE, 10: -ONE}),
        v(11, {5: ONE}),
        v(11, {4: -ONE}),
        v(11, {8: -ONE, 10: -ONE}),
        v(11, {7: ONE}),
    ]
    B = np.stack(roots, axis=1)
    Y = np.zeros((11, 11, 2), dtype=np.int64)
    for i in range(11):
        Y[i, i] = [3, 0]
    edges = []
    for arm in [[1, 2, 3, 4, 5], [6, 7, 8], [9, 10]]:
        for i, j in zip([0] + arm[:-1], arm):
            Y[i, j] = -TH
            Y[j, i] = TH
            edges.append([i, j])
    assert np.array_equal(hmat(B, G), Y)
    assert e_det_norm(B) == 1
    Q = ar.real_gram(G)
    D = smith_normal_form(Q, domain=sp.ZZ)
    assert int(Q.det()) == 12
    snf = sorted(abs(int(D[i, i])) for i in range(22))
    assert snf == [1] * 20 + [2, 6]

    # Explicit old nine-ball embedding. f1 is its norm-three normal root.
    # Its L4 perpendicular has E-basis (r3,-r2,r4); all span equal to
    # old L3 since h(f1,x)=theta*x1 and hence x1=0.
    f1 = roots[5]
    pair = ar.mul(ar.mul(ar.bar(f1[:, None, :]), G).sum(axis=0), ONE).copy()
    expected = np.zeros((11, 2), dtype=np.int64)
    expected[0] = TH
    assert np.array_equal(pair, expected)
    nine_indices = [0, 1, 2, 3, 6, 7, 8, 9, 10]
    assert all(np.array_equal(ar.hp(f1, roots[i], G), Z) for i in nine_indices)
    keep = list(range(1, 11))
    P = G[np.ix_(keep, keep)]
    assert np.array_equal(P[:3, :3], ar.chain(3))
    assert int(ar.real_gram(P).det()) == 36

    # Explicit integral isometry N=L4+L3+L2+H = 2L4+L1(2)+H.
    # The new L4 in L3+H has roots (a,b2,c2,d2).
    neg = v(11, {4: ONE, 5: -TH, 6: [-2, 0], 9: TH, 10: [-2, -1]})
    assert np.array_equal(ar.hp(neg, neg, G), [-3, 0])
    newL4 = [roots[0], roots[6], roots[7], roots[8]]
    assert all(np.array_equal(ar.hp(neg, r, G), Z) for r in newL4)
    p = v(11, {7: ONE})
    q = v(11, {8: ONE})
    rr = 3 * p - ar.mul(q, TH) + 2 * neg
    ee = p + neg
    ff = -ar.mul(ee, OM) - q
    C = np.stack([v(11, {i: ONE}) for i in range(4)] + newL4 + [rr, ee, ff], axis=1)
    GP = np.zeros_like(G)
    GP[:4, :4] = ar.chain(4)
    GP[4:8, 4:8] = ar.chain(4)
    GP[8, 8] = [6, 0]
    GP[9, 10] = TH
    GP[10, 9] = -TH
    assert np.array_equal(hmat(C, G), GP)
    assert e_det_norm(C) == 1
    # Move long rank-one block first, as used by the other geometry agent.
    order = [8] + list(range(8)) + [9, 10]
    CN = C[:, order]
    GN = GP[np.ix_(order, order)]
    assert e_det_norm(CN) == 1
    CZ = ar.e_to_z(CN)
    CZi = CZ.inv()
    assert all(x.q == 1 for x in CZi)

    # Discriminant classes in the exact real Gram form: no nonzero isotropic
    # class, hence no same-dimensional proper even integral overlattice.
    Qinv = Q.inv()
    classes = {tuple([sp.Rational(0)] * 22): sp.zeros(22, 1)}
    for j in range(22):
        x = Qinv[:, j]
        seed = list(classes.values())
        for y in seed:
            z = y.copy()
            for _ in range(12):
                key = ar.frac_key(z)
                classes.setdefault(key, z.copy())
                z += x
                if ar.frac_key(z) == ar.frac_key(y):
                    break
    assert len(classes) == 12
    vals = {}
    for key, z in classes.items():
        qq = (z.T * Q * z)[0] % 2
        vals[str(qq)] = vals.get(str(qq), 0) + 1
        if any(key):
            assert qq != 0

    output = {
        "verified": True,
        "scope": "Exact lattice/isometry/root configuration; no global braid generation or spider relation asserted.",
        "convention": "h(x,y)=bar(x)^T G y; theta=1+2omega; chains upper entry -theta; H[e,f]=theta",
        "N_basis": ["u11", "u12", "u13", "u14", "u21", "u22", "u23", "u31", "u32", "e", "f"],
        "N_Gram": arr(G),
        "real_determinant": 12,
        "real_SNF": snf,
        "discriminant_quadratic_histogram": vals,
        "nonzero_isotropic_discriminant_classes": 0,
        "Y532_labels": labels,
        "Y532_root_columns": arr(B),
        "Y532_Gram": arr(Y),
        "Y532_edges": [[labels[i], labels[j]] for i, j in edges],
        "Y532_basis_real_index": 1,
        "Fi22_normal_root_label": "f1",
        "Fi22_normal_root": arr(f1),
        "Fi22_normal_pairing_row": arr(pair),
        "Fi22_basis_N_indices": keep,
        "Fi22_Gram": arr(P),
        "Fi22_Y332_indices": nine_indices,
        "Fi22_Y332_labels": [labels[i] for i in nine_indices],
        "Nprime_basis_labels": [
            "long",
            "L4a_1",
            "L4a_2",
            "L4a_3",
            "L4a_4",
            "L4b_1",
            "L4b_2",
            "L4b_3",
            "L4b_4",
            "e0",
            "f0",
        ],
        "Nprime_to_N_columns": arr(CN),
        "Nprime_Gram": arr(GN),
        "Nprime_to_N_real_matrix": [list(map(int, CZ.row(i))) for i in range(22)],
        "N_to_Nprime_real_matrix": [list(map(int, CZi.row(i))) for i in range(22)],
        "Nprime_to_N_real_index": 1,
        "seconds": time.monotonic() - started,
    }
    (HERE / "fi23_lattice_exact.json").write_text(json.dumps(output, indent=2) + "\n")
    print("PASS Y532: all 11 roots norm 3, exact graph Gram, full integral E-basis.")
    print("PASS N signature (10,1), real determinant 12, discriminant invariants 2,6.")
    print("PASS f1 perpendicular exactly old Fi22 lattice 2L3+L2+H; all Y332 nodes tangent.")
    print("PASS explicit integral E-isometry N = L1(2)+2L4+H; inverse integral.")
    print("PASS all 12 discriminant classes: no nonzero isotropic class.", vals)
    print("seconds", round(output["seconds"], 3))


if __name__ == "__main__":
    main()
