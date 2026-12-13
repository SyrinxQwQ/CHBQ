#!/usr/bin/env python3
"""Exact lattice certificate for the Eisenstein 11-Ball with normal L2.

Certifies the actual Allcock embedding, Y552 roots, old Fi23 and Fi22
perpendiculars, arithmetic discriminant action, and marked arm swap.
This is not by itself a presentation theorem for an orbifold group.
"""

from pathlib import Path
import sys, json, itertools, time
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "nine_b/lattice"))
import lattice_basics as ar

ONE = np.array([1, 0], dtype=np.int64)
OM = np.array([0, 1], dtype=np.int64)
OM2 = np.array([-1, -1], dtype=np.int64)
TH = np.array([1, 2], dtype=np.int64)


def vec(entries):
    r = np.zeros((12, 2), dtype=np.int64)
    for k, x in entries.items():
        r[k] = x
    return r


def gram(B, G):
    return ar.mm(ar.mm(ar.bar(B).transpose(1, 0, 2), G), B)


def arr(A):
    return np.asarray(A).tolist()


def main():
    start = time.monotonic()
    G = np.zeros((12, 12, 2), dtype=np.int64)
    G[:4, :4] = ar.chain(4)
    G[4:8, 4:8] = ar.chain(4)
    G[8:10, 8:10] = ar.chain(2)
    G[10, 11] = TH
    G[11, 10] = -TH
    labels = ["a", "b1", "c1", "d1", "e1", "f1", "b2", "c2", "d2", "e2", "f2", "b3", "c3"]
    roots = [vec({10: ONE, 11: OM2})]
    for o in [0, 4]:
        roots.extend(
            [
                vec({o + 3: -ONE, 11: -ONE}),
                vec({o + 2: ONE}),
                vec({o + 1: -ONE}),
                vec({o: ONE}),
                vec({o: -TH, o + 1: [-2, 0], o + 2: TH, o + 3: ONE}),
            ]
        )
    roots.extend([vec({9: -ONE, 11: -ONE}), vec({8: ONE})])
    B = np.stack(roots, axis=1)
    Y = np.zeros((13, 13, 2), dtype=np.int64)
    for i in range(13):
        Y[i, i] = [3, 0]
    edges = []
    for arm in [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12]]:
        for i, j in zip([0] + arm[:-1], arm):
            Y[i, j] = -TH
            Y[j, i] = TH
            edges.append([i, j])
    assert np.array_equal(gram(B, G), Y)
    # Remove f2 to get a literal integral E-basis of the rank-twelve lattice.
    basis_indices = [i for i in range(13) if i != 10]
    C = B[:, basis_indices]
    assert abs(int(ar.e_to_z(C).det())) == 1
    dep = np.zeros((13, 2), dtype=np.int64)
    for i, z in {
        1: ONE,
        2: -TH,
        3: [-2, 0],
        4: TH,
        5: ONE,
        6: -ONE,
        7: TH,
        8: [2, 0],
        9: -TH,
        10: -ONE,
    }.items():
        dep[i] = z
    assert not ar.mul(B, dep[None, :, :]).sum(axis=1).any()
    assert ar.e_to_z(B).rank() == 24
    Q = ar.real_gram(G)
    D = smith_normal_form(Q, domain=sp.ZZ)
    snf = sorted(abs(int(D[i, i])) for i in range(24))
    assert int(Q.det()) == 4 and snf == [1] * 22 + [2, 2]
    # All positive chain pivots, followed by a split Hermitian H.
    assert all(
        ar.real_gram(ar.chain(k))[:j, :j].det() > 0 for k in [2, 4] for j in range(1, 2 * k + 1)
    )

    f1, f2 = roots[5], roots[10]
    rows = []
    for f, o in [(f1, 0), (f2, 4)]:
        row = ar.mul(ar.bar(f[:, None, :]), G).sum(axis=0)
        expected = np.zeros((12, 2), dtype=np.int64)
        expected[o] = TH
        assert np.array_equal(row, expected)
        rows.append(row)
    parent_keep = [i for i in range(12) if i != 4]
    parent_G = G[np.ix_(parent_keep, parent_keep)]
    oldlatpath = ROOT / "ten_b/lattice/fi23_lattice_exact.json"
    oldlat = json.loads(oldlatpath.read_text())
    assert np.array_equal(parent_G, np.array(oldlat["N_Gram"], dtype=np.int64))
    parent_labels = ["a", "b1", "c1", "d1", "e1", "f1", "b2", "c2", "d2", "b3", "c3"]
    assert np.array_equal(
        B[:, [labels.index(t) for t in parent_labels]][parent_keep],
        np.array(oldlat["Y532_root_columns"], dtype=np.int64),
    )
    pair_keep = [i for i in range(12) if i not in [0, 4]]
    pair_G = G[np.ix_(pair_keep, pair_keep)]
    assert int(ar.real_gram(pair_G).det()) == 36

    oldpath = ROOT / "ten_c/roots/incidence_slice.json"
    old = json.loads(oldpath.read_text())
    oldA = np.array(old["N_to_Allcock_columns"], dtype=np.int64).transpose(1, 0, 2)
    points = old["projective_points_and_line_covectors"]
    normals = []
    for pt in [[0, 0, 1], [0, 1, 0], [1, 0, 0]]:
        z = np.zeros((14, 2), dtype=np.int64)
        z[1 + points.index(pt)] = TH
        normals.append(z)
    new_first = []
    for i in range(2):
        u = ar.mul(
            -normals[i] - 2 * oldA[:, 3 * i] + ar.mul(oldA[:, 3 * i + 1], TH) + oldA[:, 3 * i + 2],
            -TH,
        )
        assert not np.any(u % 3)
        new_first.append(u // 3)
    A = np.stack(
        [
            new_first[0],
            oldA[:, 0],
            oldA[:, 1],
            oldA[:, 2],
            new_first[1],
            oldA[:, 3],
            oldA[:, 4],
            oldA[:, 5],
            oldA[:, 7],
            oldA[:, 8],
            oldA[:, 9],
            oldA[:, 10],
        ],
        axis=1,
    )
    B3 = 2 * oldA[:, 6] - ar.mul(oldA[:, 7], TH) - oldA[:, 8]
    alpha = ar.mul(B3 + normals[2], -TH)
    assert not np.any(alpha % 3)
    alpha = alpha // 3
    M = np.stack([normals[2], alpha], axis=1)
    AG = np.zeros((14, 14, 2), dtype=np.int64)
    AG[:, :, 0] = np.diag([-1] + [1] * 13)
    assert np.array_equal(gram(A, AG), G)
    assert np.array_equal(gram(M, AG), ar.chain(2))
    assert not ar.mm(ar.mm(ar.bar(M).transpose(1, 0, 2), AG), A).any()
    assert np.array_equal(ar.mul(A, f1[None, :, :]).sum(axis=1), normals[0])
    assert np.array_equal(ar.mul(A, f2[None, :, :]).sum(axis=1), normals[1])
    complete = np.concatenate([M, A], axis=1)
    assert abs(int(ar.e_to_z(complete).det())) == 4 * 3**7

    # Use the independently saved integral Allcock basis for saturation.
    pjpath = ROOT / "ten_b/lattice/fi23_pair_primitivity.json"
    pj = json.loads(pjpath.read_text())
    AZ = sp.Matrix(pj["Allcock_basis_real_columns"])
    AZi = AZ.inv()
    primitive = {}
    for name, V in [
        ("M", M),
        ("N", A),
        (
            "M_plus_f1",
            np.concatenate([M, ar.mul(A, f1[None, :, :]).sum(axis=1)[:, None, :]], axis=1),
        ),
        ("M_plus_f1_f2", np.concatenate([M, np.stack(normals[:2], axis=1)], axis=1)),
    ]:
        co = AZi * ar.e_to_z(V)
        assert all(x.q == 1 for x in co)
        S = smith_normal_form(co, domain=sp.ZZ)
        entries = [abs(int(S[i, i])) for i in range(co.cols)]
        assert entries == [1] * co.cols
        primitive[name] = entries

    # The actual coordinate swap is an ambient code automorphism, not only
    # a formal symmetry of the chosen Gram diagram.
    ambient_perm = [0]
    for a, b, c in points:
        p = [a, c, b]
        q = next(x for x in p if x)
        p = [(x * q) % 3 for x in p]
        ambient_perm.append(1 + points.index(p))
    P = np.zeros((14, 14), dtype=np.int64)
    for i, j in enumerate(ambient_perm):
        P[j, i] = 1
    codegen = np.array(
        [[1] + [int(sum(x * y for x, y in zip(p, l)) % 3 == 0) for p in points] for l in points]
    )
    codeset = {tuple(r) for r in codegen}
    assert all(tuple(r) in codeset for r in codegen @ P.T)
    swap = [4, 5, 6, 7, 0, 1, 2, 3, 8, 9, 10, 11]
    assert np.array_equal(np.einsum("ij,jkl->ikl", P, A), A[:, swap])
    assert np.array_equal(np.einsum("ij,jkl->ikl", P, M), M)
    labelswap = {s: s.replace("1", "X").replace("2", "1").replace("X", "2") for s in labels}
    assert all(
        np.array_equal(r[swap], roots[labels.index(labelswap[t])]) for t, r in zip(labels, roots)
    )

    # D(N) and its E-linear isometries: all three are induced by scalars.
    Qi = Q.inv()
    zero = tuple([sp.Rational(0)] * 24)
    classes = {zero: sp.zeros(24, 1)}
    for i in range(24):
        x = Qi[:, i]
        for y in list(classes.values()):
            z = y.copy()
            for _ in range(4):
                classes.setdefault(ar.frac_key(z), z.copy())
                z += x
                if ar.frac_key(z) == ar.frac_key(y):
                    break
    keys = sorted(classes)
    X = [sp.Matrix(k) for k in keys]
    idx = {k: i for i, k in enumerate(keys)}
    assert len(X) == 4
    zidx = idx[zero]
    nz = [i for i in range(4) if i != zidx]
    qs = [(x.T * Q * x)[0] % 2 for x in X]
    assert all(qs[i] == 1 for i in nz)
    add = [[idx[ar.frac_key(x + y)] for y in X] for x in X]
    O = sp.diag(*([sp.Matrix([[0, -1], [1, -1]])] * 12))
    omega = tuple(idx[ar.frac_key(O * x)] for x in X)
    aut = []
    for p in itertools.permutations(nz):
        a = list(range(4))
        for i, j in zip(nz, p):
            a[i] = j
        assert all(a[add[i][j]] == add[a[i]][a[j]] for i in range(4) for j in range(4))
        aut.append(tuple(a))
    commute = lambda a, b: all(a[b[i]] == b[a[i]] for i in range(4))
    eaut = {p for p in aut if commute(p, omega)}
    scalars = []
    for sign, k in itertools.product([1, -1], range(3)):
        p = tuple(idx[ar.frac_key(sign * O**k * x)] for x in X)
        scalars.append({"sign": sign, "omega_power": k, "permutation": p})
    assert len(eaut) == 3 and eaut == {tuple(z["permutation"]) for z in scalars}

    out = {
        "verified": True,
        "scope": "Exact arithmetic and marked roots; geometric based relations and global group need separate proof.",
        "N_description": "2L4 + L2 + H; Eisenstein signature (11,1)",
        "M_description": "L2; marked normal (nu3,(B3+nu3)/theta)",
        "N_basis": ["u11", "u12", "u13", "u14", "u21", "u22", "u23", "u24", "u31", "u32", "e", "f"],
        "N_Gram": arr(G),
        "real_determinant": 4,
        "real_SNF": snf,
        "Y552_labels": labels,
        "Y552_root_columns": arr(B),
        "Y552_Gram": arr(Y),
        "Y552_edges": [[labels[i], labels[j]] for i, j in edges],
        "Y552_integral_basis_indices": basis_indices,
        "Y552_integral_basis_real_index": 1,
        "Y552_unique_E_dependence": arr(dep),
        "old_Fi23_parent_normal": "f2=nu2",
        "old_Fi23_keep_indices": parent_keep,
        "old_Fi23_labels": parent_labels,
        "old_Fi22_pair_keep_indices": pair_keep,
        "physical_normal_pairing_rows": [arr(x) for x in rows],
        "N_to_Allcock_columns": arr(A),
        "M_to_Allcock_columns": arr(M),
        "M_plus_N_index_in_Allcock": 4,
        "primitive_real_Smith": primitive,
        "actual_arm_swap_N_coordinates": swap,
        "actual_arm_swap_ambient_coordinates": ambient_perm,
        "actual_arm_swap_root_labels": labelswap,
        "actual_arm_swap_fixes_M_pointwise": True,
        "discriminant_representatives": [[str(z) for z in x] for x in X],
        "discriminant_addition_table": add,
        "discriminant_quadratic_values": [str(z) for z in qs],
        "discriminant_omega_permutation": omega,
        "discriminant_E_linear_automorphism_order": 3,
        "scalar_actions": scalars,
        "projective_arithmetic_conclusion": "U(N)_disc/{+I,-I} is full PU(N); scalar mu6 image on D(N) has order3.",
        "seconds": time.monotonic() - start,
    }
    (HERE / "fi24_lattice_exact.json").write_text(json.dumps(out, indent=2) + "\n")
    print("PASS actual primitive M=L2, N=2L4+L2+H; signature (11,1); real determinant4.")
    print("PASS all13 Y552 roots; deletingf2 gives integralbasis; exactoneErelation.")
    print(
        "PASS f2perpendicular andalloldFi23 rootsagree literally; commonf1f2perpendicular oldFi22."
    )
    print("PASS ambientcode arm-swap fixesMpointwise and swapsf1f2/e1e2.")
    print("PASS D(N)=C2^2, q=1 onnz; E-linearautC3 allscalars; ±1kernel.")
    print("seconds", round(out["seconds"], 3))


if __name__ == "__main__":
    main()
