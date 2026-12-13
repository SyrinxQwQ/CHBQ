#!/usr/bin/env python3
"""Explicit Golay12L1 stratum and its H return in the fixed marked 4L1 ball.

The optional discovery input contains a fixed positive basis, never a path
assertion.  This certificate constructs and checks a full ambient integral
Eisenstein isometry, fixing the ordered four physical normal vectors.
"""

from pathlib import Path
from itertools import product
import json
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form
import lattice_exact as a
from baby_4l1_low_skeleton_classification import golay, words3, shorten, rref3
from baby_4l1_dm_embedding import einverse
from baby_4l1_q222_lattice import old_model, efromz, pcoords, reflection

HERE = Path(__file__).resolve().parent
UNITS = [a.ONE, a.OM, a.OM2, -a.ONE, -a.OM, -a.OM2]


def decode(x):
    return np.vectorize(sp.Rational, otypes=[object])(x)


def encode(x):
    return np.vectorize(str, otypes=[str])(x).tolist()


def frac(x):
    return tuple(sp.Rational(v) - sp.floor(v) for v in x)


def mt(x):
    return np.array(x[..., 0] + x[..., 1], dtype=int) % 3


def code_basis(code, n):
    pivs = [next(i for i, x in enumerate(row) if x) for row in code]
    vs = []
    for row in code:
        v = np.zeros((n, 2), dtype=object)
        v[: code.shape[1], 0] = np.where(row == 2, -1, row)
        vs.append(a.mul(v, -a.TH) / sp.Integer(3))
    return np.stack(vs + [a.identity(n)[:, j] for j in range(n) if j not in pivs], axis=1)


def hp(x, y, g):
    return a.mm(a.mm(a.bar(x[:, None, :]).transpose(1, 0, 2), g), y[:, None, :])[0, 0]


def gf_inverse(m):
    return np.array(sp.Matrix(m.tolist()).inv_mod(3), dtype=int) % 3


def gf_reflect(v, q):
    n = int(v @ q @ v) % 3
    assert n
    return (np.eye(len(v), dtype=int) - 2 * n * np.outer(v, v @ q)) % 3


def factor_orthogonal(mat, q):
    cur = mat.copy()
    factors = []
    for i in range(len(cur)):
        x = cur[:, i]
        y = np.eye(len(cur), dtype=int)[:, i]
        if np.array_equal(x, y):
            continue
        d = (x - y) % 3
        if int(d @ q @ d) % 3:
            factors.append(d)
            cur = gf_reflect(d, q) @ cur % 3
        else:
            s = (x + y) % 3
            assert int(s @ q @ s) % 3
            factors.extend([s, y])
            cur = gf_reflect(y, q) @ gf_reflect(s, q) @ cur % 3
        assert np.array_equal(cur[:, : i + 1], np.eye(len(cur), dtype=int)[:, : i + 1])
    assert np.array_equal(cur, np.eye(len(cur), dtype=int))
    prod = np.eye(len(cur), dtype=int)
    for v in factors:
        prod = prod @ gf_reflect(v, q) % 3
    assert np.array_equal(prod, mat)
    return factors


def main():
    source = json.loads((HERE / "golay_isometry_input.json").read_text())
    rawG = np.zeros((10, 10, 2), dtype=object)
    for i in range(8):
        rawG[i, i] = [3, 0]
    rawG[8, 9] = a.TH
    rawG[9, 8] = -a.TH
    positive_standard = decode(source["standard_common_basis_in_raw_Golay"])
    ag, ns, yl, oy, M, P, pg = old_model()
    assert np.array_equal(a.gram(positive_standard, rawG), pg)
    old_golay_basis = code_basis(shorten(golay(), [0, 1, 2, 3]), 10)
    quotient = a.mm(einverse(old_golay_basis), positive_standard)
    assert all(sp.Rational(x).q == 1 for x in quotient.flat)
    assert abs(a.ez(quotient).det()) == 1

    # Match the four discriminant anti-isometries, rather than identifying
    # the two rank-10 Hermitian lattices without their ambient markings.
    nums = np.stack(
        [
            a.identity(10)[:, 0],
            a.identity(10)[:, 1],
            a.vec(10, {2: a.ONE, 3: -a.TH, 4: -2 * a.ONE}),
            a.vec(10, {5: a.ONE, 6: -a.TH, 7: -2 * a.ONE}),
        ],
        axis=1,
    )
    D = a.mul(nums, -a.TH) / sp.Integer(3)
    Dlist = {
        frac(a.ez(D) * sp.Matrix(sum(([int(t), 0] for t in v), []))): np.array(v, dtype=int)
        for v in product(range(3), repeat=4)
    }
    cg = []
    co = []
    code = golay()
    ws = np.array(words3(code), dtype=int)
    invpos = einverse(positive_standard)
    for i in range(4):
        unit = np.eye(4, dtype=int)[i]
        rows = ws[np.all(ws[:, :4] == unit, axis=1)]
        assert len(rows) == 9
        word = np.where(rows[0] == 2, -1, rows[0])
        tail = np.zeros((10, 2), dtype=object)
        tail[:8, 0] = word[4:]
        tail = a.mul(tail, -a.TH) / sp.Integer(3)
        pv = a.mm(invpos, tail[:, None, :])
        cg.append(Dlist[frac(a.ez(pv)[:, 0])])
        possible = []
        for d in product(range(3), repeat=4):
            dc = np.zeros((4, 1, 2), dtype=object)
            dc[:, 0, 0] = d
            v = a.mul(M[:, i], -a.TH) / sp.Integer(3) + a.mm(a.mm(P, D), dc)[:, 0]
            if all(sp.Rational(x).q == 1 for x in v.flat):
                possible.append(d)
        assert len(possible) == 1
        co.append(possible[0])
    cg = np.stack(cg, axis=1)
    co = np.array(co, dtype=int).T
    q = np.diag([1, 1, 2, 2])
    adjust = co @ gf_inverse(cg) % 3
    assert np.array_equal(adjust.T @ q @ adjust % 3, q % 3)
    factors = factor_orthogonal(adjust, q)
    lift = a.identity(10)
    lift_records = []
    for vf in factors:
        vr = np.where(vf == 2, -1, vf)
        v = sum((int(vr[j]) * nums[:, j] for j in range(4)), np.zeros((10, 2), dtype=object))
        weight = int(vr @ q @ vr)
        target = weight % 3
        if weight > target:
            assert weight - target == 3
            v += a.vec(10, {8: a.TH, 9: -a.mul(a.TH, a.OM2)})
        norm = 3 * target
        assert np.array_equal(hp(v, v, pg), np.array([norm, 0], dtype=object))
        row = a.mm(a.bar(v[:, None, :]).transpose(1, 0, 2), pg)[0]
        refl = a.identity(10) - 2 * a.mul(v[:, None, :], row[None, :, :]) / sp.Integer(norm)
        assert all(sp.Rational(x).q == 1 for x in refl.flat)
        assert np.array_equal(a.gram(refl, pg), pg)
        actual = []
        for j in range(4):
            actual.append(Dlist[frac(a.ez(a.mm(refl, D[:, j : j + 1]))[:, 0])])
        assert np.array_equal(np.array(actual).T, gf_reflect(vf, q))
        lift = a.mm(lift, refl)
        lift_records.append(
            {
                "residue": vf.tolist(),
                "norm": norm,
                "vector_in_P": a.arr(v),
                "matrix_in_P": a.arr(refl),
            }
        )

    # Full E-isometry: raw Golay coordinates consist of twelve orthogonal
    # roots followed by the hyperbolic pair.
    raw14 = np.zeros((14, 14, 2), dtype=object)
    for i in range(12):
        raw14[i, i] = [3, 0]
    raw14[12:, 12:] = rawG[8:, 8:]
    source_columns = a.identity(14)
    source_columns[4:, 4:] = positive_standard
    target_columns = np.concatenate([M, a.mm(P, lift)], axis=1)
    J = a.mm(target_columns, einverse(source_columns))
    assert np.array_equal(a.gram(J, ag), raw14)
    gb = code_basis(code, 14)
    JB = a.mm(J, gb)
    assert all(sp.Rational(x).q == 1 for x in JB.flat)
    assert abs(a.ez(JB).det()) == 1
    assert np.array_equal(J[:, :4], M)
    gram_gb = a.gram(gb, raw14)
    assert a.real_gram(gram_gb).det() == 1
    assert not a.mm(a.mm(a.bar(M).transpose(1, 0, 2), ag), J[:, 4:]).any()

    # The actual Golay H return, now expressed in the fixed common lattice.
    S = a.identity(14)
    S[12:, 12:] = np.array([[[0, 0], [-1, 0]], [[1, 0], [0, 0]]], dtype=object)
    SO = a.mm(a.mm(J, S), einverse(J))
    assert all(sp.Rational(x).q == 1 for x in SO.flat)
    assert np.array_equal(a.gram(SO, ag), ag)
    assert np.array_equal(a.power(SO, 4), a.identity(14))
    assert np.array_equal(a.mm(SO, M), M)
    SP = pcoords(a.mm(SO, P))
    assert np.array_equal(a.mm(P, SP), a.mm(SO, P))
    assert all(sp.Rational(x).q == 1 for x in SP.flat)
    assert np.array_equal(a.gram(SP, pg), pg)
    assert np.array_equal(a.power(SP, 4), a.identity(10))
    golay_roots = J[:, :12]
    assert np.array_equal(a.gram(golay_roots, ag), a.mul(a.identity(12), [3, 0]))
    sat_basis = a.mm(J, gb[:, :12])
    assert a.real_gram(a.gram(sat_basis, ag)).det() == 1
    assert np.array_equal(a.mm(SO, golay_roots), golay_roots)
    hcols = J[:, 12:]
    assert np.array_equal(a.mm(SO, hcols), a.mm(hcols, S[12:, 12:]))

    # The two already specified parent arithmetic embeddings.
    parent1 = a.identity(14)[:, [1, 2, 3, 5, 6, 7, 9, 10, 11, 12, 13]]
    local = {s: oy[:, yl.index(s)] for s in ("f1", "e1", "d1")}
    swap = a.identity(14)
    for name in ["f1", "e1", "d1", "f1", "e1", "f1"]:
        swap = a.mm(swap, reflection(local[name], ag))
    parent2 = a.mm(swap, parent1)
    assert np.array_equal(a.mm(swap, M[:, 0:1])[:, 0], a.mul(M[:, 1], a.OM2))
    # Third interface: the actual point-line collineation g used for the
    # current common-target calibration.  It is distinct from the A3 swap.
    pointdata = json.loads((HERE / "baby_4l1_q222_lattice.json").read_text())
    lineperm = [0, 3, 7, 1, 8, 12, 6, 2, 4, 9, 10, 11, 5]
    incidence = {0, 1, 3, 9}
    pointperm = []
    for i in range(13):
        im = {lineperm[j] for j in range(13) if (i + j) % 13 in incidence}
        hits = [k for k in range(13) if {j for j in range(13) if (k + j) % 13 in incidence} == im]
        assert len(hits) == 1
        pointperm.append(hits[0])
    cgmatrix = a.identity(14) * 0
    cgmatrix[0, 0] = a.ONE
    for i, j in enumerate(pointperm):
        cgmatrix[j + 1, i + 1] = a.ONE
    cmap = np.array(pointdata["old_3L4_H_to_point_line_E_columns"], dtype=object)
    actualg = a.mm(a.mm(einverse(cmap), cgmatrix), cmap)
    assert all(sp.Rational(x).q == 1 for x in actualg.flat)
    assert np.array_equal(a.gram(actualg, ag), ag)
    assert np.array_equal(a.mm(actualg, M[:, 0:1])[:, 0], -M[:, 1])
    assert np.array_equal(a.mm(actualg, M[:, 2:]), M[:, 2:])
    parent3 = a.mm(actualg, parent1)
    parent_reports = []
    for label, kind, emb, normal_indices in [
        ("parent1", "native_A", parent1, [0, 2, 3]),
        ("parent2", "old_lambda_transport_of_A", parent2, [1, 2, 3]),
        ("parent3", "actual_g_transport_of_A", parent3, [1, 2, 3]),
    ]:
        z = a.ez(emb)
        acted = a.ez(a.mm(SO, emb))
        coeff = z.gauss_jordan_solve(acted)[0]
        assert z * coeff == acted and all(x.q == 1 for x in coeff)
        se = efromz(coeff)
        assert np.array_equal(a.power(se, 4), a.identity(11))
        ng = a.gram(emb, ag)
        assert np.array_equal(a.gram(se, ng), ng)
        longs = [a.vec(11, {j: a.ONE, j + 1: -a.TH, j + 2: -2 * a.ONE}) for j in (0, 3, 6)]
        t = a.mul(sum(longs, np.zeros((11, 2), dtype=object)), -a.TH) / sp.Integer(3)
        told = a.mm(emb, t[:, None, :])
        tgolay = a.mm(einverse(J), told)[:, 0]
        assert all(not tgolay[j].any() for j in normal_indices)
        theta_t = a.mul(tgolay, a.TH)
        assert all(sp.Rational(x).q == 1 for x in theta_t.flat)
        keep = [j for j in range(12) if j not in normal_indices]
        newrow = mt(theta_t[keep])
        base = shorten(code, normal_indices)
        ext = rref3(np.vstack([base, newrow]))
        assert ext.shape == (4, 9)
        ww = words3(ext)
        enumerator = {str(k): sum(sum(x != 0 for x in v) == k for v in ww) for k in (0, 3, 6, 9)}
        assert enumerator == {"0": 1, "3": 6, "6": 66, "9": 8}
        triples = sorted(
            {
                tuple(keep[j] for j, x in enumerate(v) if x)
                for v in ww
                if sum(x != 0 for x in v) == 3
            }
        )
        assert len(triples) == 3 and len(set().union(*map(set, triples))) == 9
        parent_reports.append(
            {
                "name": label,
                "native_parent_kind": kind,
                "physical_normal_indices": normal_indices,
                "embedding_in_old_ambient": a.arr(emb),
                "S_H_in_parent_basis": a.arr(se),
                "native_cubic_glue_in_Golay_raw": encode(tgolay),
                "native_cubic_positive_code": ext.tolist(),
                "code_weight_enumerator": enumerator,
                "three_L3_root_blocks_in_Golay_indices": triples,
                "native_cubic_positive_root_type": "3L3, saturated by a further root-free index3 glue",
                "finite_parent_value": "UNASSIGNED: requires actual based cubic return, not just this arithmetic matrix.",
            }
        )
    out = {
        "verified": True,
        "scope": "Exact marked ambient and parent arithmetic interfaces. No finite completed-group value is inferred from a triflection matrix.",
        "Golay_code": code.tolist(),
        "raw_Golay_Gram": a.arr(raw14),
        "Golay_ambient_basis": encode(gb),
        "Golay_positive_standard_basis_in_raw_common_coordinates": encode(positive_standard),
        "Golay_to_old_ambient": encode(J),
        "integral_ambient_isometry_columns": a.arr(JB),
        "ordered_four_normal_dictionary": ["f1", "d1", "nu2", "nu3"],
        "Golay_twelve_root_columns_in_old_ambient": a.arr(golay_roots),
        "Golay_H_columns_in_old_ambient": a.arr(hcols),
        "discriminant_anti_isometry_Golay": cg.tolist(),
        "discriminant_anti_isometry_old": co.tolist(),
        "discriminant_adjustment": adjust.tolist(),
        "discriminant_adjustment_reflections": lift_records,
        "S_H_in_old_ambient": a.arr(SO),
        "S_H_in_common_P": a.arr(SP),
        "both_native_parents": parent_reports,
        "parent_interface_dictionary": {
            "parent1": "native_A",
            "parent2": "old_lambda_transport_of_A",
            "parent3": "actual_g_transport_of_A",
        },
        "actual_g_in_old_ambient": a.arr(actualg),
        "not_claimed": [
            "based lift of S_H",
            "finite values of S_H in either parent",
            "equality of the two actual parent restrictions",
        ],
    }
    (HERE / "golay_marked_isometry.json").write_text(json.dumps(out, indent=2) + "\n")
    print("PASS actual Golay12L1 + H embedding with all four prescribed normal vectors fixed.")
    print("PASS determinant-one integral ambient isometry after explicit discriminant matching.")
    print("PASS S_H exact order4 in old ambient, commonP, and both actual parent bases.")
    print(
        "PASS native A, lambda-parent, and g-parent positive root systems are3L3; complete ternary weight enumerators."
    )


if __name__ == "__main__":
    main()
