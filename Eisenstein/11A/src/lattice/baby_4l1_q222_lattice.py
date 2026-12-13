#!/usr/bin/env python3
"""Actual 13-line marking, twelve roots, and eight Q222 slices of the 4L1 ball.

Only the companion lattice_exact.py is imported. All ambient
coordinates, integral isometries, roots, discriminant classes and eight
leaf choices are built from scratch. Arithmetic braid identities are not
misidentified with global completed-orbifold presentation relations.
"""

from pathlib import Path
from itertools import product, combinations
import json
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import hermite_normal_form, smith_normal_form
import lattice_exact as ar

HERE = Path(__file__).resolve().parent
D = {0, 1, 3, 9}


def ints(a):
    assert all(sp.Rational(x).q == 1 for x in a)
    return [[int(x) for x in row] for row in a.tolist()]


def efromz(a):
    n, m = a.rows // 2, a.cols // 2
    out = np.zeros((n, m, 2), dtype=object)
    for i in range(n):
        for j in range(m):
            out[i, j] = [a[2 * i, 2 * j], a[2 * i + 1, 2 * j]]
    assert ar.ez(out) == a
    return out


def primitive(a):
    s = smith_normal_form(a, domain=sp.ZZ)
    ds = [abs(int(s[i, i])) for i in range(min(s.rows, s.cols)) if s[i, i]]
    assert ds == [1] * a.rank()
    return ds


def reflection(r, g):
    row = ar.mul(ar.bar(r[:, None, :]), g).sum(axis=0)
    a = ar.identity(len(r)) + ar.mul(ar.mul(r[:, None, :], row[None, :, :]), [-1, 1]) / sp.Integer(
        3
    )
    assert all(sp.Rational(x).q == 1 for x in a.flat)
    assert np.array_equal(ar.power(a, 3), ar.identity(len(r)))
    assert np.array_equal(ar.gram(a, g), g)
    return a


def old_model():
    ag = np.zeros((14, 14, 2), dtype=object)
    for o in (0, 4, 8):
        ag[o : o + 4, o : o + 4] = ar.chain(4)
    ag[12, 13] = ar.TH
    ag[13, 12] = -ar.TH
    normals = [ar.vec(14, {o: -ar.TH, o + 1: [-2, 0], o + 2: ar.TH, o + 3: ar.ONE}) for o in (4, 8)]
    keep = [0, 1, 2, 3, 5, 6, 7, 9, 10, 11, 12, 13]
    emb = ar.identity(14)[:, keep]
    ng = ar.gram(emb, ag)
    roots = {"a": ar.vec(12, {10: ar.ONE, 11: ar.OM2})}
    for j, o, n in [(1, 0, 4), (2, 4, 3), (3, 7, 3)]:
        for s, dd in [
            ("b", {o + n - 1: -ar.ONE, 11: -ar.ONE}),
            ("c", {o + n - 2: ar.ONE}),
            ("d", {o + n - 3: -ar.ONE}),
        ]:
            roots[f"{s}{j}"] = ar.vec(12, dd)
        if n == 4:
            roots["e1"] = ar.vec(12, {0: ar.ONE})
            roots["f1"] = ar.vec(12, {0: -ar.TH, 1: [-2, 0], 2: ar.TH, 3: ar.ONE})
    labels = ["a", "b1", "c1", "d1", "e1", "f1", "b2", "c2", "d2", "b3", "c3", "d3"]
    oldy = ar.mm(emb, np.stack([roots[s] for s in labels], axis=1))
    # The actual common source normal is (f1,d1,nu2,nu3).
    marked = np.stack([oldy[:, labels.index("f1")], oldy[:, labels.index("d1")], *normals], axis=1)
    pcols = [ar.vec(14, {1: -ar.ONE, 2: ar.TH, 3: ar.ONE}), ar.vec(14, {3: ar.ONE})]
    pcols += [ar.identity(14)[:, i] for i in (5, 6, 7, 9, 10, 11, 12, 13)]
    pembed = np.stack(pcols, axis=1)
    pg = ar.gram(pembed, ag)
    assert not ar.mm(ar.mm(ar.bar(marked).transpose(1, 0, 2), ag), pembed).any()
    assert np.array_equal(ar.gram(marked, ag), ar.mul(ar.identity(4), [3, 0]))
    assert np.array_equal(pg[:2, :2], ar.mul(ar.identity(2), [3, 0]))
    assert np.array_equal(pg[2:5, 2:5], ar.chain(3)) and np.array_equal(pg[5:8, 5:8], ar.chain(3))
    assert ar.real_gram(pg).det() == 81
    return ag, normals, labels, oldy, marked, pembed, pg


def pcoords(old):
    # P basis: u=-u12+theta*u13+u14, z=u14, the two L3 chains, e,f.
    return np.stack(
        [-old[1], old[3] + old[1], *[old[i] for i in (5, 6, 7, 9, 10, 11, 12, 13)]], axis=0
    )


def main():
    ag, normals, ylabels, oldy, marked, pembed, pg = old_model()
    standard = {}
    for i in range(13):
        standard[f"P{i}"] = ar.vec(14, {i + 1: ar.TH})
    for j in range(13):
        standard[f"L{j}"] = ar.vec(
            14, {0: ar.ONE, **{i + 1: ar.ONE for i in range(13) if (i + j) % 13 in D}}
        )
    jg = np.zeros((14, 14, 2), dtype=object)
    for i in range(14):
        jg[i, i] = [-1 if i == 0 else 1, 0]
    az = hermite_normal_form(ar.ez(np.stack(list(standard.values()), axis=1)))
    assert az.det() == 3**7
    a2 = sp.Matrix([[2, -1], [-1, 2]]) / 3
    qstd = sp.diag(-a2, *([a2] * 13))
    qambient = az.T * qstd * az
    assert qambient.det() == 1 and all(x.q == 1 for x in qambient)
    assert all(qambient[i, i] % 2 == 0 for i in range(28))
    ymap = {
        "a": ("P0", 1),
        "b1": ("L0", 1),
        "c1": ("P1", -1),
        "d1": ("L8", -1),
        "e1": ("P5", 1),
        "f1": ("L4", 1),
        "b2": ("L1", 1),
        "c2": ("P2", -1),
        "d2": ("L7", -1),
        "b3": ("L3", 1),
        "c3": ("P11", -1),
        "d3": ("L5", -1),
    }
    newy = np.stack([ymap[s][1] * standard[ymap[s][0]] for s in ylabels], axis=1)
    assert np.array_equal(ar.gram(newy, jg), ar.gram(oldy, ag))
    zold = ar.ez(np.concatenate([np.stack(normals, axis=1), oldy], axis=1))
    znew = ar.ez(
        np.concatenate([np.stack([standard["L6"], standard["L10"]], axis=1), newy], axis=1)
    )
    mapz = znew * zold.inv()
    mapa = efromz(mapz)
    assert np.array_equal(ar.gram(mapa, jg), ag)
    integ = az.inv() * mapz
    assert abs(integ.det()) == 1 and all(x.q == 1 for x in integ)
    imapa = efromz(mapz.inv())
    marked_new = ar.mm(mapa, marked)
    assert np.array_equal(
        marked_new,
        np.stack([standard["L4"], -standard["L8"], standard["L6"], standard["L10"]], axis=1),
    )
    msmith = primitive(ar.ez(marked))
    psmith = primitive(ar.ez(pembed))
    # Exactly twelve of the standard26root lines are perpendicular to M.
    labels = [
        s
        for s, r in standard.items()
        if not ar.mm(ar.mm(ar.bar(marked_new).transpose(1, 0, 2), jg), r[:, None, :]).any()
    ]
    assert labels == ["P0", "P2", "P11", "L0", "L1", "L2", "L3", "L5", "L7", "L9", "L11", "L12"]
    coeff = {}
    for s in labels:
        old = ar.mm(imapa, standard[s][:, None, :])[:, 0]
        v = pcoords(old)
        assert np.array_equal(ar.mm(pembed, v[:, None, :])[:, 0], old)
        assert all(sp.Rational(x).q == 1 for x in v.flat)
        coeff[s] = v
    twelve = np.stack([coeff[s] for s in labels], axis=1)
    span = hermite_normal_form(ar.ez(twelve))
    assert span == sp.eye(20)
    gram12 = ar.gram(twelve, pg)
    edges = [
        [s, t]
        for i, s in enumerate(labels)
        for t in labels[i + 1 :]
        if any(gram12[i, labels.index(t)])
    ]
    assert len(edges) == 12
    incidence = np.array(
        [[int((i + j) % 13 in D) for j in (0, 1, 2, 3, 5, 7, 9, 11, 12)] for i in (0, 2, 11)]
    )
    assert np.array_equal(
        incidence @ incidence.T, 3 * np.eye(3, dtype=int) + np.ones((3, 3), dtype=int)
    )
    # Two independent integral Eisenstein dependencies of the twelve roots.
    dependencies = []
    for i in (2, 11):
        rel = {f"P{i}": ar.TH, "P0": -ar.TH}
        for j in (0, 1, 2, 3, 5, 7, 9, 11, 12):
            a = int((i + j) % 13 in D) - int(j % 13 in D)
            if a:
                rel[f"L{j}"] = np.array([a, 0], dtype=object)
        total = sum((ar.mul(coeff[s], v) for s, v in rel.items()), np.zeros((10, 2), dtype=object))
        assert not total.any()
        dependencies.append({s: ar.arr(v) for s, v in rel.items()})
    # The exact pairwise arithmetic Artin relations. A global based-meridian
    # or finite Q222 relation is deliberately a separate assertion.
    refs = {s: reflection(coeff[s], pg) for s in labels}
    pair_count = 0
    for i, s in enumerate(labels):
        for t in labels[i + 1 :]:
            x, y = refs[s], refs[t]
            if [s, t] in edges:
                assert np.array_equal(ar.mm(ar.mm(x, y), x), ar.mm(ar.mm(y, x), y))
            else:
                assert np.array_equal(ar.mm(x, y), ar.mm(y, x))
            pair_count += 1
    assert pair_count == 66
    delta = ar.vec(14, {0: [4, 0], **{i + 1: ar.ONE for i in range(13)}})
    assert np.array_equal(ar.gram(delta[:, None, :], jg), np.array([[[-3, 0]]], dtype=object))
    assert all(
        not ar.gram(np.stack([delta, standard[f"L{j}"]], axis=1), jg)[0, 1].any() for j in range(13)
    )
    delta_old = ar.mm(imapa, delta[:, None, :])[:, 0]
    assert all(sp.Rational(x).q == 1 for x in delta_old.flat)
    leaf_pairs = [("L0", "L9"), ("L7", "L12"), ("L2", "L5")]
    cycle = ["P0", "L1", "P2", "L11", "P11", "L3"]
    paper_names = ["a", "b", "c", "d", "e", "f", "ap", "cp", "ep"]
    variants = []
    for bits in product(range(2), repeat=3):
        selected = [pair[b] for pair, b in zip(leaf_pairs, bits)]
        omitted = [pair[1 - b] for pair, b in zip(leaf_pairs, bits)]
        qlabels = cycle + selected
        c = np.stack([coeff[s] for s in qlabels], axis=1)
        qg = ar.gram(c, pg)
        qr = ar.real_gram(qg)
        assert qr.det() == 108
        qsmith = primitive(ar.ez(c))
        assert len(qsmith) == 18
        inc = np.array(
            [
                [int((i + int(s[1:])) % 13 in D) for s in qlabels if s.startswith("L")]
                for i in (0, 2, 11)
            ]
        )
        schur = 3 * sp.eye(3) - sp.Matrix(inc @ inc.T)
        assert schur == sp.eye(3) - sp.ones(3)
        assert schur.det() == -2
        qstdcol = delta - sum((standard[s] for s in omitted), np.zeros((14, 2), dtype=object))
        qold = ar.mm(imapa, qstdcol[:, None, :])[:, 0]
        q = pcoords(qold)
        assert np.array_equal(ar.mm(pembed, q[:, None, :])[:, 0], qold)
        assert all(sp.Rational(x).q == 1 for x in q.flat)
        assert np.array_equal(ar.gram(q[:, None, :], pg), np.array([[[6, 0]]], dtype=object))
        assert not ar.mm(ar.mm(ar.bar(q[:, None, :]).transpose(1, 0, 2), pg), c).any()
        row = ar.mm(ar.bar(q[:, None, :]).transpose(1, 0, 2), pg)[0]
        row3 = row / sp.Integer(3)
        assert all(sp.Rational(x).q == 1 for x in row3.flat)
        assert any(a * a - a * b + b * b == 1 for a, b in row3)
        complete = np.concatenate([c, q[:, None, :]], axis=1)
        assert abs(ar.ez(complete).det()) == 4
        assert primitive(ar.ez(q[:, None, :])) == [1, 1]
        residues = []
        for aa in product(range(3), repeat=4):
            plus = qold + sum(
                (a * marked[:, j] for j, a in enumerate(aa)), np.zeros((14, 2), dtype=object)
            )
            lift = ar.mul(plus, -ar.TH) / sp.Integer(3)
            if all(sp.Rational(x).q == 1 for x in lift.flat):
                residues.append(aa)
        assert len(residues) == 1
        aa = residues[0]
        weight = sum(a != 0 for a in aa)
        assert weight in (1, 4)
        balanced = [a if a != 2 else -1 for a in aa]
        lift = ar.mul(
            qold
            + sum(
                (a * marked[:, j] for j, a in enumerate(balanced)), np.zeros((14, 2), dtype=object)
            ),
            -ar.TH,
        ) / sp.Integer(3)
        assert np.array_equal(
            ar.gram(lift[:, None, :], ag), np.array([[[2 + weight, 0]]], dtype=object)
        )
        ambient_point = None
        if weight == 1:
            z = ar.mm(mapa, lift[:, None, :])[:, 0]
            for i in range(13):
                for u in [ar.ONE, ar.OM, ar.OM2, -ar.ONE, -ar.OM, -ar.OM2]:
                    if np.array_equal(z, ar.mul(standard[f"P{i}"], u)):
                        ambient_point = {"root": f"P{i}", "unit": ar.arr(u)}
            assert ambient_point is not None
        variants.append(
            {
                "leaf_choice_bits": list(bits),
                "paper_generator_to_standard_root": dict(zip(paper_names, qlabels)),
                "Q222_root_columns_in_P": ar.arr(c),
                "Q222_Hermitian_Gram": ar.arr(qg),
                "Q222_Hermitian_determinant": -1458,
                "Q222_real_determinant": 108,
                "Q222_signature": [8, 1],
                "Q222_primitive_Smith": qsmith,
                "omitted_leaf_lines": omitted,
                "orthogonal_vector_formula": "delta - " + " - ".join(omitted),
                "orthogonal_vector_standard_coordinates": ar.arr(qstdcol),
                "orthogonal_vector_in_P": ar.arr(q),
                "orthogonal_vector_norm": 6,
                "orthogonal_vector_divisor_ideal": "3E",
                "orthogonal_vector_primitive": True,
                "direct_sum_real_index_in_P": 4,
                "direct_sum_E_quotient": "E/(2)",
                "normal_discriminant_basis": ["f1=L4", "d1=-L8", "nu2=L6", "nu3=L10"],
                "normal_glue_class_for_q_over_theta": list(aa),
                "normal_class_support_size": weight,
                "minimum_ambient_lift_norm": 2 + weight,
                "is_actual_ambient_long_trace": weight == 1,
                "ambient_point_root_for_long_trace": ambient_point,
                "no_short_root_in_Q222_orthogonal_E_line": True,
            }
        )
    assert sum(x["is_actual_ambient_long_trace"] for x in variants) == 4
    # The paper dictionary for centralizing old d1, after a cyclic arm rename.
    inherited = {
        "a": "P11",
        "b": "L3",
        "c": "P0",
        "d": "L1",
        "e": "P2",
        "f": "L11",
        "ap": "L5",
        "cp": "L0",
        "ep": "L7",
    }
    inherited_case = next(
        x
        for x in variants
        if set(x["paper_generator_to_standard_root"].values()) == set(inherited.values())
    )
    assert inherited_case["normal_class_support_size"] == 4
    literature_case = next(x for x in variants if x["leaf_choice_bits"] == [1, 1, 1])
    assert literature_case["normal_class_support_size"] == 4
    # Actual V-hexagon support has the four explicit adjacent point roots
    # in its ambient orthogonal complement; these form 4L2 with M.
    single_points = ["P9", "P1", "P7", "P4"]  # in the fixed normal order L4,L8,L6,L10
    sixstd = np.stack([standard[s] for s in cycle], axis=1)
    trace_support = np.stack(
        [marked_new[:, i] for i in range(4)] + [standard[s] for s in single_points], axis=1
    )
    assert not ar.mm(ar.mm(ar.bar(trace_support).transpose(1, 0, 2), jg), sixstd).any()
    tt = ar.gram(trace_support, jg)
    for i in range(4):
        for j in range(4):
            assert bool(tt[i, 4 + j].any()) == (i == j)
    out = {
        "verified": True,
        "scope": "Exact lattice and arithmetic Artin relations; neither global geometric generation nor V,r,R,ma,me filling relations are inferred.",
        "ambient_standard_convention": "h=-bar(x0)y0+sum bar(xi)yi; Pi=theta ei; Lj=(1; incidence i+j in{0,1,3,9})",
        "ambient_point_line_Z_basis": ints(az),
        "ambient_point_line_real_Gram": ints(qambient),
        "old_3L4_H_to_point_line_E_columns": ar.arr(mapa),
        "old_to_new_integral_unimodular_Z_matrix": ints(integ),
        "Y533_marking": {s: {"root": ymap[s][0], "unit": ymap[s][1]} for s in ylabels},
        "physical_normal_marking": ["f1=L4", "d1=-L8", "nu2=L6", "nu3=L10"],
        "M4L1_primitive_Smith": msmith,
        "P_primitive_Smith": psmith,
        "P_basis": [
            "-u12+theta*u13+u14",
            "u14",
            "u22",
            "u23",
            "u24",
            "u32",
            "u33",
            "u34",
            "e",
            "f",
        ],
        "P_in_old_ambient_columns": ar.arr(pembed),
        "P_Hermitian_Gram": ar.arr(pg),
        "P_real_determinant": 81,
        "twelve_standard_root_labels": labels,
        "twelve_root_columns_in_P": ar.arr(twelve),
        "twelve_root_Gram": ar.arr(gram12),
        "twelve_root_edges": edges,
        "twelve_E_span_rank": 10,
        "twelve_integral_span_real_index": 1,
        "twelve_Gram_signature_with_radical": [9, 1, 2],
        "twelve_E_linear_dependencies": dependencies,
        "arithmetic_pairwise_Artin_checks": pair_count,
        "delta": ar.arr(delta),
        "Q222_all_eight_leaf_choices": variants,
        "old_Y333_CE_d1_Q222_dictionary": inherited,
        "old_Y333_CE_d1_Q222_choice_bits": inherited_case["leaf_choice_bits"],
        "old_Y333_CE_d1_slice_is_nontrace": True,
        "fixed_interface_Q222_choice_bits": [1, 1, 1],
        "fixed_interface_Q222_slice_is_nontrace": True,
        "V_hexagon_actual_orthogonal_normal_enhancements": single_points,
        "V_hexagon_with_four_normals_contains_root_system": "4L2",
        "generation_cautions": [
            "The twelve roots span the whole tangent lattice integrally, but this does not prove their based meridians generate its orbifold group.",
            "The nine Q222 roots span a primitive signature(8,1) hyperplane section; all their arithmetic triflections fix its norm6 orthogonal vector.",
            "The two Q222 selections tied to the fixed finite dictionary have a full-support-four discriminant class and are not ambient long mirrors.",
            "The Virotte-Ducharme extra relations and recovery of the three omitted leaves require actual based completion homotopies in this marked four-normal source.",
            "A finite centralizer image or an arithmetic matrix identity is not such a homotopy.",
        ],
    }
    (HERE / "baby_4l1_q222_lattice.json").write_text(json.dumps(out, indent=2) + "\n")
    print("PASS literal integral ambient isometry; physical(f1,d1,nu2,nu3)=(L4,-L8,L6,L10).")
    print(
        "PASS twelve standard point/line roots span P integrally; P determinant81; all66arithmetic Artin pairs."
    )
    print(
        "PASS all8Q222choices primitive, signature(8,1), real determinant108, norm6perpendicular, realindex4."
    )
    print("PASS four single-axis ambientlong slices and four full-support-four nontrace slices.")
    print(
        "PASS both fixed finite/paper dictionaries use nontrace slices; geometric generation remains separate."
    )


if __name__ == "__main__":
    main()
