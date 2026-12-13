#!/usr/bin/env python3
"""Integral native cubic/relative gluing selects the actual grid frame110.

This uses no finite group values. The old cubic orthogonal degeneration
and the complete native relative vector construct N; a literal integral
isometry then identifies it with the fixed physical three-normal parent.
"""

from pathlib import Path
from itertools import product
import json, time
import numpy as np
import sympy as sp
import lattice_exact as a
from baby_4l1_q222_lattice import old_model, efromz
from grid_parent_marking_audit import frac
from segre_thirteen_line_frame import kernel3

HERE = Path(__file__).resolve().parent


def einv(M):
    return efromz(a.ez(M).inv())


def hp(u, v, G):
    return a.mm(a.mm(a.bar(u[:, None, :]).transpose(1, 0, 2), G), v[:, None, :])[0, 0]


def integral(M):
    return all(sp.Rational(x).q == 1 for x in M.flat)


def rational_array(M):
    return [[[str(v) for v in pair] for pair in row] for row in M]


def main():
    start = time.time()
    native = json.loads((HERE.parent / "geometry/kondo_relative_actions.json").read_text())
    grid = json.loads((HERE.parent / "geometry/kondo_grid_interface.json").read_text())
    audit = json.loads((HERE / "grid_parent_marking_audit.json").read_text())
    G = np.array(native["native_Gram"], dtype=object)
    J = np.array(native["relative_alternating_form"], dtype=np.int64)
    radical = np.array(native["radical_basis"], dtype=np.int64)
    u = np.array([0, 2, 0, 0, 1, 0, 2, 2, 1, 0], dtype=np.int64)
    uv = np.stack([u, np.zeros(10, dtype=np.int64)], axis=-1)
    assert a.real_gram(G).det() == 9
    classes = []
    for coeff in [(1, 0), (0, 1), (1, 1), (1, 2)]:
        v = np.array(coeff) @ radical % 3
        w = np.stack([v, np.zeros(10, dtype=np.int64)], axis=-1)
        norm = hp(w, w, G)
        assert norm[1] == 0 and norm[0] % 3 == 0
        classes.append(
            {
                "radical_coefficients": list(coeff),
                "norm": int(norm[0]),
                "norm_div3_mod3": int(norm[0] // 3) % 3,
                "vector": w,
            }
        )
    suitable = [c for c in classes if c["norm_div3_mod3"] == 2]
    assert len(suitable) == 1
    w = suitable[0]["vector"]
    h = hp(uv, w, G)
    assert all(int(v) % 3 == 0 for v in h)
    row = u @ J % 3
    j = int(np.flatnonzero(row)[0])
    coefficient = int(sum(h) // 3) * int(row[j]) % 3
    x = a.vec(10, {j: np.array([coefficient, 0], dtype=object)})
    t = w + a.mul(x, a.TH)
    z = a.mul(h, -a.TH) / sp.Integer(3) + hp(uv, x, G)
    assert integral(z) and all(int(v) % 3 == 0 for v in z)
    # Cubic L=(K+Er)+E(w+r)/theta in the evident rational K+Er space.
    G0 = np.zeros((11, 11, 2), dtype=object)
    G0[:10, :10] = G
    G0[10, 10] = [3, 0]
    BL = a.identity(11)
    wr = np.concatenate([w, np.array([[1, 0]], dtype=object)], axis=0)
    BL[:, 10] = a.mul(wr, -a.TH) / sp.Integer(3)
    GL = a.gram(BL, G0)
    assert integral(GL) and a.real_gram(GL).det() == 3
    uL = np.concatenate([uv, np.array([[0, 0]], dtype=object)], axis=0)
    hrow = a.mm(a.bar(uL[:, None, :]).transpose(1, 0, 2), GL)[0]
    quotient = a.mul(hrow, -a.TH) / sp.Integer(3)
    assert integral(quotient)
    functional = np.array(quotient[:, 0] + quotient[:, 1], dtype=np.int64) % 3
    pivot = int(np.flatnonzero(functional)[0])
    functional = functional * int(functional[pivot]) % 3
    BN = a.identity(11)
    BN[pivot, pivot] = a.TH
    for k in range(11):
        if k != pivot:
            BN[pivot, k] = [-int(functional[k]), 0]
    GN = a.gram(BN, GL)
    assert integral(GN) and a.real_gram(GN).det() == 27
    assert all(int(v) % 3 == 0 for v in a.mm(hrow[None, :, :], BN).flat)
    total = a.mm(BL, BN)
    actual_glue = np.concatenate([t, np.array([[1, 0]], dtype=object)], axis=0)
    actual_glue = a.mul(actual_glue, -a.TH) / sp.Integer(3)
    assert integral(a.mm(einv(total), actual_glue[:, None, :]))
    # D(N) has exactly three norm(-1) lines: these intrinsically give
    # the unordered three parent-normal axes, up to sign and permutation.
    QN = a.mul(GN, -a.TH) / sp.Integer(3)
    assert integral(QN)
    JN = np.array(QN[:, :, 0] + QN[:, :, 1], dtype=np.int64) % 3
    radN = kernel3(JN)
    assert radN.shape == (3, 11)
    qcounts = {0: 0, 1: 0, 2: 0}
    axis = []
    for c in product(range(3), repeat=3):
        v = np.array(c) @ radN % 3
        ve = np.stack([v, np.zeros(11, dtype=np.int64)], axis=-1)
        norm = hp(ve, ve, GN)
        assert norm[1] == 0 and norm[0] % 3 == 0
        q = int(norm[0] // 3) % 3
        qcounts[q] += 1
        if q == 2 and next(z for z in c if z) == 1:
            axis.append(list(c))
    assert qcounts == {0: 9, 1: 12, 2: 6} and len(axis) == 3
    assert int(sp.Matrix(axis).det()) % 3
    for i in range(3):
        for j in range(i):
            v = (np.array(axis[i]) + np.array(axis[j])) @ radN % 3
            ve = np.stack([v, np.zeros(11, dtype=np.int64)], axis=-1)
            assert int(hp(ve, ve, GN)[0] // 3) % 3 == 1
    # Map the distinguished origin gluing into each of the eight fixed P markings.
    B = a.vec(10, {2: a.ONE, 3: -a.TH, 4: -2 * a.ONE})
    C = a.vec(10, {5: a.ONE, 6: -a.TH, 7: -2 * a.ONE})
    D = np.stack([a.identity(10)[:, 0], a.identity(10)[:, 1], B, C], axis=1)
    Dz = a.ez(a.mul(D, -a.TH) / sp.Integer(3))
    lookup = {
        frac(sum((Dz[:, 2 * k] * v[k] for k in range(4)), sp.zeros(20, 1))): v
        for v in product(range(3), repeat=4)
    }
    anti = sp.Matrix(audit["Q222_to_physical_anti_glue_matrix"])
    records = []
    selected = []
    for rec in grid["all_unit_compatible_markings"]:
        L = sp.Matrix(rec["native_to_fixed_P_rational_Z_matrix"])
        v = L * a.ez(a.mul(t[:, None, :], -a.TH) / sp.Integer(3))[:, 0]
        cl = sp.Matrix(lookup[frac(v)])
        physical = [int(z) % 3 for z in anti * cl]
        isorigin = physical[1] != 0 and all(physical[k] == 0 for k in [0, 2, 3])
        records.append(
            {
                "bits": rec["exclusive_neighbour_bits"],
                "origin_glue_class_in_fixed_DP": list(map(int, cl)),
                "origin_glue_physical_coefficients": physical,
                "is_fixed_origin_d1_axis": isorigin,
            }
        )
        if isorigin:
            selected.append((rec, L, physical[1]))
    assert len(selected) == 1 and selected[0][0]["exclusive_neighbour_bits"] == [1, 1, 0]
    rec, L, sign = selected[0]
    ag, _, _, _, M, P, pg = old_model()
    S = a.mm(P, efromz(L))
    toold = np.concatenate([S, sign * M[:, 1:2]], axis=1)
    image = a.mm(toold, total)
    assert integral(image) and np.array_equal(a.gram(image, ag), GN)
    keep = [1, 2, 3, 5, 6, 7, 9, 10, 11, 12, 13]
    Ncan = a.identity(14)[:, keep]
    iso = image[keep]
    assert np.array_equal(a.mm(Ncan, iso), image)
    assert abs(a.ez(iso).det()) == 1
    # Explicitly identifies the whole parent N and its ordinary origin,
    # rather than merely showing that a discriminant line is isotropic.
    origin_N = a.mm(einv(total), a.identity(11)[:, 10:11])
    assert integral(origin_N)
    assert np.array_equal(a.mm(image, origin_N), sign * M[:, 1:2])
    # A genuine path to the opposite complete relative vector is a
    # useful independent check: the selected physical frame changes
    # only by an allowed signed permutation, fixing the origin axis.
    sign_word = [-5, -14, -6, -9, 4, 24, 28, 4, 4]
    g = a.identity(10)
    for letter in sign_word:
        R = np.array(
            native["node_actions"][abs(letter) - 1]["native_integral_matrix"], dtype=object
        )
        g = a.mm(R if letter > 0 else a.power(R, 2), g)
    gu = a.mm(g, uv[:, None, :])[:, 0]
    assert integral(a.mul(gu + uv, -a.TH) / sp.Integer(3))
    g0 = a.identity(11)
    g0[:10, :10] = g
    assert integral(a.mm(a.mm(einv(total), g0), total))
    Tp = L * a.ez(g) * L.inv()
    Dp = sp.Matrix.hstack(*(sp.Matrix(lookup[frac(Tp * Dz[:, 2 * k])]) for k in range(4)))
    physical = (anti * Dp * anti.inv()).applyfunc(lambda z: int(z.p) * pow(int(z.q), -1, 3) % 3)
    physical = np.array(physical, dtype=int)
    assert np.all(np.count_nonzero(physical, axis=0) == 1) and np.all(
        np.count_nonzero(physical, axis=1) == 1
    )
    assert np.array_equal(physical[:, 1], np.array([0, 1, 0, 0]))
    out = {
        "verified": True,
        "finite_group_values_used": False,
        "native_relative_vector": u.tolist(),
        "native_discriminant_lines": [
            {k: v for k, v in c.items() if k != "vector"} for c in classes
        ],
        "cubic_glue_radical_coefficients": suitable[0]["radical_coefficients"],
        "cubic_glue_vector_w": a.arr(w),
        "w_norm": int(hp(w, w, G)[0]),
        "h_u_w": a.arr(h),
        "correction_x": a.arr(x),
        "corrected_t": a.arr(t),
        "cubic_basis_in_K_plus_origin_rational_strings": rational_array(BL),
        "cubic_Gram": a.arr(GL),
        "parent_N_basis_in_cubic": a.arr(BN),
        "parent_N_Gram": a.arr(GN),
        "parent_N_real_determinant": 27,
        "parent_N_discriminant_quadratic_value_counts": qcounts,
        "parent_N_three_negative_norm_lines": axis,
        "parent_normal_antiglue_unique_up_to_signed_permutation": True,
        "eight_origin_glue_images": records,
        "selected_bits": [1, 1, 0],
        "native_parent_N_to_fixed_parent_N_unimodular_isometry": a.arr(iso),
        "ordinary_origin_in_native_N": a.arr(origin_N[:, 0]),
        "ordinary_origin_image": "d1=-L8 with the stored vector sign",
        "opposite_vector_path_signed_one_based_nodes": sign_word,
        "opposite_vector_path_physical_discriminant_action": physical.tolist(),
        "scope": "The canonical integral K3/cubic specialization and complete native relative Smith class construct the actual parent N. Its literal integral extension fixes the fourth normal and determines the remaining normal anti-gluing up to genuine signed permutations.",
        "seconds": time.time() - start,
    }
    (HERE / "native_full_frame_selector.json").write_text(json.dumps(out, indent=2) + "\n")
    print("PASS native cubic plus full-relative N gluing selects unique actual frame110.")
    print("PASS whole parent N maps integrally and unimodularly to fixed3L3+H, origin to d1.")
    print(
        "PASS D(N) has exactly three negative-norm lines, so remaining normal ambiguity is monomial."
    )
    print("seconds", out["seconds"])


if __name__ == "__main__":
    main()
