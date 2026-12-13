#!/usr/bin/env python3
"""The exact canonical thirteen-line frame for the marked Segre limit.

This gives the lattice and unique negative period line of the chart. It
does not identify a native pencil's ambient anti-gluing or its based path.
"""

from pathlib import Path
from itertools import product
import json, time
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form
import lattice_exact as a
from baby_4l1_q222_lattice import old_model, efromz

HERE = Path(__file__).resolve().parent


def kernel3(M):
    M = np.asarray(M, dtype=np.int64).copy() % 3
    k = 0
    piv = []
    for j in range(M.shape[1]):
        nz = np.flatnonzero(M[k:, j])
        if not len(nz):
            continue
        p = k + int(nz[0])
        M[[k, p]] = M[[p, k]]
        M[k] = M[k] * M[k, j] % 3
        c = M[:, j].copy()
        c[k] = 0
        M = (M - c[:, None] * M[k][None, :]) % 3
        piv.append(j)
        k += 1
        if k == M.shape[0]:
            break
    free = [j for j in range(M.shape[1]) if j not in piv]
    B = np.zeros((len(free), M.shape[1]), dtype=np.int64)
    for i, j in enumerate(free):
        B[i, j] = 1
        for r, c in enumerate(piv):
            B[i, c] = -M[r, j] % 3
    return B


def main():
    started = time.time()
    data = json.loads((HERE / "baby_4l1_q222_lattice.json").read_text())
    T = np.array(data["old_3L4_H_to_point_line_E_columns"], dtype=object)
    Ti = efromz(a.ez(T).inv())
    ag, _, _, _, M, P, pg = old_model()
    standard = np.stack(
        [
            a.vec(
                14, {0: a.ONE, **{i + 1: a.ONE for i in range(13) if (i + j) % 13 in {0, 1, 3, 9}}}
            )
            for j in range(13)
        ],
        axis=1,
    )
    L = a.mm(Ti, standard)
    assert all(sp.Rational(x).q == 1 for x in L.flat)
    assert np.array_equal(a.gram(L, ag), a.mul(a.identity(13), [3, 0]))
    delta_standard = a.vec(14, {0: [4, 0], **{i + 1: a.ONE for i in range(13)}})
    delta = a.mm(Ti, delta_standard[:, None, :])
    assert all(sp.Rational(x).q == 1 for x in delta.flat)
    assert np.array_equal(a.gram(delta, ag), np.array([[[-3, 0]]], dtype=object))
    assert not a.mm(a.mm(a.bar(delta).transpose(1, 0, 2), ag), L).any()
    smith = smith_normal_form(a.ez(L), domain=sp.ZZ)
    ds = [abs(int(smith[i, i])) for i in range(26)]
    assert ds == [1] * 20 + [3] * 6
    sd = smith_normal_form(a.ez(delta), domain=sp.ZZ)
    assert [abs(int(sd[i, i])) for i in range(2)] == [1, 1]
    # Every discriminant coordinate is theta torsion; enumerate its exact
    # self-orthogonal ternary code in the original integral ambient basis.
    Q = a.ez(a.mul(L, -a.TH) / sp.Integer(3))[:, ::2]
    numer = np.array(3 * Q, dtype=np.int64)
    code = kernel3(numer)
    assert code.shape == (6, 13) and not (code @ code.T % 3).any()
    words = np.array(list(product(range(3), repeat=6)), dtype=np.int64) @ code % 3
    weights = np.count_nonzero(words, axis=1)
    counts = {str(w): int(np.sum(weights == w)) for w in sorted(set(map(int, weights)))}
    assert counts == {"0": 1, "6": 156, "9": 494, "12": 78}
    assert all(all(x.q == 1 for x in Q * sp.Matrix(v)) for v in code)
    normals = [4, 8, 6, 10]
    ordinary = [j for j in range(13) if j not in normals]
    assert ordinary == [0, 1, 2, 3, 5, 7, 9, 11, 12]
    shortened = words[np.all(words[:, normals] == 0, axis=1)][:, ordinary]
    assert len(shortened) == 9
    sw = np.count_nonzero(shortened, axis=1)
    assert {int(w): int(np.sum(sw == w)) for w in set(sw)} == {0: 1, 6: 6, 9: 2}
    out = {
        "verified": True,
        "scope": "Canonical marked period chart only; a native source must separately have the same full ambient anti-gluing and a common geometric access.",
        "normal_lines": ["L4", "L8", "L6", "L10"],
        "ordinary_lines": [f"L{j}" for j in ordinary],
        "all_line_columns_in_old_ambient": a.arr(L),
        "unique_negative_line_standard_coordinates": a.arr(delta_standard),
        "primitive_negative_vector_old_ambient": a.arr(delta[:, 0]),
        "negative_vector_norm": -3,
        "thirteen_line_frame_real_Smith": ds,
        "frame_saturation_index": 3**6,
        "saturated_positive_lattice_real_determinant": 3,
        "ternary_glue_code_basis": code.tolist(),
        "ternary_glue_code_dimension": 6,
        "ternary_glue_code_weight_enumerator": counts,
        "complete_positive_root_system": "13L1",
        "root_completeness_reason": "Every nontrivial glue class has support at least6 and therefore Hermitian norm at least6; an integral zero class has norm3 only on one axis.",
        "four_normal_shortened_code_dimension": 2,
        "four_normal_shortened_code_weight_enumerator": {"0": 1, "6": 6, "9": 2},
        "four_normal_shortened_code_words": shortened.tolist(),
        "seconds": time.time() - started,
    }
    (HERE / "segre_thirteen_line_frame.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        "PASS canonical Segre frame: thirteen orthogonal roots, primitive negative vector norm-3."
    )
    print("PASS saturation index3^6, determinant3, exact ternary[13,6,6] code; no further roots.")
    print("seconds", out["seconds"])


if __name__ == "__main__":
    main()
