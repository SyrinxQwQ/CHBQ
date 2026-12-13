#!/usr/bin/env python3
"""Actual integral two-DM-overlattice route for the native A and gB lines.

Each finite discriminant isometry used below is lifted to a literal
Eisenstein integral isometry of P. This certificate is arithmetic; the
period/Hurwitz family and affine parent comparison remain separate gates.
"""

from pathlib import Path
from itertools import product
from collections import deque
import json
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form
import lattice_exact as ar
from baby_4l1_dm_embedding import einverse, serialize

HERE = Path(__file__).resolve().parent


def main():
    raw = json.loads((HERE / "baby_4l1_dm_embedding.json").read_text())
    native = json.loads((HERE / "parent_collineation_glue.json").read_text())
    pg = np.array(raw["P_Gram"], dtype=object)
    dm = np.vectorize(sp.Rational, otypes=[object])(raw["DM_in_P_fractional_columns"])
    q = np.diag([1, 1, 2, 2])
    eye = ar.identity(10)
    B = ar.vec(10, {2: ar.ONE, 3: -ar.TH, 4: [-2, 0]})
    C = ar.vec(10, {5: ar.ONE, 6: -ar.TH, 7: [-2, 0]})
    numerator = np.stack([eye[:, 0], eye[:, 1], B, C], axis=1)
    disc = ar.mul(numerator, -ar.TH) / sp.Integer(3)
    dz = ar.ez(disc)

    def frac(v):
        return tuple(x - sp.floor(x) for x in v)

    classes = {
        frac(sum((dz[:, 2 * k] * v[k] for k in range(4)), sp.zeros(20, 1))): v
        for v in product(range(3), repeat=4)
    }

    def action(mat):
        rz = ar.ez(mat)
        return np.array([classes[frac(rz * dz[:, 2 * k])] for k in range(4)], dtype=int).T

    reflections = []
    for v0 in product(range(3), repeat=4):
        if not any(v0) or next(x for x in v0 if x) != 1:
            continue
        v = np.array(v0, dtype=int)
        qv = int(v @ q @ v) % 3
        if not qv:
            continue
        bal = np.array([x if x < 2 else -1 for x in v0], dtype=int)
        rr = sum((numerator[:, k] * int(bal[k]) for k in range(4)), np.zeros((10, 2), dtype=object))
        norm0 = int(ar.gram(rr[:, None, :], pg)[0, 0, 0])
        k = (norm0 // 3 - qv) // 3
        rr = rr + ar.mul(eye[:, 8] + k * ar.mul(eye[:, 9], ar.OM), ar.TH)
        nr = ar.gram(rr[:, None, :], pg)[0, 0]
        assert tuple(nr) == (3 * qv, 0)
        row = ar.mul(ar.bar(rr[:, None, :]), pg).sum(axis=0)
        assert all(sp.Rational(x, 3).q == 1 for x in row.flat)
        R = eye - ar.mul(rr[:, None, :], row[None, :, :]) * sp.Rational(2, int(nr[0]))
        assert all(sp.Rational(x).q == 1 for x in R.flat)
        assert np.array_equal(ar.mm(R, R), eye)
        assert np.array_equal(ar.gram(R, pg), pg)
        dR = (np.eye(4, dtype=int) - 2 * pow(qv, -1, 3) * np.outer(v, v @ q)) % 3
        assert np.array_equal(action(R), dR)
        reflections.append((v0, rr, R, dR))
    assert len(reflections) == 24
    ident = np.eye(4, dtype=int)
    key = lambda m: tuple(map(int, m.flatten()))
    words = {key(ident): ()}
    queue = deque([ident])
    while queue:
        mat = queue.popleft()
        for j, (_, _, _, dR) in enumerate(reflections):
            nxt = dR @ mat % 3
            kn = key(nxt)
            if kn not in words:
                words[kn] = words[key(mat)] + (j,)
                queue.append(nxt)
    assert len(words) == 1152
    standard = np.array(raw["DM_over_P_isotropic_plane_in_D_P"], dtype=int)
    la = np.array(native["parent_A_native_Kondo_line"], dtype=int)
    lb = np.array(native["g_transported_parent_B_Kondo_line"], dtype=int)
    lc = np.array(native["third_isotropic_lines_perpendicular_to_both"][0], dtype=int)
    assert int(la @ q @ lb) % 3 == 1
    assert all(int(x @ q @ lc) % 3 == 0 for x in (la, lb, lc))
    routes = []
    for label, line in [("A", la), ("gB", lb)]:
        target = np.stack([line, lc], axis=1)
        choices = [
            (len(word), word, np.array(k, dtype=int).reshape(4, 4))
            for k, word in words.items()
            if np.array_equal(np.array(k).reshape(4, 4) @ standard % 3, target)
        ]
        _, word, dO = min(choices, key=lambda z: (z[0], z[1]))
        O = eye.copy()
        for j in word:
            O = ar.mm(reflections[j][2], O)
        assert np.array_equal(action(O), dO)
        assert abs(ar.ez(O).det()) == 1
        L = ar.mm(O, dm)
        assert np.array_equal(ar.gram(L, pg), np.array(raw["DM_Gram"], dtype=object))
        inc = einverse(L)
        assert all(sp.Rational(x).q == 1 for x in inc.flat)
        sn = smith_normal_form(ar.ez(inc), domain=sp.ZZ)
        smith = sorted(abs(int(sn[k, k])) for k in range(20))
        assert smith == [1] * 18 + [3, 3]
        routes.append(
            {
                "parent": label,
                "native_Kondo_line": line.tolist(),
                "intermediate_Kondo_line": lc.tolist(),
                "isotropic_plane_basis": target.tolist(),
                "discriminant_lift_word_indices": list(word),
                "discriminant_lift_matrix": dO.tolist(),
                "integral_isometry_P": ar.arr(O),
                "DM_basis_in_P_rational": serialize(L),
                "P_in_DM_integral": ar.arr(inc),
                "real_inclusion_Smith": smith,
                "index": 9,
            }
        )
    out = {
        "verified": True,
        "scope": "Two explicit integral DM overlattices connecting the actual native A and gB Kondō lines through a third line. No period-family dictionary or full-source parent equality is inferred.",
        "P_basis": raw["P_basis"],
        "native_pair_polar_product": 1,
        "intermediate_line": lc.tolist(),
        "finite_orthogonal_group_order": len(words),
        "reflection_lifts": [
            {
                "class": list(v),
                "root": ar.arr(rr),
                "root_norm": int(ar.gram(rr[:, None, :], pg)[0, 0, 0]),
                "matrix_P": ar.arr(R),
                "matrix_discriminant": dR.tolist(),
            }
            for v, rr, R, dR in reflections
        ],
        "routes": routes,
    }
    (HERE / "native_dm_two_step.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        json.dumps(
            {
                "verified": True,
                "integral_reflection_lifts": 24,
                "orthogonal_image_order": 1152,
                "intermediate_line": lc.tolist(),
                "two_route_lengths": [len(x["discriminant_lift_word_indices"]) for x in routes],
                "two_DM_indices": [x["index"] for x in routes],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
