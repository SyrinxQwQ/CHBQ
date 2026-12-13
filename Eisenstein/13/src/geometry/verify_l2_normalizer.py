#!/usr/bin/env python3
"""Exact full L2 normalizer and scalar-kernel arithmetic interface.

The based full-twist lift is an inherited geometric B3-chart datum;
this script verifies its arithmetic endpoint and the complete lattice
unitary group, so no unexamined outer arithmetic coset remains.
"""

from collections import deque
from itertools import product
from pathlib import Path
import json
import numpy as np
import sympy as sp
from verify_embeddings import prepare_thirteen, ar, apply
from exact_geometry_helpers import hp, rational

HERE = Path(__file__).resolve().parent


def key(v):
    return tuple(map(int, v.flat))


def reflection(r, g):
    row = ar.mul(ar.bar(r[:, None, :]), g).sum(axis=0)
    t = ar.identity(len(g)) + ar.mul(
        ar.mul(r[:, None, :], row[None, :, :]), ar.OM - ar.ONE
    ) / sp.Integer(3)
    assert all(sp.Rational(x).q == 1 for x in t.flat)
    assert np.array_equal(ar.gram(t, g), g)
    assert np.array_equal(ar.power(t, 3), ar.identity(len(g)))
    return t


def main():
    g = ar.chain(2)
    q = ar.real_gram(g)
    bounds = [int(sp.floor(sp.sqrt(2 * x))) for x in q.inv().diagonal()]
    roots = []
    for point in product(*(range(-b, b + 1) for b in bounds)):
        z = sp.Matrix(point)
        if (z.T * q * z)[0] == 2:
            roots.append(np.array(point, dtype=object).reshape(2, 2))
    assert len(roots) == 24
    full = {}
    for r in roots:
        for s in roots:
            if np.array_equal(hp(r, s, g), -ar.TH):
                mat = np.stack([r, s], axis=1)
                assert np.array_equal(ar.gram(mat, g), g)
                assert ar.ez(mat).det() == 1
                full[key(mat)] = mat
    assert len(full) == 72
    axes = ar.identity(2)
    gens = [reflection(axes[:, j], g) for j in range(2)]
    queue = deque([(ar.identity(2), ())])
    rootgroup = {key(ar.identity(2)): (ar.identity(2), ())}
    while queue:
        mat, word = queue.popleft()
        for j, gen in enumerate(gens, 1):
            nxt = ar.mm(mat, gen)
            nk = key(nxt)
            if nk not in rootgroup:
                pair = (nxt, word + (j,))
                rootgroup[nk] = pair
                queue.append(pair)
    assert len(rootgroup) == 24
    cosets = {}
    for unit in [ar.ONE, ar.OM, ar.OM2]:
        for mat, word in rootgroup.values():
            nxt = ar.mul(mat, unit)
            assert key(nxt) not in cosets
            cosets[key(nxt)] = {"scalar": list(map(int, unit)), "root_word": list(word)}
    assert set(cosets) == set(full)
    disc_kernel = {
        k for k, mat in full.items() if all(x.q == 1 for x in (ar.ez(mat) - sp.eye(4)) * q.inv())
    }
    assert disc_kernel == set(rootgroup)
    fulltwist = ar.power(ar.mm(*gens), 3)
    assert np.array_equal(fulltwist, -ar.identity(2))
    d = prepare_thirteen()
    roots13, ag = d["roots"], d["gram"]
    w = np.stack([roots13["f1"], -roots13["e1"]], axis=1)
    assert np.array_equal(ar.gram(w, ag), g)
    rm, rn = [reflection(w[:, j], ag) for j in range(2)]
    z = ar.power(ar.mm(rm, rn), 3)
    # All N columns are literal coordinate vectors: two complete L4 blocks,
    # followed by the last two first-block coordinates and the H plane.
    nkeep = list(range(4, 12)) + [2, 3, 12, 13]
    n = ar.identity(14)[:, nkeep]
    assert not ar.mm(ar.mm(ar.bar(w).transpose(1, 0, 2), ag), n).any()
    complete = np.concatenate([w, n], axis=1)
    assert abs(ar.ez(complete).det()) == 4
    assert np.array_equal(apply(z, w[:, 0]), -w[:, 0])
    assert np.array_equal(apply(z, w[:, 1]), -w[:, 1])
    assert np.array_equal(ar.mm(z, n), n)
    kappa = -z
    assert np.array_equal(ar.mm(kappa, w), w)
    assert np.array_equal(ar.mm(kappa, n), -n)
    # Bind the complete saved Y552 / Y442 eleven-ball source, including its
    # based points.  No re-marking or change of root unit is being inferred.
    fi24_input = HERE / "normal_l2_inputs/cross_pair_input.json"
    source = json.loads(fi24_input.read_text())
    assert np.array_equal(ar.gram(n, ag), np.array(source["N_Gram"], dtype=object))
    dictionary = {
        "a": "a",
        "b1": "b2",
        "c1": "c2",
        "d1": "d2",
        "e1": "e2",
        "f1": "f2",
        "b2": "b3",
        "c2": "c3",
        "d2": "d3",
        "e2": "e3",
        "f2": "f3",
        "b3": "b1",
        "c3": "c1",
    }
    source_roots = np.array(source["root_columns"], dtype=object)
    for j, name in enumerate(source["root_labels"]):
        assert np.array_equal(apply(n, source_roots[:, j]), roots13[dictionary[name]])
    wi = ar.ez(ar.gram(w, ag)).inv()

    def project_w(point):
        out = point.copy()
        for k in range(2):
            hh = np.array([hp(w[:, j], point[:, k], ag) for j in range(2)], dtype=object)
            co = np.array(list(wi * sp.Matrix(list(hh.flat))), dtype=object).reshape(2, 2)
            out[:, k] -= ar.mul(w, co[None, :, :]).sum(axis=1)
        return out

    assert np.array_equal(project_w(d["tau"]), apply(n, rational(source["tau11_unperturbed"])))
    assert np.array_equal(project_w(d["base"]), apply(n, rational(source["basepoint"])))
    # The proposed mixed and primitive four-orthogonal prototypes.
    from sympy.matrices.normalforms import smith_normal_form

    frames = {
        "mixed_W_f2": [roots13["f1"], -roots13["e1"], roots13["f2"]],
        "orthogonal_four": [roots13[f"f{i}"] for i in (1, 2, 3)] + [roots13["a"]],
    }
    primitive = {}
    for name, vv in frames.items():
        mat = np.stack(vv, axis=1)
        smith = smith_normal_form(ar.ez(mat), domain=sp.ZZ)
        diagonal = [abs(int(smith[j, j])) for j in range(smith.cols)]
        assert diagonal == [1] * smith.cols
        primitive[name] = diagonal
    out = {
        "verified": True,
        "scope": "Complete U(L2) arithmetic, normal reflection group, and endpoint of the inherited B3 full twist; it does not infer a based lift from matrix equality.",
        "L2_real_root_bound": bounds,
        "L2_root_vectors": len(roots),
        "L2_full_unitary_order": len(full),
        "L2_root_group_order": len(rootgroup),
        "U_L2_equals_disjoint_mu3_times_G4": True,
        "discriminant_kernel_equals_G4": True,
        "full_twist_word": "(m1 m2)^3",
        "full_twist_matrix": ar.arr(fulltwist),
        "normal_basis_in_Allcock": ["f1", "-e1"],
        "N_coordinate_indices": nkeep,
        "N_Y552_root_dictionary": dictionary,
        "saved_Fi24_source_Gram_and_all_13_root_vectors_match_literally": True,
        "saved_Fi24_tau_equals_projected_thirteen_tau_literally": True,
        "saved_Fi24_base_equals_projected_thirteen_base_literally": True,
        "W_plus_N_real_index": 4,
        "ambient_z_W": ar.arr(z),
        "pointwise_W_scalar_kernel_kappa": ar.arr(kappa),
        "kappa_equals_minus_global_scalar_times_z_W": True,
        "primitive_frames": primitive,
        "all_U_L2_scalar_word_decompositions": list(cosets.values()),
    }
    (HERE / "l2_normalizer.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        "PASS: U(L2)=mu3*G4, orders72=3*24; full pointwise scalar kernel is actual normal full-twist endpoint."
    )
    print("PASS: primitive mixed L2+L1 and four orthogonal prototype frames.")


if __name__ == "__main__":
    main()
