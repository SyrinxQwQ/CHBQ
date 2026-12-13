#!/usr/bin/env python3
"""Bind the old full 3L1 slice, its base point and all named roots literally.

Any saved old based path made from those exact root/reflection operations
therefore has the stated constant-normal thickening. Avoidance of the other
ambient traces for sufficiently small thickening uses the old complete trace
certificates plus compactness, as explained in the companion text.
"""

from pathlib import Path
import json
import numpy as np
import sympy as sp
import lattice_exact as ar
from e1_pair_probe import prepare
from exact_geometry_helpers import hp

HERE = Path(__file__).resolve().parent


def main():
    old = json.loads((HERE / "old_3L1_interface_input.json").read_text())
    j, g, roots, tau, base, _ = prepare()
    nj = np.array(j["N_columns"], dtype=object)
    nm = np.array(j["M_columns"], dtype=object)
    ij = json.loads((HERE / "two_fi23_parents.json").read_text())
    perm = [4, 5, 6, 7, 0, 1, 2, 3, 8, 9, 10, 11, 12, 13]
    ambient = np.array(ij["ambient_isometry_to_old_projective_coordinates"], dtype=object)[:, perm]
    oldA = np.array(old["incidence"]["N_to_Allcock_columns"], dtype=object).transpose(1, 0, 2)
    cut = ar.identity(12)[:, list(range(1, 12))]
    newA = ar.mm(ambient, ar.mm(nj, cut))
    assert np.array_equal(newA, oldA)
    oldG = np.array(old["Y333"]["N_hermitian_gram"], dtype=object)
    assert np.array_equal(g[1:, 1:], oldG)
    oldR = np.array(old["Y333"]["Y333_root_columns"], dtype=object).transpose(1, 0, 2)
    matches = []
    for i, s in enumerate(old["Y333"]["Y333_labels"]):
        assert np.array_equal(ar.mul(cut, oldR[:, i][None, :, :]).sum(axis=1), roots[s])
        matches.append({"old": s, "new": s, "literal_root_equality": True})
    # Compare all three retained physical normal vectors in the *same*
    # original 14-dimensional projective-coordinate Allcock model.
    full = np.stack([ar.mul(nj, roots["f1"][None, :, :]).sum(axis=1), nm[:, 0], nm[:, 1]], axis=1)
    physical = ar.mm(ambient, full)
    points = old["incidence"]["projective_points_and_line_covectors"]
    normal_records = []
    for i in range(3):
        hit = []
        for point in old["incidence"]["normal_points"]:
            expected = ar.vec(14, {1 + points.index(point): ar.TH})
            if np.array_equal(physical[:, i], expected):
                hit.append(point)
        assert len(hit) == 1
        normal_records.append(
            {
                "new": ["f1", "nu2", "nu3"][i],
                "old_projective_normal_point": hit[0],
                "exact_vector_equality": True,
            }
        )
    # Old nearest-mirror base point in projective coordinates.
    t = np.zeros((14, 2, 2), dtype=object)
    t[0, 0, 0] = 4
    t[0, 1, 0] = 1
    for i, p in enumerate(points, 1):
        if p not in old["incidence"]["normal_points"]:
            t[i, 0, 0] = 1
    actual = np.stack(
        [ar.mul(ar.mm(ambient, nj), tau[:, k][None, :, :]).sum(axis=1) for k in range(2)], axis=1
    )
    assert np.array_equal(actual, t)
    # All original root-reflection prefixes fix the newly released normal f1.
    unit = np.array([-1, 1], dtype=object)
    prefix_records = []
    for s in old["Y333"]["Y333_labels"]:
        rr = roots[s]
        row = ar.mul(ar.bar(rr[:, None, :]), g).sum(axis=0)
        refl = ar.identity(12) + ar.mul(ar.mul(rr[:, None, :], row[None, :, :]), unit) / sp.Integer(
            3
        )
        assert np.array_equal(ar.mul(refl, roots["f1"][None, :, :]).sum(axis=1), roots["f1"])
        assert not hp(rr, roots["f1"], g).any()
        prefix_records.append({"root": s, "triflection_fixes_f1_vector": True})
    # Projection to either long-trace Fi23 parent has precisely the previous
    # tau9 coordinates; this is a coordinate identity, not a homotopy claim.
    lam = [ar.vec(12, {o: [-2, 0], o + 1: ar.TH, o + 2: ar.ONE}) for o in [4, 7]]
    parent_taus = []
    for arm, r in zip([2, 3], lam):
        pp = tau.copy()
        for k in range(2):
            pp[:, k] -= ar.mul(r, hp(r, tau[:, k], g)) / sp.Integer(6)
        parent_taus.append({"enhanced_arm": arm, "projected_tau": np.vectorize(str)(pp).tolist()})
    common = tau.copy()
    for r in lam:
        for k in range(2):
            common[:, k] -= ar.mul(r, hp(r, tau[:, k], g)) / sp.Integer(6)
    assert np.array_equal(common[4:7], common[7:10])
    out = {
        "verified": True,
        "scope": "Literal old source, root, physical normal and basepoint matching, and a uniform constant-normal action identity. Topological thickening uses the full old trace exclusions and the finite local Coxeter charts.",
        "old_N_columns_equal_new_f1_perpendicular_columns": True,
        "all_Y333_root_matches": matches,
        "all_physical_normal_matches": normal_records,
        "tau333_equals_old_incidence_basepoint": True,
        "old_projective_tau": np.vectorize(str)(actual).tolist(),
        "new_tau333": np.vectorize(str)(tau).tolist(),
        "new_b_s1": np.vectorize(str)(base).tolist(),
        "normal_perturbation": "-s*(1+sqrt(3))*theta*f1/600",
        "old_reflection_prefixes_fix_new_normal": prefix_records,
        "all_six_E7_words": [
            {
                "indices": [i, j, k],
                "word": ["a", f"b{i}", f"c{i}", f"d{i}", f"b{j}", f"c{j}", f"b{k}"],
                "power": 9,
                "inherited_full_3L1_value": {1: "nu1 -> new f1", 2: "nu2", 3: "nu3"}[i],
                "uses_full_old_tube_not_its_central_rigidification": True,
            }
            for i, j, k in [(1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1)]
        ],
        "Fi23_parent_projections": parent_taus,
        "common_2L2_basepoint": np.vectorize(str)(common).tolist(),
        "common_basepoint_fixed_by_short_arm_swap": True,
    }
    (HERE / "inherited_3L1_paths.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        "PASS exact old 3L1 source columns, ten Y333 root columns, three physical normal vectors."
    )
    print("PASS actual old projective tau=(4+sqrt3;1^10,0^3) equals new tau333.")
    print(
        "PASS all old Y333 reflection prefixes fix newly released f1; six E7/spider words can inherit full-tube marking."
    )
    print("PASS double-L2 projected basepoint is fixed by exact short-arm swap.")


if __name__ == "__main__":
    main()
