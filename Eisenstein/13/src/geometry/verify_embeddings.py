#!/usr/bin/env python3
"""Literal integral embeddings of the three saved twelve-ball sources.

All new thirteen-ball vectors use the symmetric basis of 3L4+H.  This
certificate concerns vectors, phases and base points, not descent.
"""

from pathlib import Path
import importlib.util, json, sys
from itertools import permutations
import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
OLD = HERE / "parent_geometry"
sys.path.insert(0, str(OLD / "inputs"))
spec = importlib.util.spec_from_file_location(
    "old_twelve_parent_embeddings", OLD / "verify_embeddings.py"
)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
ar = old.ar
from exact_geometry_helpers import hp, qhp, rational


def apply(mat, vector):
    if vector.ndim == 2:
        return ar.mul(mat, vector[None, :, :]).sum(axis=1)
    return np.stack([apply(mat, vector[:, k]) for k in range(2)], axis=1)


def eisenstein_inverse(mat):
    real = ar.ez(mat).inv()
    out = np.array(
        [
            [[real[2 * i, 2 * j], real[2 * i + 1, 2 * j]] for j in range(len(mat))]
            for i in range(len(mat))
        ],
        dtype=object,
    )
    assert ar.ez(out) == real
    return out


def permutation_matrix(perm):
    """perm[j] is the new arm occupied by old arm j+1."""
    mat = ar.identity(14)
    mat[:12, :12] = 0
    for old_arm, new_arm in enumerate(perm):
        for k in range(4):
            mat[4 * (new_arm - 1) + k, 4 * old_arm + k] = ar.ONE
    return mat


def prepare_thirteen():
    source = old.prepare_twelve()
    gram = source["ag"]
    roots = {"a": ar.vec(14, {12: ar.ONE, 13: ar.OM2})}
    for arm in (1, 2, 3):
        off = 4 * (arm - 1)
        roots.update(
            {
                f"b{arm}": ar.vec(14, {off + 3: -ar.ONE, 13: -ar.ONE}),
                f"c{arm}": ar.vec(14, {off + 2: ar.ONE}),
                f"d{arm}": ar.vec(14, {off + 1: -ar.ONE}),
                f"e{arm}": ar.vec(14, {off: ar.ONE}),
                f"f{arm}": ar.vec(
                    14, {off: -ar.TH, off + 1: [-2, 0], off + 2: ar.TH, off + 3: ar.ONE}
                ),
            }
        )
    b3 = ar.identity(14)
    b3[8:12, 8:12] = eisenstein_inverse(source["u"])
    parent_perms = {1: (2, 3, 1), 2: (3, 1, 2), 3: (1, 2, 3)}
    parents = {i: ar.mm(permutation_matrix(perm), b3) for i, perm in parent_perms.items()}
    tau = apply(b3, source["tau"])
    base = tau.copy()
    for k in range(2):
        base[:, k] -= ar.mul(sum(roots[f"f{i}"] for i in (1, 2, 3)), ar.TH) / sp.Integer(600)
    parent_bases = {i: apply(mat, source["base"]) for i, mat in parents.items()}
    return locals()


def main():
    d = prepare_thirteen()
    g, roots, source = d["gram"], d["roots"], d["source"]
    edges = set()
    for arm in (1, 2, 3):
        chain = ["a"] + [f"{letter}{arm}" for letter in "bcdef"]
        edges.update(frozenset((x, y)) for x, y in zip(chain, chain[1:]))
    for x, rx in roots.items():
        assert np.array_equal(hp(rx, rx, g), [3, 0])
        for y, ry in roots.items():
            if x != y:
                assert bool(hp(rx, ry, g).any()) == (frozenset((x, y)) in edges)
    for omit in [("f1", "f2"), ("f1", "f3"), ("f2", "f3")]:
        basis = np.stack([r for name, r in roots.items() if name not in omit], axis=1)
        assert abs(ar.ez(basis).det()) == 1
    records = []
    for i, mat in d["parents"].items():
        assert np.array_equal(ar.gram(mat, g), g)
        assert ar.ez(mat).det() == 1
        assert np.array_equal(apply(mat, source["nu"]), roots[f"f{i}"])
        assert np.array_equal(apply(mat, source["tau"]), d["tau"])
        mapping = {}
        perm = d["parent_perms"][i]
        for name, root in source["roots"].items():
            newname = name if name == "a" else name[:-1] + str(perm[int(name[-1]) - 1])
            assert np.array_equal(apply(mat, root), roots[newname]), (i, name, newname)
            mapping[name] = newname
        expected = d["tau"].copy()
        for k in range(2):
            expected[:, k] -= ar.mul(
                sum(roots[f"f{j}"] for j in (1, 2, 3) if j != i), ar.TH
            ) / sp.Integer(600)
        assert np.array_equal(d["parent_bases"][i], expected)
        assert all(not hp(roots[f"f{i}"], expected[:, k], g).any() for k in range(2))
        records.append(
            {
                "normal": f"f{i}",
                "matrix": ar.arr(mat),
                "root_map": mapping,
                "real_determinant": 1,
                "old_nu_image_is_literal": True,
                "common_tau_is_literal": True,
                "parent_base": f"tau-s*(1+sqrt(3))*theta*sum(f_j:j!={i})/600",
            }
        )
    for perm in permutations((1, 2, 3)):
        mat = permutation_matrix(perm)
        assert np.array_equal(ar.gram(mat, g), g)
        assert np.array_equal(apply(mat, d["tau"]), d["tau"])
        assert np.array_equal(apply(mat, d["base"]), d["base"])
        for name, root in roots.items():
            newname = name if name == "a" else name[:-1] + str(perm[int(name[-1]) - 1])
            assert np.array_equal(apply(mat, root), roots[newname])
    phasepath = OLD / "inputs/fi23_local_phase_input.json"
    phase = json.loads(phasepath.read_text())
    local = [roots["f1"], -roots["e1"], roots["d1"]]
    localgram = np.array([[hp(x, y, g) for y in local] for x in local], dtype=object)
    assert localgram.tolist() == phase["local_Gram"]
    inverse = ar.ez(localgram).inv()

    def local_coordinates(point):
        out = np.zeros((3, 2, 2), dtype=object)
        for k in range(2):
            hh = np.array([hp(x, point[:, k], g) for x in local], dtype=object)
            out[:, k] = np.array(list(inverse * sp.Matrix(list(hh.flat))), dtype=object).reshape(
                3, 2
            )
        return out

    localzero, localone = local_coordinates(d["tau"]), local_coordinates(d["base"])
    assert np.array_equal(localzero, rational(phase["base_coordinates_without_epsilon"]))
    localdelta = localone - localzero
    assert not localdelta[1:].any()
    assert np.array_equal(localdelta[0], -rational(phase["normal_phase_reference"]) / 100)
    assert phase["records"][0]["epsilon_sign"] == -1 and phase["records"][0]["bad"] == []
    result = {
        "verified": True,
        "scope": "Integral vectors, all three physical parent normals, literal root marks and common based coordinates only; access homotopies are separate.",
        "basis": "3L4+H, each L4 has diagonal 3 and superdiagonal -theta; H[e,f]=theta",
        "roots": {name: ar.arr(root) for name, root in roots.items()},
        "Y555_graph_verified": True,
        "Y444_nodes": [name for name in roots if not name.startswith("f")],
        "every_14_root_basis_omitting_two_distinct_f_normals_unimodular": True,
        "parents": records,
        "common_tau": np.vectorize(str)(d["tau"]).tolist(),
        "common_base_s1": np.vectorize(str)(d["base"]).tolist(),
        "common_base": "tau-s*(1+sqrt(3))*theta*(f1+f2+f3)/600",
        "all_six_arm_permutations_fix_tau_and_base": True,
        "same_inherited_negative_A3_phase": {
            "local_basis": ["f1", "-e1", "d1"],
            "parameter_match": "t_old=s/100",
            "all_Gram_and_based_coordinate_equalities_literal": True,
        },
    }
    (HERE / "parent_embeddings.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        "PASS: 16 literal Y555 roots, three integral twelve-ball embeddings, all physical normals and one S3-invariant base."
    )


if __name__ == "__main__":
    main()
