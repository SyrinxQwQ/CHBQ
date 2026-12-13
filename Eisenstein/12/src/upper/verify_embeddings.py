#!/usr/bin/env python3
"""Literal integral and based-coordinate transport from the saved 11-A source."""

from pathlib import Path
import json, sys
import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
OLD = HERE / "inputs"
sys.path.insert(0, str(OLD))
import eleven_a_lattice_exact as ar
from eleven_a_e1_pair_probe import prepare
from exact_geometry_helpers import hp, rational


def prepare_twelve():
    j, g0, rr, tau0, base0, cases = prepare()
    oldemb = np.array(j["N_columns"], dtype=object)
    oldnorm = np.array(j["M_columns"], dtype=object)
    ag = np.zeros((14, 14, 2), dtype=object)
    for off in [0, 4, 8]:
        ag[off : off + 4, off : off + 4] = ar.chain(4)
    ag[12, 13] = ar.TH
    ag[13, 12] = -ar.TH
    # This is determinant-one and sends the old f normal to the new nu exactly.
    u = np.zeros((4, 4, 2), dtype=object)
    u[:, 0] = np.array([ar.TH, [2, 0], -ar.TH, [-1, 0]], dtype=object)
    for k in range(1, 4):
        u[k - 1, k] = [1, 0]
    a2 = ar.identity(14)
    a2[8:12, 8:12] = u
    swap = ar.identity(14)
    swap[:8, :8] = 0
    for k in range(4):
        swap[k, k + 4] = swap[k + 4, k] = [1, 0]
    a1 = ar.mm(swap, a2)
    data = json.loads((OLD / "twelve_lattice_input.json").read_text())
    roots = {}
    for key, v in data["roots_in_N"].items():
        roots[key] = np.array(v[:11] + [[0, 0]] + v[11:], dtype=object)
    nu = np.array(data["ambient_fixed_normal"], dtype=object)

    def apply(mat, v):
        if v.ndim == 2:
            return ar.mul(mat, v[None, :, :]).sum(axis=1)
        return np.stack([apply(mat, v[:, k]) for k in range(2)], axis=1)

    tau = apply(ar.mm(a2, oldemb), tau0)
    base = tau.copy()
    for k in range(2):
        base[:, k] -= ar.mul(roots["f1"] + roots["f2"], ar.TH) / sp.Integer(600)
    return locals()


def main():
    d = prepare_twelve()
    ag = d["ag"]
    out = []
    for label, mat in [("A1", d["a1"]), ("A2", d["a2"])]:
        assert np.array_equal(ar.gram(mat, ag), ag)
        det = ar.ez(mat).det()
        assert det == 1
        img = d["apply"](mat, d["oldnorm"][:, 0])
        target = d["roots"]["f1" if label == "A1" else "f2"]
        assert np.array_equal(img, target)
        assert np.array_equal(d["apply"](mat, d["oldnorm"][:, 1]), d["nu"])
        assert np.array_equal(d["apply"](ar.mm(mat, d["oldemb"]), d["tau0"]), d["tau"])
        mapping = {}
        for name, root in d["rr"].items():
            targetname = name
            if label == "A1" and name != "a":
                targetname = name[:-1] + {"1": "2", "2": "1", "3": "3"}[name[-1]]
            image = d["apply"](ar.mm(mat, d["oldemb"]), root)
            assert np.array_equal(image, d["roots"][targetname]), (label, name, targetname)
            mapping[name] = targetname
        mappedbase = d["apply"](ar.mm(mat, d["oldemb"]), d["base0"])
        restored = d["roots"]["f2" if label == "A1" else "f1"]
        expected = d["tau"].copy()
        for k in range(2):
            expected[:, k] -= ar.mul(restored, ar.TH) / sp.Integer(600)
        assert np.array_equal(mappedbase, expected)
        out.append(
            {
                "name": label,
                "matrix": ar.arr(mat),
                "real_determinant": int(det),
                "root_map": mapping,
                "old_nu2_image": "f1" if label == "A1" else "f2",
                "old_nu3_image": "nu",
                "all_root_and_normal_equalities_are_literal": True,
            }
        )
    assert np.array_equal(ar.mm(d["swap"], d["a2"]), d["a1"])
    assert np.array_equal(d["apply"](d["swap"], d["tau"]), d["tau"])
    assert np.array_equal(d["apply"](d["swap"], d["base"]), d["base"])
    assert np.array_equal(ar.power(d["swap"], 2), ar.identity(14))
    # The pointwise-normal projective scalar is killed by an actual normal
    # square in the ambient-Coxeter completion, without killing its involution.
    keep = list(range(11)) + [12, 13]
    emb = ar.identity(14)[:, keep]
    complete = np.concatenate([d["nu"][:, None, :], emb], axis=1)
    cz = ar.ez(complete)
    assert abs(cz.det()) == 3
    omega2 = sp.Matrix([[0, -1], [1, -1]])
    kappa = cz * sp.diag(sp.eye(2), *([omega2] * 13)) * cz.inv()
    assert all(x.q == 1 for x in kappa)
    assert kappa.T * ar.real_gram(ag) * kappa == ar.real_gram(ag)

    def reflection(root):
        row = ar.mul(ar.bar(root[:, None, :]), ag).sum(axis=0)
        return ar.identity(14) + ar.mul(
            ar.mul(root[:, None, :], row[None, :, :]), np.array([-1, 1], dtype=object)
        ) / sp.Integer(3)

    rnu = reflection(d["nu"])
    globalomega = sp.diag(*([omega2] * 14))
    assert ar.ez(ar.power(rnu, 2)) == globalomega**2 * kappa
    re, rf = reflection(d["roots"]["e1"]), reflection(d["roots"]["f1"])
    half = ar.mm(ar.mm(re, ar.power(rf, 2)), re)
    assert np.array_equal(d["apply"](half, d["roots"]["f1"]), -ar.mul(d["roots"]["f1"], ar.OM))
    assert np.array_equal(d["apply"](half, d["nu"]), d["nu"])
    fullroots = dict(d["roots"])
    fullroots["e3"] = ar.vec(14, {8: ar.TH, 9: [2, 0], 10: -ar.TH, 11: [-1, 0]})
    fullroots["f3"] = d["nu"]
    full_edges = set()
    for arm in (1, 2, 3):
        chain = ["a"] + [letter + str(arm) for letter in "bcdef"]
        full_edges.update(frozenset((x, y)) for x, y in zip(chain, chain[1:]))
    for x, rx in fullroots.items():
        assert np.array_equal(hp(rx, rx, ag), [3, 0])
        for y, ry in fullroots.items():
            if x == y:
                continue
            value = hp(rx, ry, ag)
            assert bool(value.any()) == (frozenset((x, y)) in full_edges)
        target = x if x == "a" else x[:-1] + {"1": "2", "2": "1", "3": "3"}[x[-1]]
        assert np.array_equal(d["apply"](d["swap"], rx), fullroots[target])
    y555basis = np.stack(
        [root for name, root in fullroots.items() if name not in ["f2", "f3"]], axis=1
    )
    assert abs(ar.ez(y555basis).det()) == 1
    phase = json.loads((OLD / "fi23_local_phase_input.json").read_text())
    local = [d["roots"]["f1"], -d["roots"]["e1"], d["roots"]["d1"]]
    localgram = np.array([[hp(x, y, ag) for y in local] for x in local], dtype=object)
    assert localgram.tolist() == phase["local_Gram"]
    inverse = ar.ez(localgram).inv()

    def local_coordinates(point):
        out = np.zeros((3, 2, 2), dtype=object)
        for k in range(2):
            hh = np.array([hp(x, point[:, k], ag) for x in local], dtype=object)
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
    records = {
        "verified": True,
        "scope": "Integral matrices, all named root columns, physical normal vectors and based point coordinates. Does not alone assert path avoidance or surjectivity.",
        "parents": out,
        "third_block_U": ar.arr(d["u"]),
        "common_tau": np.vectorize(str)(d["tau"]).tolist(),
        "common_base_s1": np.vectorize(str)(d["base"]).tolist(),
        "new_common_base": "tau333-s*(1+sqrt(3))*theta*(f1+f2)/600",
        "ambient_block_swap": ar.arr(d["swap"]),
        "block_swap_fixes_common_base": True,
        "projective_scalar": {
            "kappa_I_nu_omega_N_integral": True,
            "ambient_word": "R_nu^2",
            "global_scalar_compensation": "omega^2",
            "retains_normal_involution": True,
        },
        "ordinary_line_sign_arrow": {
            "word": "e1 f1^2 e1",
            "arithmetic_normal_multiplier": "-omega",
            "fixes_nu_exactly": True,
            "completed_word_value": 1,
        },
        "Y555_extension": {
            "e3": ar.arr(fullroots["e3"]),
            "f3_equals_nu": True,
            "root_graph_verified": True,
            "basis_omitting_f2_f3_real_determinant": int(ar.ez(y555basis).det()),
            "block_swap_correct_on_all_16_roots": True,
        },
        "local_A3_phase": {
            "basis": ["f1", "-e1", "d1"],
            "same_certified_simple_generators": True,
            "parameter_match": "t_old=s/100",
            "normal_phase_is_negative": True,
        },
    }
    (HERE / "parent_embeddings.json").write_text(json.dumps(records, indent=2) + "\n")
    print(
        "PASS: two unimodular full-Allcock isometries, literal roots/normals, common tau and symmetric perturbation."
    )


if __name__ == "__main__":
    main()
