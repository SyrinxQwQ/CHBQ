#!/usr/bin/env python3
"""Ambient primitive supports and strict finite-word/root calibration for triple transports."""

from transport_arithmetic import *
from sympy.matrices.normalforms import smith_normal_form

em = json.loads((HERE / "fi23_ambient_embedding.json").read_text())
la = json.loads((HERE / "fi23_lattice_exact.json").read_text())
pr = json.loads((HERE / "fi23_pair_primitivity.json").read_text())
rg = json.loads((HERE.parent / "finite/ribbon_root_geometry.json").read_text())
rr = json.loads((HERE.parent / "finite/recursive_ribbon_geometry.json").read_text())
M = np.array(em["M_to_Allcock_columns"], dtype=object)
NA = np.array(em["N_to_Allcock_columns"], dtype=object)
new_columns = np.array(la["Y532_root_columns"], dtype=object)
YD = {t: new_columns[:, i] for i, t in enumerate(la["Y532_labels"])}
AZi = sp.Matrix(pr["Allcock_basis_real_columns"]).inv()
units = [np.array(u, dtype=object) for u in [(1, 0), (0, 1), (-1, -1), (-1, 0), (0, -1), (1, 1)]]


def same_line(x, y):
    return any(np.array_equal(x, ar.mul(y, u)) for u in units)


def refl(r, v):
    z = v + ar.mul(r, ar.mul(np.array([-1, 1], object), ar.hp(r, v, G)) / sp.Integer(3))
    assert all(sp.Rational(x).q == 1 for x in z.flat)
    return z


for name, bi, bj in [("x6", "b1", "b2"), ("x7", "b1", "b3"), ("x8", "b2", "b3")]:
    RE[name] = refl(RE[bi], refl(RE["a"], RE[bj]))
AD = {t: ar.mm(A, v[:, None, :])[:, 0] for t, v in RE.items()}
AD["f1"] = ar.mm(NA, YD["f1"][:, None, :])[:, 0]
AD["e1"] = ar.mm(NA, YD["e1"][:, None, :])[:, 0]
for name in ["a", "b1", "c1", "d1", "b2", "c2", "d2", "b3", "c3"]:
    assert same_line(AD[name], ar.mm(NA, YD[name][:, None, :])[:, 0])

# The finite files use the same eight roots in the order c1,d1,c2,d2,c3,x6,x7,x8.
names = ["c1", "d1", "c2", "d2", "c3", "x6", "x7", "x8"]
for name, row in zip(names, rg["roots"]):
    assert same_line(
        AD[name], ar.mm(NA, np.array(row["N_coordinates"], dtype=object)[:, None, :])[:, 0]
    )
recursive_names = ["c2", "d2", "c3", "x8"]
recursive_vectors = [RE[n] for n in recursive_names]
for u, c, v in [("d1", "c1", "x6"), ("d1", "c1", "x7"), ("x6", "c1", "x7")]:
    recursive_vectors.append(refl(RE[u], refl(RE[c], RE[v])))
for vector, row in zip(recursive_vectors, rr["roots"]):
    assert same_line(
        ar.mm(A, vector[:, None, :])[:, 0],
        ar.mm(NA, np.array(row["N_coordinates"], dtype=object)[:, None, :])[:, 0],
    )

checks = []


def check(kind, labels):
    R = np.concatenate([M, np.stack([AD[n] for n in labels], axis=1)], axis=1)
    Z = AZi * ar.e_to_z(R)
    assert all(x.q == 1 for x in Z)
    SN = smith_normal_form(Z, domain=sp.ZZ)
    vals = [abs(int(SN[i, i])) for i in range(Z.cols)]
    assert vals == [1] * Z.cols, (kind, labels, vals)
    checks.append({"kind": kind, "labels": labels, "Allcock_Smith": vals})


for bi, bj in [("b1", "b2"), ("b1", "b3"), ("b2", "b3")]:
    check("mixed_ribbon", ["f1", "e1", "a", bi, bj])
    check("pair_ribbon_standardization", ["f1", "a", bi, bj])
for r in ["c1", "c2", "d2", "c3"]:
    check("mixed_direct", ["f1", "e1", "a", r])
for r in ["c2", "d2", "c3", "x8"]:
    check("orthogonal_direct", ["f1", "a", "c1", r])
for tags in [("d1", "c1", "x6"), ("d1", "c1", "x7"), ("x6", "c1", "x7")]:
    check("orthogonal_recursive_ribbon", ["f1", "a"] + list(tags))
out = {
    "verified": True,
    "primitive_supports": checks,
    "all_eight_pair_root_lines_match_finite_source_words": True,
    "all_seven_recursive_root_lines_match_finite_source_words": True,
    "scope": "Actual primitive complete supports and root-line calibration. Based-word identity additionally uses the all-trace common-local-chart certificates.",
}
(HERE / "triple_transport_primitivity.json").write_text(json.dumps(out, indent=2) + "\n")
print(
    "PASS",
    len(checks),
    "actual Allcock primitive supports; eight pair and seven recursive finite source roots calibrated.",
)
