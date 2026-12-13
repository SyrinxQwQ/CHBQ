#!/usr/bin/env python3
"""Actual local branch-switch isometries for global normalization generation."""

from pathlib import Path
import json, sys, time
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "nine_b/lattice"))
import lattice_basics as ar

started = time.monotonic()
la = json.loads((HERE / "fi23_lattice_exact.json").read_text())
em = json.loads((HERE / "fi23_ambient_embedding.json").read_text())
pr = json.loads((HERE / "fi23_pair_primitivity.json").read_text())
di = json.loads((HERE / "fi23_discriminant_scalars.json").read_text())
transport = json.loads((HERE / "intersection_B1_transport_exact.json").read_text())
phasecert = json.loads((HERE / "restored_e1_local_phase.json").read_text())
fold = json.loads((HERE / "fold_swap_exact.json").read_text())
assert transport["verified"] and fold["verified"]
rows = [r for r in transport["triangles"] if r["support_tags"] == ["B1", "d1"]]
assert len(rows) == 4
assert all(not r["bad_indices"] and not r["bad_boundary"] for r in rows)
assert phasecert["uniform_negative_phase_interval"]["upper"] == "1/100"
assert (
    phasecert["uniform_negative_phase_interval"]["nonzero_real_polynomials_with_constant_sign"]
    == 101
)
G = np.array(la["N_Gram"], dtype=np.int64)
columns = np.array(la["Y532_root_columns"], dtype=np.int64)
D = {name: columns[:, i] for i, name in enumerate(la["Y532_labels"])}
I = np.zeros_like(G)
I[:, :, 0] = np.eye(11, dtype=np.int64)


def trif(v):
    row = ar.mul(ar.bar(v[:, None, :]), G).sum(axis=0)
    num = ar.mul(ar.mul(v[:, None, :], row[None, :, :]), np.array([-1, 1], dtype=np.int64))
    assert not np.any(num % 3)
    return I + num // 3


T = {name: trif(v) for name, v in D.items()}


def word(labels):
    W = I.copy()
    for name in labels:
        W = ar.mm(W, T[name])
    return W


units = [np.array(v, dtype=np.int64) for v in [(1, 0), (0, 1), (-1, -1), (-1, 0), (0, -1), (1, 1)]]


def phase(x, y):
    hits = [u.tolist() for u in units if np.array_equal(x, ar.mul(y, u))]
    assert len(hits) == 1
    return hits[0]


NA = np.array(em["N_to_Allcock_columns"], dtype=np.int64)
M = np.array(em["M_to_Allcock_columns"], dtype=np.int64)
AZ = sp.Matrix(pr["Allcock_basis_real_columns"])
AZi = AZ.inv()
AQ = sp.Matrix(di["Allcock_even_unimodular_Gram"])
F = AZi * ar.e_to_z(np.concatenate([M, NA], axis=1))


def ambient(W):
    A = F * sp.diag(sp.eye(6), ar.e_to_z(W)) * F.inv()
    assert all(v.q == 1 for v in A) and A.T * AQ * A == AQ
    assert A * (AZi * ar.e_to_z(M)) == AZi * ar.e_to_z(M)
    return A


def normal_flags(labels):
    R = np.concatenate([M, ar.mm(NA, np.stack([D[name] for name in labels], axis=1))], axis=1)
    Z = AZi * ar.e_to_z(R)
    assert all(v.q == 1 for v in Z)
    sn = smith_normal_form(Z, domain=sp.ZZ)
    values = [abs(int(sn[i, i])) for i in range(Z.cols)]
    return Z, values


orthword = ["f1", "e1", "d1", "f1", "e1", "f1"]
braidword = ["f1", "e1"]
orth = word(orthword)
braid = word(braidword)
oa = ambient(orth)
ba = ambient(braid)
assert phase(ar.mm(orth, D["f1"][:, None, :])[:, 0], D["d1"]) == [-1, -1]
assert phase(ar.mm(orth, D["d1"][:, None, :])[:, 0], D["f1"]) == [-1, -1]
assert phase(ar.mm(braid, D["f1"][:, None, :])[:, 0], D["e1"]) == [1, 1]
assert np.array_equal(ar.mm(orth, T["f1"]), ar.mm(T["d1"], orth))
assert np.array_equal(ar.mm(braid, T["f1"]), ar.mm(T["e1"], braid))
Z, orthpair_smith = normal_flags(["f1", "d1"])
assert orthpair_smith == [1] * 10
Z, orthsupport_smith = normal_flags(["f1", "e1", "d1"])
assert orthsupport_smith == [1] * 12
S = sp.Matrix.hstack(*(Z.T * AQ).nullspace())
assert S.cols == 16 and (oa - sp.eye(28)) * S == sp.zeros(28, 16)
Z, braidsupport_smith = normal_flags(["f1", "e1"])
assert braidsupport_smith == [1] * 10
S = sp.Matrix.hstack(*(Z.T * AQ).nullspace())
assert S.cols == 18 and (ba - sp.eye(28)) * S == sp.zeros(28, 18)
qword = ["b1", "a", "c1", "b1", "d1", "c1"]
q = word(qword)
assert np.array_equal(ar.mm(q, D["f1"][:, None, :])[:, 0], D["f1"])
assert np.array_equal(ar.mm(q, D["d1"][:, None, :])[:, 0], -D["a"])

# The second folded double type: normal L2 plus its perpendicular L2
# sits with index four in an actual L4 block.
D["u31"] = I[:, 7]
D["u32"] = I[:, 8]
assert np.array_equal(ar.hp(D["u31"], D["u32"], G), [-1, -2])
fold_braid = ar.mm(trif(D["u31"]), trif(D["u32"]))
fba = ambient(fold_braid)
fold_phase = phase(ar.mm(fold_braid, D["u31"][:, None, :])[:, 0], D["u32"])
Z, fold_smith = normal_flags(["u31", "u32"])
assert sp.prod(fold_smith) == 4
S = sp.Matrix.hstack(*(Z.T * AQ).nullspace())
assert (fba - sp.eye(28)) * S == sp.zeros(28, S.cols)


def mul(p, q):
    return tuple(p[q[i]] for i in range(len(p)))


def trans(n, i, j):
    p = list(range(n))
    p[i], p[j] = p[j], p[i]
    return tuple(p)


def pw(labels, gens, n):
    p = tuple(range(n))
    for x in labels:
        p = mul(p, gens[x])
    return p


co3 = {name: trans(4, i, i + 1) for i, name in enumerate(["f1", "e1", "d1"])}
co2 = {name: trans(3, i, i + 1) for i, name in enumerate(["f1", "e1"])}
ow = pw(orthword, co3, 4)
bw = pw(braidword, co2, 3)
assert ow == (3, 2, 1, 0) and bw == (1, 2, 0)

out = {
    "verified": True,
    "primitive_orthogonal_switch": {
        "pair": ["f1", "d1"],
        "pair_Allcock_Smith": orthpair_smith,
        "enhancement": ["f1", "e1", "d1"],
        "complete_ambient_type": "M+L3, primitive",
        "enhancement_Allcock_Smith": orthsupport_smith,
        "positive_word": orthword,
        "Coxeter_S4_permutation": ow,
        "root_maps": {"f1": "omega^2 d1", "d1": "omega^2 f1"},
        "fixes_entire_enhancement_perpendicular_pointwise": True,
        "actual_Allcock_integer_matrix": [list(map(int, oa.row(i))) for i in range(28)],
        "based_access_certificate": "intersection_B1_transport_exact.json, pair B1,d1; restored_e1_local_phase.json, uniform negative epsilon",
    },
    "primitive_braid_switch": {
        "pair": ["f1", "e1"],
        "Allcock_Smith": braidsupport_smith,
        "positive_word": braidword,
        "Coxeter_S3_permutation": bw,
        "root_map": "f1 -> -omega^2 e1",
        "fixes_entire_pair_perpendicular_pointwise": True,
        "actual_Allcock_integer_matrix": [list(map(int, ba.row(i))) for i in range(28)],
    },
    "optional_orthogonal_relabeling": {
        "q_word_in_H_f1": qword,
        "q_f1": "f1",
        "q_d1": "-a",
        "local_switch_for_pair_f1_a": "q lambda q^-1",
    },
    "orthogonal_fold_switch": {"source": "fold_swap_exact.json", "completed_local_value": "1"},
    "braid_fold_switch": {
        "roots": ["u31", "u32"],
        "M_plus_pair_Smith": fold_smith,
        "saturation_index": 4,
        "complete_hull": "L4+L1",
        "positive_local_word": ["u31", "u32"],
        "root_vector_phase": fold_phase,
        "completed_local_value": "1, since both local simple meridians have the same image under S3 -> C2",
    },
    "scope": "Exact local switching matrices and already certified based access data. Global generation uses the separate normalization-groupoid van Kampen proof.",
    "seconds": time.monotonic() - started,
}
(HERE / "normalization_switch_generators.json").write_text(json.dumps(out, indent=2) + "\n")
print(
    "PASS primitive orthogonal edge has local six-letter A3 switch, with actual B1,d1 based access."
)
print(
    "PASS primitive braid edge has local two-letter A2 switch; both fix their common enhancement strata pointwise."
)
print("PASS both folded types have completed switch value1; braid-fold ambient index4 checked.")
print("seconds", round(out["seconds"], 3))
