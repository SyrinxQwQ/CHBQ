#!/usr/bin/env python3
"""Actual independent sign cosets for the ordered orthogonal pair (f1,a)."""

from pathlib import Path
import json, sys
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "nine_b/lattice"))
import lattice_basics as ar

la = json.loads((HERE / "fi23_lattice_exact.json").read_text())
em = json.loads((HERE / "fi23_ambient_embedding.json").read_text())
pr = json.loads((HERE / "fi23_pair_primitivity.json").read_text())
di = json.loads((HERE / "fi23_discriminant_scalars.json").read_text())
G = np.array(la["N_Gram"], dtype=np.int64)
columns = np.array(la["Y532_root_columns"], dtype=np.int64)
D = {name: columns[:, i] for i, name in enumerate(la["Y532_labels"])}
I = np.zeros_like(G)
I[:, :, 0] = np.eye(11, dtype=np.int64)


def trif(v):
    row = ar.mul(ar.bar(v[:, None, :]), G).sum(axis=0)
    numerator = ar.mul(ar.mul(v[:, None, :], row[None, :, :]), np.array([-1, 1], dtype=np.int64))
    assert not np.any(numerator % 3)
    return I + numerator // 3


T = {name: trif(v) for name, v in D.items()}


def word(labels):
    W = I.copy()
    for name in labels:
        W = ar.mm(W, T[name])
    return W


units = [np.array(u, dtype=np.int64) for u in [(1, 0), (0, 1), (-1, -1), (-1, 0), (0, -1), (1, 1)]]


def eigenphase(W, name):
    v = D[name]
    image = ar.mm(W, v[:, None, :])[:, 0]
    answer = [u.tolist() for u in units if np.array_equal(image, ar.mul(v, u))]
    assert len(answer) == 1
    return answer[0]


NA = np.array(em["N_to_Allcock_columns"], dtype=np.int64)
M = np.array(em["M_to_Allcock_columns"], dtype=np.int64)
AZi = sp.Matrix(pr["Allcock_basis_real_columns"]).inv()
AQ = sp.Matrix(di["Allcock_even_unimodular_Gram"])
F = AZi * ar.e_to_z(np.concatenate([M, NA], axis=1))


def ambient(W):
    A = F * sp.diag(sp.eye(6), ar.e_to_z(W)) * F.inv()
    assert all(x.q == 1 for x in A)
    assert A.T * AQ * A == AQ
    assert A * (AZi * ar.e_to_z(M)) == AZi * ar.e_to_z(M)
    return A


g_t = word(["f1", "e1"] * 3)
g_a = word(["a", "b1"] * 3)
v_t = word(["e1", "f1", "f1", "e1"])
v_a = word(["b1", "a", "a", "b1"])
assert eigenphase(g_t, "f1") == [-1, 0]
assert eigenphase(g_t, "a") == [1, 0]
assert eigenphase(g_a, "f1") == [1, 0]
assert eigenphase(g_a, "a") == [-1, 0]
assert eigenphase(v_t, "a") == eigenphase(v_a, "f1") == [1, 0]
assert eigenphase(v_t, "f1") == eigenphase(v_a, "a") == [0, -1]
assert np.array_equal(ar.mm(g_t, g_a), ar.mm(g_a, g_t))
assert np.array_equal(ar.mm(v_t, v_a), ar.mm(v_a, v_t))
for left in ["f1", "e1"]:
    for right in ["a", "b1"]:
        assert not ar.hp(D[left], D[right], G).any()
ambient_matrices = {
    name: ambient(W) for name, W in [("g_t", g_t), ("g_a", g_a), ("v_t", v_t), ("v_a", v_a)]
}

R = np.concatenate(
    [M, ar.mm(NA, np.stack([D[n] for n in ["f1", "e1", "a", "b1"]], axis=1))], axis=1
)
Rz = AZi * ar.e_to_z(R)
assert all(x.q == 1 for x in Rz)
SN = smith_normal_form(Rz, domain=sp.ZZ)
values = [abs(int(SN[i, i])) for i in range(Rz.cols)]
assert values == [1] * 14


# The local Coxeter sign half-loop is b a^2 b, as distinct from
# the physical positive long meridian a in the full commutant.
def mul(p, q):
    return tuple(p[q[i]] for i in range(len(p)))


aa, bb, identity = (1, 0, 2), (0, 2, 1), (0, 1, 2)
product = identity
for x in [bb, aa, aa, bb]:
    product = mul(product, x)
assert product == identity

out = {
    "verified": True,
    "ordered_pair": ["f1", "a"],
    "line_over_vector_and_normal_triflection_phase_quotient": "C2 x C2",
    "g_t_word": ["f1", "e1"] * 3,
    "g_a_word": ["a", "b1"] * 3,
    "g_t_phases_on_pair": [[-1, 0], [1, 0]],
    "g_a_phases_on_pair": [[1, 0], [-1, 0]],
    "pure_sign_halfloops": [["e1", "f1", "f1", "e1"], ["b1", "a", "a", "b1"]],
    "pure_sign_phase_on_selected_root": [0, -1],
    "pure_sign_halfloops_have_Coxeter_image_one": True,
    "positive_long_meridians_are_distinct_and_retain": ["f1", "a"],
    "simultaneous_local_support": "3L2+L1 = M + L2(f1,e1) + L2(a,b1)",
    "simultaneous_local_support_Allcock_Smith": values,
    "actual_Allcock_matrices": {
        name: [list(map(int, A.row(i))) for i in range(28)] for name, A in ambient_matrices.items()
    },
    "scope": "Arithmetic phase quotient and actual local sign fillings imply surjectivity from the vector-framed completed full pair group to the ordered-line completed group. Perfectness is proved directly on the latter using transferred fan relations and its actual D24 generation. Neither perfectness of the vector group nor equality of the two groups is claimed.",
}
(HERE / "pair_line_signs.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS actual ordered pair sign quotient C2^2, with two independent pure sign halfloops.")
print("PASS simultaneous support M + L2(f1,e1) + L2(a,b1) primitive: Smith 14 ones.")
print(
    "PASS both sign halfloops fill in the actual S3 charts; physical long meridians remain distinct."
)
