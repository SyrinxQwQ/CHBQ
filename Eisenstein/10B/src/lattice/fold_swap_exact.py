#!/usr/bin/env python3
"""Integral fold interchange fixing M and the eight-ball projectively."""

from pathlib import Path
import sys, json
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "nine_b/lattice"))
import lattice_basics as ar
import fi23_local_completion as lc

em = json.loads((HERE / "fi23_ambient_embedding.json").read_text())
pr = json.loads((HERE / "fi23_pair_primitivity.json").read_text())
old = json.loads((ROOT / "ten_c/roots/incidence_slice.json").read_text())
OA = np.array(old["N_to_Allcock_columns"], dtype=np.int64).transpose(1, 0, 2)
M = np.array(em["M_to_Allcock_columns"], dtype=np.int64)
NA = np.array(em["N_to_Allcock_columns"], dtype=np.int64)
nu1, nu2, nu3 = [np.array(v, dtype=np.int64) for v in em["old_normal_columns_nu1_nu2_nu3"]]
beta3 = M[:, 1]
th = np.array([1, 2], dtype=np.int64)
t = -OA[:, 3]
u = OA[:, 3] - ar.mul(OA[:, 4], th) - OA[:, 5]
beta2 = ar.mul(nu2 + u - t, -th)
assert not np.any(beta2 % 3)
beta2 = beta2 // 3
AG = np.zeros((14, 14, 2), dtype=np.int64)
AG[:, :, 0] = np.diag([-1] + [1] * 13)
R = np.stack([nu3, beta3, nu2, beta2, t], axis=1)
RG = ar.mm(ar.mm(ar.bar(R).transpose(1, 0, 2), AG), R)
expected = np.zeros((5, 5, 2), dtype=np.int64)
expected[:2, :2] = ar.chain(2)
expected[2:, 2:] = ar.chain(3)
assert np.array_equal(RG, expected)
assert not ar.hp(t, u, AG).any() and all(np.array_equal(ar.hp(v, v, AG), [3, 0]) for v in [t, u])
AZ = sp.Matrix(pr["Allcock_basis_real_columns"])
AZi = AZ.inv()
RZ = AZi * ar.e_to_z(R)
assert all(x.q == 1 for x in RZ)
sn = smith_normal_form(RZ, domain=sp.ZZ)
assert [abs(int(sn[i, i])) for i in range(10)] == [1] * 10
oldnormal = np.concatenate([M, t[:, None, :], u[:, None, :]], axis=1)
sn0 = smith_normal_form(AZi * ar.e_to_z(oldnormal), domain=sp.ZZ)
normal_sn = [abs(int(sn0[i, i])) for i in range(10)]
assert sp.prod(normal_sn) == 3
I = np.zeros((14, 14, 2), dtype=np.int64)
I[:, :, 0] = np.eye(14, dtype=np.int64)


def reflection(v):
    row = ar.mul(ar.bar(v[:, None, :]), AG).sum(axis=0)
    num = 3 * I + ar.mul(ar.mul(v[:, None, :], row[None, :, :]), np.array([-1, 1], dtype=np.int64))
    Z = AZi * ar.e_to_z(num) * AZ / 3
    assert all(x.q == 1 for x in Z)
    assert Z**3 == sp.eye(28)
    return Z


rn3, rb3, rn2, rb2 = [reflection(v) for v in [nu3, beta3, nu2, beta2]]
h = (rn3 * rb3) ** 3 * (rn2 * rb2) ** 3
g = -h
assert h**2 == g**2 == sp.eye(28)


def zvec(v):
    return AZi * ar.e_to_z(v[:, None, :])[:, 0]


assert all(g * zvec(v) == zvec(v) for v in [nu3, beta3, nu2])
assert g * zvec(t) == -zvec(u) and g * zvec(u) == -zvec(t)
assert h * zvec(t) == zvec(u) and h * zvec(u) == zvec(t)
# h-I vanishes on the exact full orthogonal complement of R.
AQ = sp.Matrix(
    json.loads((HERE / "fi23_discriminant_scalars.json").read_text())[
        "Allcock_even_unimodular_Gram"
    ]
)
S = sp.Matrix.hstack(*(RZ.T * AQ).nullspace())
assert S.cols == 18
assert (h - sp.eye(28)) * S == sp.zeros(28, 18)
assert (g + sp.eye(28)) * S == sp.zeros(28, 18)
# Restriction of g to N has integral entries and fixes the discriminant.
F = AZi * ar.e_to_z(np.concatenate([M, NA], axis=1))
gg = F.inv() * g * F
assert gg[:6, :6] == sp.eye(6) and gg[:6, 6:] == sp.zeros(6, 22) and gg[6:, :6] == sp.zeros(22, 6)
gN = gg[6:, 6:]
assert all(x.q == 1 for x in gN)
D = json.loads((HERE / "fi23_discriminant_scalars.json").read_text())
for xx in D["discriminant_representatives"]:
    x = sp.Matrix([sp.Rational(v) for v in xx])
    assert all(v.q == 1 for v in (gN - sp.eye(22)) * x)
# h is represented by a root-group word whose actual Coxeter image is 1.
W, blocks = lc.ambient([2, 3])
n = 7
x1 = lc.trans(n, 0, 1)
x2 = lc.trans(n, 1, 2)
y1 = lc.trans(n, 3, 4)
y2 = lc.trans(n, 4, 5)


def pp(a, k):
    z = tuple(range(n))
    for _ in range(k):
        z = lc.mul(z, a)
    return z


cox = lc.mul(pp(lc.mul(x1, x2), 3), pp(lc.mul(y1, y2), 3))
assert cox == tuple(range(n))
out = {
    "verified": True,
    "fold_root_labels": {"t": "d2=-u21", "u": "u21-theta*u22-u23"},
    "t_ambient": t.tolist(),
    "u_ambient": u.tolist(),
    "L3_basis": ["nu2", "beta2=(nu2+u-t)/theta", "t"],
    "complete_positive_R_type": "L2+L3",
    "R_basis_ambient": R.tolist(),
    "R_Gram": RG.tolist(),
    "R_primitive_Smith": [1] * 10,
    "M_t_u_saturation_Smith": normal_sn,
    "M_t_u_index_in_R": 3,
    "h_root_word": "(R_nu3 R_beta3)^3 (R_nu2 R_beta2)^3",
    "g_projectively_equal_to_h": "g=-h",
    "g_Allcock_integer_matrix": [list(map(int, g.row(i))) for i in range(28)],
    "h_Allcock_integer_matrix": [list(map(int, h.row(i))) for i in range(28)],
    "g_N_integer_matrix": [list(map(int, gN.row(i))) for i in range(22)],
    "g_fixes_M_pointwise": True,
    "g_swaps_root_vectors": "t -> -u, u -> -t",
    "h_swaps_root_vectors": "t -> u, u -> t",
    "g_on_R_perp": "-Id",
    "h_on_R_perp": "Id",
    "local_Coxeter_image_of_h": "1 in S3 x S4",
    "local_word_image_permutation": cox,
    "scope": "Actual arithmetic/basepoint interchange and its local root-word lift; supports a genuine self-overlap cover comparison, not an arbitrary fixed-locus connectedness assertion.",
}
(HERE / "fold_swap_exact.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS R=L2+L3 primitive; M+t+u saturation index3.")
print("PASS g=-h fixes M pointwise, t<->-u, and is -Id on R-perp.")
print(
    "PASS h has explicit 12-letter root word and local Coxeter image1; h swaps t,u without phases."
)
