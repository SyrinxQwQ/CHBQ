#!/usr/bin/env python3
"""Exact remaining root-line sign in the full Fi23 arithmetic group."""

from pathlib import Path
import sys, json
import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "nine_b/lattice"))
import lattice_basics as ar

lat = json.loads((HERE / "fi23_lattice_exact.json").read_text())
emb = json.loads((HERE / "fi23_ambient_embedding.json").read_text())
prim = json.loads((HERE / "fi23_pair_primitivity.json").read_text())
disc = json.loads((HERE / "fi23_discriminant_scalars.json").read_text())
G = np.array(lat["N_Gram"], dtype=np.int64)
roots = np.array(lat["Y532_root_columns"], dtype=np.int64)
D = {t: roots[:, i] for i, t in enumerate(lat["Y532_labels"])}
I = np.zeros_like(G)
I[:, :, 0] = np.eye(11, dtype=np.int64)


def power(T, n):
    z = I.copy()
    for k in range(n):
        z = ar.mm(z, T)
    return z


def trif(r):
    row = ar.mul(ar.bar(r[:, None, :]), G).sum(axis=0)
    change = ar.mul(ar.mul(r[:, None, :], row[None, :, :]), np.array([-1, 1], dtype=np.int64))
    assert not np.any(change % 3)
    T = I + change // 3
    assert np.array_equal(power(T, 3), I)
    assert np.array_equal(ar.mm(ar.mm(ar.bar(T).transpose(1, 0, 2), G), T), G)
    return T


A = trif(D["f1"])
B = trif(D["e1"])
g = power(ar.mm(A, B), 3)
v = ar.mm(ar.mm(B, power(A, 2)), B)
assert np.array_equal(power(g, 2), I)
assert np.array_equal(ar.mm(g, D["f1"][:, None, :])[:, 0], -D["f1"])
assert np.array_equal(ar.mm(g, D["e1"][:, None, :])[:, 0], -D["e1"])
assert np.array_equal(ar.mm(A, v), ar.mm(v, A))
units = [np.array(u, dtype=np.int64) for u in [(1, 0), (0, 1), (-1, -1), (-1, 0), (0, -1), (1, 1)]]
phase = next(
    u for u in units if np.array_equal(ar.mm(v, D["f1"][:, None, :])[:, 0], ar.mul(D["f1"], u))
)
assert int(phase[0] + phase[1]) % 3 == 2
B1 = -D["f1"] - ar.mul(D["e1"], np.array([1, 2], dtype=np.int64))
assert B1[0].tolist() == [0, 0]
keep = list(range(1, 11))
PG = G[np.ix_(keep, keep)]
b = B1[keep]
row = ar.mul(ar.bar(b[:, None, :]), PG).sum(axis=0)
assert not np.any(row % 3)
IP = np.zeros((10, 10, 2), dtype=np.int64)
IP[:, :, 0] = np.eye(10, dtype=np.int64)
sB = IP - ar.mul(b[:, None, :], row[None, :, :] // 3)
assert not g[0, keep].any() and np.array_equal(g[np.ix_(keep, keep)], sB)
gz = ar.e_to_z(g)
for x in disc["discriminant_representatives"]:
    xx = sp.Matrix([sp.Rational(z) for z in x])
    assert all(z.q == 1 for z in (gz - sp.eye(22)) * xx)
MA = np.array(emb["M_to_Allcock_columns"], dtype=np.int64)
NA = np.array(emb["N_to_Allcock_columns"], dtype=np.int64)
FZ = ar.e_to_z(np.concatenate([MA, NA], axis=1))
ambient = FZ * sp.diag(sp.eye(6), gz) * FZ.inv()
AZ = sp.Matrix(prim["Allcock_basis_real_columns"])
integral = AZ.inv() * ambient * AZ
assert all(z.q == 1 for z in integral)
nu = [
    ar.e_to_z(np.array(x, dtype=np.int64)[:, None, :])[:, 0]
    for x in emb["old_normal_columns_nu1_nu2_nu3"]
]
assert ambient * nu[0] == -nu[0] and all(ambient * x == x for x in nu[1:])
assert ambient * ar.e_to_z(MA) == ar.e_to_z(MA)
out = {
    "verified": True,
    "root": "f1 = nu1",
    "extra_arithmetic_line_sign_quotient_order": 2,
    "reason_for_upper_bound": "The root phase lies in mu6; the vector stabilizer kills that phase and the actual root triflection supplies mu3.",
    "sign_isometry_word": "(R_f1 R_e1)^3",
    "sign_isometry_N_matrix": g.tolist(),
    "sign_isometry_Allcock_integral_matrix": [list(map(int, integral.row(i))) for i in range(28)],
    "fixes_M_pointwise": True,
    "f1_image": "-f1",
    "lies_in_N_discriminant_kernel": True,
    "restriction_to_P_is_long_B1_biflection": True,
    "P_long_biflection": sB.tolist(),
    "standard_sign_halfloop_word": "e1 f1^2 e1",
    "halfloop_root_phase": phase.tolist(),
    "standard_halfloop_commutes_with_root_triflection": True,
    "scope": "The extra sign C2 really exists arithmetically. Its removal without altering the framed tube requires the separate old-normalizer completion comparison.",
}
(HERE / "fi23_divisor_sign_arithmetic.json").write_text(json.dumps(out, indent=2) + "\n")
print(
    "PASS actual Gamma_disc line/vector quotient has extra sign C2, represented by (R_f1 R_e1)^3."
)
print(
    "PASS fixes M pointwise and restricts to B1 biflection on P; sign halfloop phase",
    phase.tolist(),
)
