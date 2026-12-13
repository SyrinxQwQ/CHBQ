"""Appendix B. Lift the E7 bridge to the marked Allcock lattice."""

from pathlib import Path
import sys, json

sys.path.insert(0, str(Path("ten_c/roots").resolve()))
from central_word_fan_exact import K, omega, p, pp, h, matvec
from sympy.matrices.normalforms import smith_normal_form
import sympy as sp, numpy as np


def load(name):
    root = (
        "ten_c/roots"
        if name in ("incidence_slice.json", "y333_in_N.json", "central_words_linear.json")
        else "ten_b/lattice"
    )
    return json.loads((Path(root) / name).read_bytes())


inc = load("incidence_slice.json")
old = load("y333_in_N.json")
word = load("central_words_linear.json")["f123"]["base_word"]

em = load("fi23_ambient_embedding.json")
bridge = load("orthogonal8_E7_bridge.json")
la = load("fi23_lattice_exact.json")
AZ = sp.Matrix(load("fi23_pair_primitivity.json")["Allcock_basis_real_columns"])
Q = sp.Matrix(load("fi23_discriminant_scalars.json")["Allcock_even_unimodular_Gram"])
U = sp.Matrix(bridge["actual_Allcock_integral_isometry"])


def real(v):
    a, b = np.asarray(v).transpose(2, 0, 1)
    return sp.Matrix(np.kron(a, np.eye(2, dtype=int)) + np.kron(b, [[0, -1], [1, -1]]))


def col(v):
    return real(np.asarray(v).transpose(1, 0, 2))


ON = col(inc["N_to_Allcock_columns"])
NN = real(em["N_to_Allcock_columns"])
nus = col(em["old_normal_columns_nu1_nu2_nu3"])
M = real(em["M_to_Allcock_columns"])
Y = {
    t: real(la["Y532_root_columns"])[:, 2 * i : 2 * i + 2] for i, t in enumerate(la["Y532_labels"])
}
r0 = M.row_join(NN * Y["f1"]).row_join(NN * Y["a"])
r1 = ON * col([old["Y333_root_columns"][old["Y333_labels"].index(t)] for t in word])
r2 = ON * col(bridge["new_root_columns_old_N"])
r3 = sp.diag(*[real([[v]]) for v in bridge["new_root_phases"]])
AO = AZ * U * AZ.inv()

F = AZ.inv()
theta = real([[[1, 2]]])
d = -ON[:, 12:14]
t = ON[:, 12:14] - ON[:, 14:16] * theta - ON[:, 16:18]
n1, n2, n3 = (nus[:, 2 * i : 2 * i + 2] for i in range(3))


def arm(a):
    return (
        2 * ON[:, 6 * a : 6 * a + 2]
        - ON[:, 6 * a + 2 : 6 * a + 4] * theta
        - ON[:, 6 * a + 4 : 6 * a + 6]
    )


beta2 = -(arm(1) + n2) * theta / 3
beta3 = -(arm(2) + n3) * theta / 3

# Check the old and new marked lattices, all seven meridians and the local root factors.
assert U.T * Q * U == Q and abs(U.det()) == 1
assert AO * sp.Matrix.hstack(n2, beta2, n1, n3, d) == r0 * sp.diag(sp.eye(8), -sp.eye(2))
assert AO * r1 == r2 * r3
Y["x6"] = Y["a"] * real([[[1, 1]]]) - Y["b1"] * real([[[0, 1]]]) + Y["b2"]
Y["x7"] = Y["a"] * real([[[1, 1]]]) - Y["b1"] * real([[[0, 1]]]) + Y["b3"]
assert NN * sp.Matrix.hstack(*[Y[t] for t in bridge["new_word"]]) == r2
assert not any((F * r2).T * Q * F * r0)
L = F * sp.Matrix.hstack(n3, beta3, d, n2, beta2, n1)
assert all(v.q == 1 for v in L)
assert all(abs(v) == 1 for v in smith_normal_form(L, domain=sp.ZZ).diagonal())


def chain(n):
    B = sp.diag(*([sp.Matrix([[2, -1], [-1, 2]])] * n))
    for i in range(2 * (n - 1)):
        B[i, i + 3 if not i % 2 else i + 1] = (-1) ** i
        B[i + 3 if not i % 2 else i + 1, i] = (-1) ** i
    return B


assert L.T * Q * L == sp.diag(chain(3), chain(2), chain(1))
assert L.row_join(F * t).rank() == 12
assert sp.Matrix.hstack(ON, nus).inv()[22:, :] * AO * ON == sp.zeros(6, 22)

Tn = (sp.Matrix.hstack(ON, nus).inv() * AO * ON)[:22, :]


def dec(v):
    return K(v["numerator"], v["denominator"])


bp = list(map(dec, bridge["negative_eigenpoint_old_N"]))
Zt = [[K(Tn[2 * i, 2 * j]) + omega * K(Tn[2 * i + 1, 2 * j]) for j in range(11)] for i in range(11)]
np1 = matvec(Zt, p)

assert np1 == bp and h(bp, bp) == pp == dec(bridge["negative_norm"])
print("Verified isometry, seven ordered roots, five normals and the transported eigenpoint.")
