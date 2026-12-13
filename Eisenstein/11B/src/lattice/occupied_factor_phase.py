#!/usr/bin/env python3
"""Check the actual L4/L2 scalar compensation in the Allcock lattice."""

from pathlib import Path
import json
import sys
import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "nine_b/lattice"))
import lattice_basics as ar

inputs = [
    HERE / "fi24_lattice_exact.json",
    ROOT / "ten_c/roots/incidence_slice.json",
    ROOT / "ten_b/lattice/fi23_pair_primitivity.json",
]
lat, old, frame = [json.loads(p.read_text()) for p in inputs]
AZ = sp.Matrix(frame["Allcock_basis_real_columns"])
AZi = AZ.inv()
AG = np.zeros((14, 14, 2), dtype=np.int64)
AG[:, :, 0] = np.diag([-1] + [1] * 13)
Qambient = sp.diag(*[sign * sp.Matrix([[2, -1], [-1, 2]]) / 3 for sign in [-1] + [1] * 13])
AQ = AZ.T * Qambient * AZ
assert all(x.q == 1 for x in AQ) and abs(AQ.det()) == 1
M = np.array(lat["M_to_Allcock_columns"], dtype=np.int64)
N = np.array(lat["N_to_Allcock_columns"], dtype=np.int64)
OA = np.array(old["N_to_Allcock_columns"], dtype=np.int64).transpose(1, 0, 2)
L4 = np.stack([-M[:, 1], OA[:, 6], OA[:, 7], OA[:, 8]], axis=1)
assert np.array_equal(ar.mm(ar.mm(ar.bar(L4).transpose(1, 0, 2), AG), L4), ar.chain(4))

Id = np.zeros((14, 14, 2), dtype=np.int64)
Id[:, :, 0] = np.eye(14, dtype=np.int64)
Omega = AZi * ar.e_to_z(ar.mul(Id, np.array([0, 1], dtype=np.int64))) * AZ
assert all(x.q == 1 for x in Omega) and Omega**3 == sp.eye(28)


def columns(x):
    y = AZi * ar.e_to_z(x)
    assert all(z.q == 1 for z in y)
    return y


def reflection(v):
    row = ar.mul(ar.bar(v[:, None, :]), AG).sum(axis=0)
    numerator = 3 * Id + ar.mul(
        ar.mul(v[:, None, :], row[None, :, :]), np.array([-1, 1], dtype=np.int64)
    )
    r = AZi * ar.e_to_z(numerator) * AZ / 3
    assert all(x.q == 1 for x in r)
    assert r**3 == sp.eye(28) and r.T * AQ * r == AQ
    return r


P = sp.eye(28)
for j in range(4):
    P = P * reflection(L4[:, j])
L4z = columns(L4)
assert P**5 * L4z == (sp.eye(28) + Omega) * L4z
assert P**10 * L4z == Omega * L4z
orthogonal = sp.Matrix.hstack(*((L4z.T * AQ).nullspace()))
assert orthogonal.cols == 20
assert (P - sp.eye(28)) * orthogonal == sp.zeros(28, 20)

g = Omega**2 * P**10
assert all(x.q == 1 for x in g) and g.T * AQ * g == AQ
assert g * columns(M) == columns(M)
assert g * L4z == L4z
assert (g - Omega**2) * orthogonal == sp.zeros(28, 20)
full = columns(np.concatenate([M, N], axis=1))
block = full.inv() * g * full
assert block[:4, :4] == sp.eye(4)
assert block[:4, 4:] == sp.zeros(4, 24)
assert block[4:, :4] == sp.zeros(24, 4)
gN = block[4:, 4:]
assert all(x.q == 1 for x in gN)
for row in lat["discriminant_representatives"]:
    vector = sp.Matrix([sp.Rational(x) for x in row])
    assert all(x.q == 1 for x in (gN - sp.eye(24)) * vector)

# The corresponding Coxeter word is a five-cycle to the tenth power.
p = list(range(5))
for j in range(4):
    swap = list(range(5))
    swap[j], swap[j + 1] = swap[j + 1], swap[j]
    p = [p[swap[x]] for x in range(5)]
q = list(range(5))
for _ in range(10):
    q = [p[x] for x in q]
assert q == list(range(5))

out = {
    "verified": True,
    "normal_lattice": "L2",
    "occupied_factor": "L4",
    "scalar_word": "(R1 R2 R3 R4)^10 = omega on L4",
    "actual_compensation": "omega^-1 (R1 R2 R3 R4)^10",
    "fixes_M_pointwise": True,
    "preserves_Allcock_integral_lattice": True,
    "lies_in_N_discriminant_kernel": True,
    "on_occupied_L4": "identity",
    "on_L4_perpendicular": "omega^-1",
    "projective_transverse_action": "omega on L4/L2; identity on external directions",
    "Coxeter_value_of_root_word": "identity",
    "Allcock_integer_matrix": [list(map(int, g.row(j))) for j in range(28)],
    "N_integer_matrix": [list(map(int, gN.row(j))) for j in range(24)],
    "scope": "Actual arithmetic phase compensation. The complete order-72 transverse normalizer is supplied by project 5.",
}
(HERE / "occupied_factor_phase.json").write_text(json.dumps(out, indent=2) + "\n")
print(
    "PASS actual L4/L2 phase: integral Allcock isometry, pointwise L2, trivial discriminant action."
)
print("PASS P^10=omega on L4; Coxeter value 1; transverse projective scalar omega.")
