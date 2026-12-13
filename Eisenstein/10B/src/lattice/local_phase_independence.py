#!/usr/bin/env python3
"""Check both occupied L4 factors simultaneously in the actual Allcock lattice."""

from pathlib import Path
import json, sys
import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "nine_b/lattice"))
import lattice_basics as ar

em = json.loads((HERE / "fi23_ambient_embedding.json").read_text())
pr = json.loads((HERE / "fi23_pair_primitivity.json").read_text())
di = json.loads((HERE / "fi23_discriminant_scalars.json").read_text())
pc = json.loads((HERE / "local_phase_compensation.json").read_text())
old = json.loads((ROOT / "ten_c/roots/incidence_slice.json").read_text())
assert pc["verified"]
AZi = sp.Matrix(pr["Allcock_basis_real_columns"]).inv()
AQ = sp.Matrix(di["Allcock_even_unimodular_Gram"])
OA = np.array(old["N_to_Allcock_columns"], dtype=np.int64).transpose(1, 0, 2)
M = np.array(em["M_to_Allcock_columns"], dtype=np.int64)
nu1, nu2, nu3 = [np.array(v, dtype=np.int64) for v in em["old_normal_columns_nu1_nu2_nu3"]]
theta = np.array([1, 2], dtype=np.int64)
omega = np.array([0, 1], dtype=np.int64)
B2 = 2 * OA[:, 3] - ar.mul(OA[:, 4], theta) - OA[:, 5]
numerator = ar.mul(B2 + nu2, -theta)
assert not np.any(numerator % 3)
beta2 = numerator // 3
L4two = np.stack([-beta2, OA[:, 3], OA[:, 4], OA[:, 5]], axis=1)
L4three = np.stack([-M[:, 1], OA[:, 6], OA[:, 7], OA[:, 8]], axis=1)
IdE = np.zeros((14, 14, 2), dtype=np.int64)
IdE[:, :, 0] = np.eye(14, dtype=np.int64)
Omega = AZi * ar.e_to_z(ar.mul(IdE, omega)) * AZi.inv()


def zcol(X):
    return AZi * ar.e_to_z(X)


gminus = sp.Matrix(pc["cases"][0]["g_Allcock_integer_matrix"])
gomega = sp.Matrix(pc["cases"][1]["g_Allcock_integer_matrix"])
hminus = -gminus
homega = Omega * gomega
assert gminus * gomega == gomega * gminus
assert hminus * homega == homega * hminus
assert gminus * zcol(M) == zcol(M) == gomega * zcol(M)

# The other occupied normal factor has been enlarged to L4 in BOTH tests.
T_L1 = zcol(OA[:, 3:6])
T_L2 = zcol(OA[:, 7:9])
assert hminus * T_L1 == -T_L1
assert hminus * T_L2 == T_L2
assert homega * T_L1 == T_L1
assert homega * T_L2 == Omega * T_L2

R = zcol(np.concatenate([L4two, L4three], axis=1))
assert R.rank() == 16
S = sp.Matrix.hstack(*(R.T * AQ).nullspace())
assert S.cols == 12
assert hminus * S == S == homega * S
assert hminus * zcol(M) == -zcol(M)
assert homega * zcol(M) == Omega * zcol(M)
for g in (gminus, gomega):
    assert all(x.q == 1 for x in g)
    assert g.T * AQ * g == AQ

out = {
    "verified": True,
    "simultaneous_root_factors": "L4 containing selected L1, orthogonal to L4 containing selected L2",
    "all_matrices_are_actual_Allcock_integral_isometries": True,
    "compensated_isometries_fix_M_pointwise": True,
    "compensated_isometries_commute": True,
    "h_minus_on_tangent_L1_factor": "-Id",
    "h_minus_on_tangent_L2_factor": "Id",
    "h_omega_on_tangent_L1_factor": "Id",
    "h_omega_on_tangent_L2_factor": "omega Id",
    "both_h_words_on_common_perpendicular": "Id",
    "common_perpendicular_real_dimension": S.cols,
    "scope": "Exact simultaneous-factor check. The general nonprimitive-root-lattice case follows because the same words are products of actual ambient root reflections, without any lattice direct-sum extension assumption.",
}
(HERE / "local_phase_independence.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS both occupied L4 factors simultaneously: independent transverse phases -1 and omega.")
print(
    "PASS both actual Allcock isometries fix M, commute, and act scalarly on the common perpendicular."
)
