#!/usr/bin/env python3
"""Actual Allcock scalar compensation and the small reflection extensions."""

from pathlib import Path
import itertools, json, math, sys, time
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "nine_b/lattice"))
import lattice_basics as ar

started = time.monotonic()
em = json.loads((HERE / "fi23_ambient_embedding.json").read_text())
pr = json.loads((HERE / "fi23_pair_primitivity.json").read_text())
di = json.loads((HERE / "fi23_discriminant_scalars.json").read_text())
old = json.loads((ROOT / "ten_c/roots/incidence_slice.json").read_text())
OA = np.array(old["N_to_Allcock_columns"], dtype=np.int64).transpose(1, 0, 2)
M = np.array(em["M_to_Allcock_columns"], dtype=np.int64)
NA = np.array(em["N_to_Allcock_columns"], dtype=np.int64)
nu1, nu2, nu3 = [np.array(v, dtype=np.int64) for v in em["old_normal_columns_nu1_nu2_nu3"]]
th = np.array([1, 2], dtype=np.int64)
omega = np.array([0, 1], dtype=np.int64)
beta3 = M[:, 1]
B2 = 2 * OA[:, 3] - ar.mul(OA[:, 4], th) - OA[:, 5]
num = ar.mul(B2 + nu2, -th)
assert not np.any(num % 3)
beta2 = num // 3
L4two = np.stack([-beta2, OA[:, 3], OA[:, 4], OA[:, 5]], axis=1)
L4three = np.stack([-beta3, OA[:, 6], OA[:, 7], OA[:, 8]], axis=1)
AG = np.zeros((14, 14, 2), dtype=np.int64)
AG[:, :, 0] = np.diag([-1] + [1] * 13)
for X in [L4two, L4three]:
    assert np.array_equal(ar.mm(ar.mm(ar.bar(X).transpose(1, 0, 2), AG), X), ar.chain(4))
AZ = sp.Matrix(pr["Allcock_basis_real_columns"])
AZi = AZ.inv()
AQ = sp.Matrix(di["Allcock_even_unimodular_Gram"])
I = np.zeros((14, 14, 2), dtype=np.int64)
I[:, :, 0] = np.eye(14, dtype=np.int64)
Omega = AZi * ar.e_to_z(ar.mul(I, omega)) * AZ
assert all(x.q == 1 for x in Omega) and Omega**3 == sp.eye(28)


def zcol(v):
    return AZi * ar.e_to_z(v)


def reflection(v):
    row = ar.mul(ar.bar(v[:, None, :]), AG).sum(axis=0)
    num = 3 * I + ar.mul(ar.mul(v[:, None, :], row[None, :, :]), np.array([-1, 1], dtype=np.int64))
    T = AZi * ar.e_to_z(num) * AZ / 3
    assert all(x.q == 1 for x in T)
    assert T**3 == sp.eye(28) and T.T * AQ * T == AQ
    return T


def product(matrices):
    z = sp.eye(matrices[0].rows)
    for T in matrices:
        z = z * T
    return z


def smith(vectors):
    Z = zcol(vectors)
    assert all(x.q == 1 for x in Z)
    SN = smith_normal_form(Z, domain=sp.ZZ)
    values = [abs(int(SN[i, i])) for i in range(Z.cols)]
    assert values == [1] * Z.cols
    return values


P2 = product([reflection(L4two[:, i]) for i in range(4)])
P3 = product([reflection(L4three[:, i]) for i in range(4)])
for P, X in [(P2, L4two), (P3, L4three)]:
    Z = zcol(X)
    assert P**5 * Z == (sp.eye(28) + Omega) * Z
    assert P**10 * Z == Omega * Z
    assert P**15 * Z == -Z

full = zcol(np.concatenate([M, NA], axis=1))


def check_fix_M_discriminant(g):
    assert g * zcol(M) == zcol(M)
    assert g.T * AQ * g == AQ and all(x.q == 1 for x in g)
    T = full.inv() * g * full
    assert T[:6, :6] == sp.eye(6)
    assert T[:6, 6:] == sp.zeros(6, 22) and T[6:, :6] == sp.zeros(22, 6)
    gn = T[6:, 6:]
    assert all(x.q == 1 for x in gn)
    for v in di["discriminant_representatives"]:
        x = sp.Matrix([sp.Rational(a) for a in v])
        assert all(a.q == 1 for a in (gn - sp.eye(22)) * x)
    return gn


# Occupied L1 in an L4 factor; the old L2 is a separate factor.
Rminus = np.concatenate([M[:, :2], L4two], axis=1)
snminus = smith(Rminus)
hminus = (reflection(nu3) * reflection(beta3)) ** 3 * P2**15
gminus = -hminus
gminusN = check_fix_M_discriminant(gminus)
Rz = zcol(Rminus)
S = sp.Matrix.hstack(*(Rz.T * AQ).nullspace())
assert S.cols == 16
assert (hminus - sp.eye(28)) * S == sp.zeros(28, 16)
assert (gminus + sp.eye(28)) * S == sp.zeros(28, 16)
perp3 = zcol(OA[:, 3:6])
assert hminus * perp3 == -perp3 and gminus * perp3 == perp3

# Occupied L2 in an L4 factor; the old L1 is separate.
Romega = np.concatenate([L4three, nu2[:, None, :]], axis=1)
snomega = smith(Romega)
homega = P3**10 * reflection(nu2)
gomega = Omega**2 * homega
gomegaN = check_fix_M_discriminant(gomega)
Rz = zcol(Romega)
S = sp.Matrix.hstack(*(Rz.T * AQ).nullspace())
assert S.cols == 18
assert (homega - sp.eye(28)) * S == sp.zeros(28, 18)
assert (gomega - Omega**2) * S == sp.zeros(28, 18)
perp2 = zcol(OA[:, 7:9])
assert homega * perp2 == Omega * perp2 and gomega * perp2 == perp2


# Small groups: exact E-matrix closure, reflection detection by all 2x2
# minors, and generation by the complete set of reflections.
def eye(n):
    X = np.zeros((n, n, 2), dtype=np.int64)
    X[:, :, 0] = np.eye(n, dtype=np.int64)
    return X


def chain_generators(n):
    G = ar.chain(n)
    Id = eye(n)
    result = []
    for i in range(n):
        v = Id[:, i]
        row = ar.mul(ar.bar(v[:, None, :]), G).sum(axis=0)
        num = ar.mul(ar.mul(v[:, None, :], row[None, :, :]), np.array([-1, 1], dtype=np.int64))
        assert not np.any(num % 3)
        result.append(Id + num // 3)
    return result


def closure(gens):
    Id = eye(len(gens[0]))
    seen = {tuple(Id.ravel()): Id}
    todo = [Id]
    for x in todo:
        for y in gens:
            z = ar.mm(x, y)
            key = tuple(z.ravel())
            if key not in seen:
                seen[key] = z
                todo.append(z)
    return todo


def rank_one(T):
    nz = np.argwhere(np.any(T, axis=2))
    if len(nz) == 0:
        return False
    i, j = map(int, nz[0])
    pivot = T[i, j]
    return np.array_equal(ar.mul(T, pivot), ar.mul(T[:, j, None, :], T[None, i, :, :]))


small = []
for n, extra, old_order, new_order, label in [
    (3, np.array([-1, 0], dtype=np.int64), 648, 1296, "L4/L1"),
    (2, omega, 24, 72, "L4/L2"),
]:
    gens = chain_generators(n)
    Id = eye(n)
    base = closure(gens)
    assert len(base) == old_order
    base_reflections = [x for x in base if rank_one(x - Id)]
    base_center = [x for x in base if all(np.array_equal(ar.mm(x, g), ar.mm(g, x)) for g in gens)]
    base_center_order = 3 if n == 3 else 2
    assert len(base_center) == base_center_order
    assert all(np.array_equal(x, ar.mul(Id, x[0, 0])) for x in base_center)
    base_degree_sum = len(base_reflections) + n
    base_degrees = [
        d
        for d in itertools.combinations_with_replacement(
            range(base_center_order, base_degree_sum + 1, base_center_order), n
        )
        if sum(d) == base_degree_sum and math.prod(d) == old_order
    ]
    assert base_degrees == ([(6, 9, 12)] if n == 3 else [(4, 6)])
    group = closure(gens + [ar.mul(Id, extra)])
    assert len(group) == new_order
    refl = [x for x in group if rank_one(x - Id)]
    assert len(closure(refl)) == new_order
    center = [
        x
        for x in group
        if all(np.array_equal(ar.mm(x, g), ar.mm(g, x)) for g in gens + [ar.mul(Id, extra)])
    ]
    assert len(center) == 6
    assert all(np.array_equal(x, ar.mul(Id, x[0, 0])) for x in center)
    degree_sum = len(refl) + n
    possible = [
        d
        for d in itertools.combinations_with_replacement(range(6, degree_sum + 1, 6), n)
        if sum(d) == degree_sum and math.prod(d) == new_order
    ]
    expected = (6, 12, 18) if n == 3 else (6, 12)
    assert possible == [expected]
    eigenvalues = {}
    for r in refl:
        tr = np.diagonal(r[:, :, 0]).sum(), np.diagonal(r[:, :, 1]).sum()
        lam = (int(tr[0]) - (n - 1), int(tr[1]))
        eigenvalues[str(lam)] = eigenvalues.get(str(lam), 0) + 1
    small.append(
        {
            "occupied_type": label,
            "base_root_group_order": old_order,
            "base_reflection_count": len(base_reflections),
            "base_scalar_center_order": base_center_order,
            "base_polynomial_invariant_degrees": base_degrees[0],
            "extended_group_order": new_order,
            "extra_scalar": extra.tolist(),
            "exact_generator_matrices": [g.tolist() for g in gens] + [ar.mul(Id, extra).tolist()],
            "reflection_count": len(refl),
            "reflection_nontrivial_eigenvalue_counts": eigenvalues,
            "generated_by_its_reflections": True,
            "scalar_center_order": 6,
            "invariant_degree_argument": "For a finite complex reflection group, product degrees=order and sum(degrees-1)=reflection count. Scalar center mu6 forces every degree divisible by six. The displayed tuple is the unique possible sorted tuple.",
            "polynomial_invariant_degrees": expected,
        }
    )

out = {
    "verified": True,
    "L4_Coxeter_scalar": "(R1 R2 R3 R4)^5=(1+omega)Id=-omega^2 Id",
    "cases": [
        {
            "occupied_type": "L4/L1",
            "complete_R": "L2+L4",
            "R_Smith": snminus,
            "h_root_word": "(R_nu3 R_beta3)^3 (R_-beta2 R_a21 R_a22 R_a23)^15",
            "g": "-h",
            "fixes_M_pointwise": True,
            "lies_in_N_discriminant_kernel": True,
            "h_on_R_perp": "Id",
            "g_on_R_perp": "-Id",
            "g_on_L1_perp_in_L4": "Id",
            "effective_projective_transverse_action": "-Id on L3",
            "h_local_Coxeter_image": "1 in S3 x S5",
            "g_Allcock_integer_matrix": [list(map(int, gminus.row(i))) for i in range(28)],
            "g_N_integer_matrix": [list(map(int, gminusN.row(i))) for i in range(22)],
        },
        {
            "occupied_type": "L4/L2",
            "complete_R": "L4+L1",
            "R_Smith": snomega,
            "h_root_word": "(R_-beta3 R_a31 R_a32 R_a33)^10 R_nu2",
            "g": "omega^-1 h",
            "fixes_M_pointwise": True,
            "lies_in_N_discriminant_kernel": True,
            "h_on_R_perp": "Id",
            "g_on_R_perp": "omega^-1 Id",
            "g_on_L2_perp_in_L4": "Id",
            "effective_projective_transverse_action": "omega Id on L2",
            "h_local_Coxeter_image": "nu2 in S5 x C2, killed by common normal rigidification",
            "g_Allcock_integer_matrix": [list(map(int, gomega.row(i))) for i in range(28)],
            "g_N_integer_matrix": [list(map(int, gomegaN.row(i))) for i in range(22)],
        },
    ],
    "small_reflection_extensions": small,
    "scope": "Exact arithmetic phase compensation and transverse reflection groups. Identification of the normalized Coxeter completion with a smooth local cover uses the separate invariant/base-change argument.",
    "seconds": time.monotonic() - started,
}
(HERE / "local_phase_compensation.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS actual Allcock phase-compensated isometries fix M pointwise and preserve D(N).")
print("PASS L4/L1 adds projective scalar -1; L4/L2 adds projective scalar omega.")
print(
    "PASS small reflection extensions:",
    [
        (x["extended_group_order"], x["reflection_count"], x["polynomial_invariant_degrees"])
        for x in small
    ],
)
print("seconds", round(out["seconds"], 3))
