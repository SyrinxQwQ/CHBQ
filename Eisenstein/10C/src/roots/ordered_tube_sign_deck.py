#!/usr/bin/env python3
"""Exact arithmetic deck group and based arm equivariance for sign forgetting.

This does not infer a geometric relation from a Gram matrix.  The geometric
commutation corridors are checked separately by v5_sign_transport.py.
"""

from pathlib import Path
import itertools, json
import numpy as np
import sympy as sp

D = Path(__file__).resolve().parent
inc = json.loads((D / "incidence_slice.json").read_text())
sym = json.loads((D / "four_black_symmetry_certificate.json").read_text())
inv = json.loads((D.parent / "root_orbits/root_invariants.json").read_text())


def mul(a, b):
    return np.stack(
        [
            a[..., 0] * b[..., 0] - a[..., 1] * b[..., 1],
            a[..., 0] * b[..., 1] + a[..., 1] * b[..., 0] - a[..., 1] * b[..., 1],
        ],
        axis=-1,
    )


def bar(a):
    return np.stack([a[..., 0] - a[..., 1], -a[..., 1]], axis=-1)


def mm(a, b):
    return mul(a[:, :, None, :], b[None, :, :, :]).sum(axis=1)


def mv(a, b):
    return mul(a, b[None, :, :]).sum(axis=1)


def hp(a, b):
    z = mul(bar(a), b)
    return z[1:].sum(axis=0) - z[0]


AM = np.array(inc["N_to_Allcock_columns"], dtype=np.int64).transpose(1, 0, 2)
H = np.array([[hp(AM[:, i, :], AM[:, j, :]) for j in range(11)] for i in range(11)], dtype=np.int64)
I = np.zeros((11, 11, 2), dtype=np.int64)
I[:, :, 0] = np.eye(11, dtype=np.int64)
# A primitive vector has h-divisor dividing 3: the displayed matrix
# 3 H^-1 is integral over E. This also bounds every sign reflection
# divisor, independently of any finite candidate mirror enumeration.
Hr = np.zeros((22, 22), dtype=np.int64)
for i in range(11):
    for j in range(11):
        a, b = map(int, H[i, j])
        Hr[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = [[a, -b], [b, a - b]]
H3inverse = 3 * sp.Matrix(Hr.tolist()).inv()
assert all(x.q == 1 for x in H3inverse)
assert all(H[i, i, 1] == 0 and H[i, i, 0] % 3 == 0 for i in range(11))
assert all((H[i, j, 0] + H[i, j, 1]) % 3 == 0 for i in range(11) for j in range(11))
rad = np.array(inv["modtheta_radical_basis"], dtype=np.int64).T
assert rad.shape == (11, 3)
Bs = []
reflections = []
for i in range(3):
    b = np.zeros((11, 2), dtype=np.int64)
    b[3 * i] = [2, 0]
    b[3 * i + 1] = [-1, -2]
    b[3 * i + 2] = [-1, 0]
    row = mul(bar(b[:, None, :]), H).sum(axis=0)
    assert not np.any(row % 3)
    assert np.array_equal(mul(row, b).sum(axis=0), [6, 0])
    s = I - mul(b[:, None, :], row[None, :, :] // 3)
    assert np.array_equal(mm(s, s), I)
    assert np.array_equal(mm(mm(bar(s).transpose(1, 0, 2), H), s), H)
    action = (s[:, :, 0] + s[:, :, 1]) % 3
    diag = np.eye(3, dtype=np.int64)
    diag[i, i] = 2
    assert np.array_equal(action @ rad % 3, rad @ diag % 3)
    Bs.append(b)
    reflections.append(
        dict(
            axis=i + 1,
            root=b.tolist(),
            integral_biflection=s.tolist(),
            discriminant_action=diag.tolist(),
        )
    )

# All isometries of -sum x_i^2 are signed permutations: its norm-two
# vectors are exactly the six signed coordinate vectors.
vectors = list(itertools.product(range(3), repeat=3))
norm2 = [v for v in vectors if -sum(x * x for x in v) % 3 == 2]
assert len(norm2) == 6 and all(sum(x != 0 for x in v) == 1 for v in norm2)
O = []
for p in itertools.permutations(range(3)):
    for signs in itertools.product([1, 2], repeat=3):
        m = np.zeros((3, 3), dtype=np.int64)
        for j in range(3):
            m[p[j], j] = signs[j]
        O.append(m)
assert len({tuple(m.flat) for m in O}) == 48
assert all(np.array_equal(m.T @ m % 3, np.eye(3, dtype=np.int64)) for m in O)
signs = {tuple(np.diag(s).flat) for s in itertools.product([1, 2], repeat=3)}
projective_signs = {min(t, tuple((-np.array(t)) % 3)) for t in signs}
assert len(projective_signs) == 4

# The six actual arm permutations fix the negative vector tau, carry
# all normal root vectors without phases, and transport the chosen B_i.
arms = []
for x in sym["all_elements"]:
    if x["black_permutation"][0] != 0:
        continue
    p = x["black_permutation"][1:]
    m = np.array(x["N_Eisenstein_matrix"], dtype=np.int64)
    assert x["fixes_tau_exactly"] is True
    assert all(z["unit"] == [1, 0] for z in x["root_marking"].values())
    for i, b in enumerate(Bs):
        assert np.array_equal(mv(m, b), Bs[p[i] - 1])
    arms.append(
        dict(
            arm_permutation=p,
            normal_point_permutation=x["normal_point_permutation"],
            fixes_tau_exactly=True,
            long_roots_carried_without_units=True,
            matrix=m.tolist(),
        )
    )
assert len(arms) == 6

out = dict(
    verified=True,
    discriminant_form="-x1^2-x2^2-x3^2 over F3",
    integral_three_times_inverse_Gram_real22=np.array(H3inverse.tolist(), dtype=int).tolist(),
    lattice_norms_are_multiples_of_three=True,
    sign_reflection_norms=[3, 6],
    sign_reflection_reason="3H^-1 integral implies primitive h-divisor divides3; integral biflection requires norm divides twice that divisor, so a positive norm in3Z is3 or6. Norm3 must be special; its discriminant reflection is a signed swap.",
    long_biflections=reflections,
    norm_two_vectors=norm2,
    full_orthogonal_group_order=48,
    linear_ordered_sign_quotient_order=8,
    projective_ordered_sign_quotient_order=4,
    projective_ordered_sign_group="C2^3 / diagonal C2 = V4",
    arm_S3=arms,
    scope="Exact arithmetic and strict S3 equivariance. Generic long half-loop topology and the framed-group injection are separate arguments.",
)
(D / "ordered_tube_sign_deck.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS: three integral long biflections act by independent signs on D_N.")
print("PASS: ordered projective deck group V4, full discriminant image signed S3 of order48.")
print("PASS: all six actual arm isometries fix tau and transport B_i with no unit phase.")
