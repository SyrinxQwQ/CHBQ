#!/usr/bin/env python3
"""Exact residual marking index for N inside one cubic index-three overlattice.

D(N)=F3^3 with q=-sum(x_i^2), I=<111>.  Enumerates the entire orthogonal
group, its line and vector stabilizers, and the three relative lifts.  The
finite transformations are lifted by actual block signs/permutations of N.
"""

import contextlib
import io
import itertools
import json
from pathlib import Path

with contextlib.redirect_stdout(io.StringIO()):
    from y333_in_N import (
        E,
        ZERO,
        ONE,
        w,
        th,
        G,
        ee,
        A,
        B,
        C,
        h,
        gramof,
        vadd,
        scale,
        encode_vector,
    )


def matrix_perm(p, s):
    return tuple(tuple((s[j] if i == p[j] else 0) % 3 for j in range(3)) for i in range(3))


def action(m, x):
    return tuple(sum(m[i][j] * x[j] for j in range(3)) % 3 for i in range(3))


def add(x, y, k=1):
    return tuple((a + k * b) % 3 for a, b in zip(x, y))


def normalized(x):
    a = next(t for t in x if t)
    return tuple(t * pow(a, -1, 3) % 3 for t in x)


def sign(p):
    return (-1) ** sum(p[i] > p[j] for i in range(3) for j in range(i + 1, 3))


vectors = list(itertools.product(range(3), repeat=3))
isotropic = {normalized(x) for x in vectors if any(x) and sum(a * a for a in x) % 3 == 0}
assert len(isotropic) == 4
orthogonal = {
    matrix_perm(p, s)
    for p in itertools.permutations(range(3))
    for s in itertools.product([1, -1], repeat=3)
}
assert len(orthogonal) == 48
# This is the entire O3(3): a norm-one column has exactly one nonzero entry.
assert sum(sum(a * a for a in x) % 3 == 1 for x in vectors) == 6
I = (1, 1, 1)
J = (1, 2, 0)
W = (1, 0, 0)
P = [m for m in orthogonal if normalized(action(m, I)) == I]
assert len(P) == 12
quotient = [add(J, I, k) for k in range(3)]


def dt_sign(m):
    image = action(m, J)
    for eps in [1, 2]:
        if image in [tuple((eps * j + k * i) % 3 for j, i in zip(J, I)) for k in range(3)]:
            return eps
    raise AssertionError("not preserving I perp/I")


compatible = [m for m in P if dt_sign(m) == 1]
vector_level = [m for m in compatible if action(m, I) == I]
relative_level = [
    m
    for m in vector_level
    if add(action(m, W), W, -1) in [tuple(k * i % 3 for i in I) for k in range(3)]
]
assert len(compatible) == 6 and len(vector_level) == 3 and len(relative_level) == 1
for p in itertools.permutations(range(3)):
    for s in [1, -1]:
        m = matrix_perm(p, [s] * 3)
        assert dt_sign(m) == (s * sign(p)) % 3

# All 48 actions are actual integral block signed permutations of N.
for p in itertools.permutations(range(3)):
    for s in itertools.product([1, -1], repeat=3):
        columns = [scale(s[i], ee[3 * p[i] + j]) for i in range(3) for j in range(3)] + ee[9:]
        assert gramof(columns, G) == G

# T=N+E(A+B+C)/theta, and xi=A cuts N out of T.
t = scale(ONE / th, vadd(A, B, C))
T_basis = [t] + ee[1:]
assert all((h(A, x, G) / 3).integral() for x in ee)
assert not (h(A, t, G) / 3).integral()
assert (h(A, t, G) / th).integral()
# A_i-A_j give the unique radical line of T/theta T.  Their h-pairings
# with T are divisible by 3; the difference is nonzero modulo theta T.
zeta = vadd(B, scale(-1, A))
assert all((h(zeta, x, G) / 3).integral() for x in T_basis)
# (B-A)/theta has discriminant coordinate (-1,1,0), outside I=T/N.
assert normalized((2, 1, 0)) != I
assert vadd(A, B, C) == scale(th, t)

out = {
    "D_N_form": "q=-(x1^2+x2^2+x3^2) over F3",
    "isotropic_lines": [list(x) for x in sorted(isotropic)],
    "orthogonal_group_order": 48,
    "chosen_cubic_overlattice_line": list(I),
    "linear_stabilizer_order": 12,
    "projective_stabilizer_order": 6,
    "D_T_character": "s*sign(sigma) for s P_sigma",
    "compatible_D_T_kernel_order": 6,
    "after_eta_vector_order": 3,
    "after_relative_lift_order": 1,
    "symplectic_dimension": 10,
    "eta_projective_mark_count": (3**10 - 1) // 2,
    "eta_vector_mark_count": 3**10 - 1,
    "full_projective_discriminant_mark_count": 3 * (3**10 - 1),
    "relative_lifts": ["A1", "A2", "A3"],
    "relative_radical_generator": "A2-A1 mod theta T",
    "xi": encode_vector(A),
    "cubic_glue_numerator": encode_vector(vadd(A, B, C)),
    "cubic_glue_denominator": "theta",
    "finite_stabilizer_matrices": [[list(row) for row in m] for m in P],
    "scope": "These are exact arithmetic discriminant indices; no braid-presentation claim is made.",
}
path = Path(__file__).with_suffix(".json")
path.write_text(json.dumps(out, indent=2) + "\n")
print("O(D_N)=2^3:S3, order 48; four cubic overlattice lines.")
print("One line stabilizer: order 12, or 6 after quotienting scalar -I.")
print("Compatible cubic discriminant lift: S3; eta vector leaves C3; relative lift kills C3.")
print("Mark counts: 29524*6 = 59048*3 = 177144.")
print("All transformations lifted to exact block isometries; all assertions passed.")
print("Wrote", path)
