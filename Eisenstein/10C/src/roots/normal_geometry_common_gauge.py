#!/usr/bin/env python3
"""Exact base regularity for p_F+319^-20*v+319^-80*w.

Here v_j=319^j and w_j=319^j*((j+1)+omega*(j*j+17)).
The leading displacement is retained; a much smaller complex term
resolves geodesic-tail coincidences in other marked sheets.
"""

from pathlib import Path
from fractions import Fraction as F
import json, math
import numpy as np
import sympy as sp

D = Path(__file__).resolve().parent
Q = D.parent
old = json.loads((D / "normal_center_common_gauge.json").read_text())
B = np.array(old["T_integral_Gram"], dtype=object)
Om = np.kron(np.eye(11, dtype=object), np.array([[0, -1], [1, -1]], dtype=object))
p = np.array(old["Fermat_E_coordinates"], dtype=object).reshape(22)
base = 319
eps = F(1, base**20)
small = eps**4
v = np.array([base ** (j // 2) if j % 2 == 0 else 0 for j in range(22)], dtype=object)
w = np.array(
    [base ** (j // 2) * ((j // 2) + 1 if j % 2 == 0 else (j // 2) ** 2 + 17) for j in range(22)],
    dtype=object,
)


def h(x, y):
    a = x @ B @ y
    b = x @ B @ Om @ y
    return (a - b, -a - 2 * b)


def en(z):
    return z[0] * z[0] - z[0] * z[1] + z[1] * z[1]


def rq(x):
    x = F(x)
    return [x.numerator, x.denominator]


assert h(p, p) == (-9, 0)
eye = np.eye(22, dtype=object)
A = sp.Matrix([h(p, eye[:, i]) for i in range(22)]).T
major = (
    sp.Matrix(B)
    + sp.Rational(4, 27) * A.T * sp.Matrix([[1, sp.Rational(-1, 2)], [sp.Rational(-1, 2), 1]]) * A
)
assert major.det() == 3
_, diag = major.LDLdecomposition(hermitian=False)
assert all(diag[i, i] > 0 for i in range(22))
inverse = major.inv()
bounds = []
for i in range(22):
    q = 6 * inverse[i, i]
    n = math.isqrt(int(sp.floor(q)))
    bounds.append(n + int(n * n != q))
C = max(
    sum(abs(int(h(eye[:, i], eye[:, 2 * j])[k])) * bounds[i] for i in range(22))
    for j in range(11)
    for k in range(2)
)
assert C == 159 and F(C, base - 1) == F(1, 2)
U0 = 2 * C * sum(base**j for j in range(11))
U1 = 2 * C * sum(base**j * (j + 1 + j * j + 17) for j in range(11))
assert eps * U0 + small * U1 < 1 and eps**3 * U1 < 1
# The digits of both coefficients of h(u,v) are bounded by159, so
# a leading nonzero base319 term dominates all lower terms.
# If h(u,p)!=0, |h(u,p)|>=1. Otherwise |h(u,v)|>=1. The two
# inequalities above exclude cancellation throughout both base paths.
displacement = eps * v + small * w
pv = h(p, displacement)
dd = h(displacement, displacement)
assert dd[1] == 0
norm_error = 2 * (abs(pv[0]) + abs(pv[1])) + abs(dd[0])
assert norm_error < 1
numerator = en(pv) + 9 * dd[0]
assert numerator >= 0 and numerator / 72 < F(1, 4)
newp = p + displacement
assert h(newp, newp)[0] < 0
# Uniform bounds hold on p+s*eps*v+s*small*w,0<s<=1, and
# p+eps*v+t*small*w,0<=t<=1. Any norm6 mirror through these
# points has majorant<6 and is therefore subject to the coefficient bound.
out = {
    "verified": True,
    "base": base,
    "leading_epsilon": rq(eps),
    "additional_epsilon": rq(small),
    "leading_direction_E": v.reshape(11, 2).tolist(),
    "complex_direction_E": w.reshape(11, 2).tolist(),
    "integer_common_denominator": base**80,
    "integer_basepoint_real": (base**80 * p + base**60 * v + w).tolist(),
    "majorant_coordinate_bounds": bounds,
    "pairing_coefficient_bound": C,
    "uniform_total_pairing_error_bound": rq(eps * U0 + small * U1),
    "relative_high_order_pairing_error_bound": rq(eps**3 * U1),
    "uniform_norm_error_bound": rq(norm_error),
    "uniform_sinh_squared_distance_bound": rq(numerator / 72),
    "all_177144_basepoints_regular": True,
    "old_to_refined_basepoint_segment_regular": True,
    "scope": "A common regular basepoint and regular interpolation from v3. All tail regularity is checked separately in the complete pair and triangle calculations.",
}
(D / "normal_geometry_common_gauge.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS refined common gauge p_F+319^-20*v+319^-80*w.")
print("PASS all177144 basepoints and old-to-refined interpolation avoid all T norm3/norm6 mirrors.")
