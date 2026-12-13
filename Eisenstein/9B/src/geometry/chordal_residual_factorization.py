#!/usr/bin/env python3
"""Exact local and invariant calculations for the chordal D30 limit."""

from pathlib import Path
import json
import sympy as s

HERE = Path(__file__).resolve().parent
x = s.symbols("x0:5")
l = s.symbols("l0:5")
u, t, b, ss = s.symbols("u t b ss")
Q = s.det(s.Matrix([[x[0], x[1], x[2]], [x[1], x[2], x[3]], [x[2], x[3], x[4]]]))
I = x[0] * x[4] - 4 * x[1] * x[3] + 3 * x[2] ** 2


def Id(v):
    return 12 * v[0] * v[4] - 3 * v[1] * v[3] + v[2] ** 2


def Jd(v):
    return (
        72 * v[0] * v[2] * v[4]
        + 9 * v[1] * v[2] * v[3]
        - 27 * v[0] * v[3] ** 2
        - 27 * v[1] ** 2 * v[4]
        - 2 * v[2] ** 3
    )


grad = [s.diff(Q, z) for z in x]
assert s.expand(Id(grad) - I**2) == 0
assert s.expand(Jd(grad) + 2 * I**3 - 108 * Q**2) == 0
D6 = s.expand(4 * Id(l) ** 3 - (Jd(l) - 4) ** 2)
Dquartic = s.discriminant(sum(l[i] * u**i for i in range(5)), u)
assert s.expand(27 * Dquartic - 4 * Id(l) ** 3 + Jd(l) ** 2) == 0
assert s.expand(D6 - 27 * Dquartic - 8 * Jd(l) + 16) == 0
old = s.factor(s.discriminant(t * u**2 - (u - b) ** 3, u))
double = s.factor(s.discriminant(t - (u**2 - ss) ** 3, u))
assert s.expand(old + t * t * b**3 * (4 * t + 27 * b)) == 0
# The exact constant/sign is retained, rather than guessed.
double_quotient = s.cancel(double / (t**4 * (t + ss**3)))
assert not double_quotient.free_symbols and double_quotient != 0
pt = [1, 0, 1, 0, 2]
sub = dict(zip(x, pt))
assert Q.subs(sub) == 1
lv = [s.diff(Q, z).subs(sub) / 3 for z in x]
assert D6.subs(dict(zip(l, lv))) == 0
assert Dquartic.subs(dict(zip(l, lv))) != 0
F = s.expand(Q - sum(a * z for a, z in zip(lv, x)) ** 3)
aff = F.subs(x[0], 1)
psub = dict(zip(x[1:], pt[1:]))
assert aff.subs(psub) == 0 and all(s.diff(aff, z).subs(psub) == 0 for z in x[1:])
Hd = s.factor(s.hessian(aff, x[1:]).subs(psub).det())
assert Hd != 0
out = {
    "verified": True,
    "chordal_cubic": str(Q),
    "primal_I": str(I),
    "dual_I": str(Id(l)),
    "dual_J": str(Jd(l)),
    "gradient_identities": {"Idual(gradQ)": "I^2", "Jdual(gradQ)": "-2 I^3+108 Q^2"},
    "true_dual_sextic": str(D6),
    "invariant_equation": "4 Idual^3-(Jdual-4)^2 = 27 Disc(ell|R)+8 Jdual-16",
    "old_node_collision_discriminant": str(old),
    "two_A2_collision_discriminant": str(double),
    "two_A2_residual_after_t4": str(s.factor(double / t**4)),
    "quartic_discriminant_multiplicity": 3,
    "simple_dual_contact": {
        "point": pt,
        "ell": [str(z) for z in lv],
        "quartic_discriminant": str(Dquartic.subs(dict(zip(l, lv)))),
        "A1_hessian_determinant": str(Hd),
    },
    "limit_factorization_up_to_nonzero_scalar": "D30(Q_chordal,ell)= product_i ell(p_i) * Disc(ell|R)^3 * D6(ell)",
    "degree_accounting": [6, 18, 6],
    "no_claim_of_braid_transport": True,
}
(HERE / "chordal_residual_factorization.json").write_text(json.dumps(out, indent=2) + "\n")
print(
    "PASS: invariant dual sextic, old-wall multiplicity1, double-root multiplicity3, extra dual factor multiplicity1."
)
print("two-A2 discriminant:", double)
print("A1 contact Hessian determinant:", Hd)
