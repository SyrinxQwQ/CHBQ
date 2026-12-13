#!/usr/bin/env python3
"""The old-node/new-dual-node collision in one chordal A2 block."""

from pathlib import Path
import sympy as s, json

D = Path(__file__).resolve().parent
u, t, b = s.symbols("u t b")
f = t * u**2 - (u - b) ** 3
disc = s.factor(s.discriminant(f, u))
expected = -(t**2) * b**3 * (4 * t + 27 * b)
assert s.expand(disc - expected) == 0
old = {u: 0, b: 0}
new = {u: s.Rational(8, 27) * t, b: -s.Rational(4, 27) * t}
for pt in [old, new]:
    assert s.expand(f.subs(pt)) == 0
    assert s.expand(s.diff(f, u).subs(pt)) == 0
oldh = s.factor(s.diff(f, u, 2).subs(old))
newh = s.factor(s.diff(f, u, 2).subs(new))
newb = s.factor(s.diff(f, b).subs(new))
assert oldh == 2 * t and newh == -s.Rational(2, 3) * t and newb == s.Rational(16, 27) * t**2
out = {
    "verified": True,
    "core": "v1^2+v2^2+v3^2+t*u^2-(u-b)^3",
    "cubic_discriminant": str(disc),
    "old_wall": "b=0",
    "old_wall_multiplicity": 3,
    "new_wall": "b=-4*t/27",
    "new_wall_multiplicity": 1,
    "old_critical_u": "0",
    "new_critical_u": "8*t/27",
    "old_hessian_along_u": str(oldh),
    "new_hessian_along_u": str(newh),
    "new_transverse_b_derivative": str(newb),
    "conclusion": "For fixed nonzero t, the old moving-cube wall and one ordinary dual-discriminant wall collide to the same A2 at t=b=0.",
    "scope": "This is the analytic normal-form core. Applying it to the global family requires the fixed-node chordal transverse deformation and its marked A2 block.",
}
(D / "chordal_old_new_local.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS:", disc)
print(
    "Old moving cube b=0; new ordinary fiber node b=-4t/27, u=8t/27; both Hessians nonzero for t!=0."
)
