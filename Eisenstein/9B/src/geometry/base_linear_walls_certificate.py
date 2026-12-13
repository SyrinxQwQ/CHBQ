#!/usr/bin/env python3
"""Exact certificate for the ten additional base walls of the six-node chart.

The six fixed nodes alone do not define the six-nodal open locus.  This
certificate displays the extra nodes on the ten coefficient hyperplanes,
and proves that a generic det-chart cubic F=Q-ell^3 remains smooth there.
"""

from pathlib import Path
from itertools import combinations
import json
import sympy as s
import numpy as np
import determinantal_chart_certificate as dc

D = Path(__file__).resolve().parent
x = s.symbols("x0:5")
q = s.symbols("q0:5")
src = D.parent / "presentation/six_node_chart_pencil.json"
data = json.loads(src.read_text())
bs = [s.sympify(z, locals={str(v): v for v in x}) for z in data["five_cubics"]]
Q = s.expand(sum(a * b for a, b in zip(q, bs)))
triples = list(combinations(range(5), 3))
poly = s.Poly(Q, *x)
wall_data = []
for I in triples:
    ex = tuple(int(i in I) for i in range(5))
    c = poly.coeff_monomial(ex)
    pt = tuple(int(i in I) for i in range(5))
    values = [s.expand(s.diff(Q, z).subs(dict(zip(x, pt)))) for z in x]
    expected = [c if i in I else -c for i in range(5)]
    assert all(s.expand(a - b) == 0 for a, b in zip(values, expected))
    wall_data.append(
        {
            "triple": list(I),
            "wall_linear_equation": str(c),
            "additional_node": list(pt),
            "gradient": list(map(str, values)),
        }
    )

params = [1, 2, 4, 7, -9]
Q0 = s.expand(Q.subs(dict(zip(q, params))))
I = (0, 1, 2)
p = (1, 1, 1, 0, 0)
assert s.Poly(Q0, *x).coeff_monomial(x[0] * x[1] * x[2]) == 0
f_aff = Q0.subs(x[0], 1)
H = s.hessian(f_aff, x[1:]).subs(dict(zip(x[1:], p[1:])))
extra_hessian = s.factor(H.det())
assert extra_hessian != 0
fixed_hess = []
for j in range(6):
    if j < 5:
        vs = [z for i, z in enumerate(x) if i != j]
        f = Q0.subs(x[j], 1)
        vals = {z: 0 for z in vs}
    else:
        vs = list(x[:4])
        f = Q0.subs(x[4], 1)
        vals = {z: 1 for z in vs}
    dd = s.factor(s.hessian(f, vs).subs(vals).det())
    assert dd != 0
    fixed_hess.append(str(dd))

ell = sum(x)
F = s.Poly(s.expand(Q0 - ell**3), *x)
fd = {tuple(e): int(c) for e, c in F.terms()}
b6 = dc.mons(6)
b4 = dc.mons(4)
mac = np.array(
    [dc.col(dc.mul(dc.diff(fd, j), {e: 1}), b6) for j in range(5) for e in b4], dtype=np.int64
).T
cert = dc.certify(mac)
assert cert["rank"] == 210

out = {
    "verified": True,
    "ten_wall_identities": wall_data,
    "chosen_parameters": params,
    "Q0": str(Q0),
    "ell": str(ell),
    "F": str(F.as_expr()),
    "six_original_hessian_determinants": fixed_hess,
    "seventh_node": list(p),
    "seventh_hessian_determinant": str(extra_hessian),
    "smooth_F_macaulay_certificate": cert,
    "prime": dc.P,
    "conclusions": [
        "Delta nonzero does not imply that Q has only its six prescribed nodes.",
        "The ten coefficient hyperplanes give ten extra-node degenerations.",
        "The displayed point lies on a generic extra-node wall, but F=Q-ell^3 is smooth over Qbar.",
        "By symmetry and openness, a generic point of each of the ten walls has smooth F for generic ell.",
        "The geometric filling of the wall requires extending the horizontal norm-six Hodge class; it is not a consequence of this rank calculation alone.",
    ],
}
(D / "base_linear_walls_certificate.json").write_text(json.dumps(out, indent=2) + "\n")
print(
    "PASS: all ten gradient identities; six old nodes ordinary; extra seventh node ordinary; F smooth over Qbar."
)
print("Six Hessian determinants:", fixed_hess)
print("Seventh Hessian determinant:", extra_hessian)
