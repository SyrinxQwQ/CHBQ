#!/usr/bin/env python3
"""Export an exact shape-lemma RUR for the 24 smooth polar points at v=0."""

import json, time
from pathlib import Path
import sympy as s

P = Path(__file__).resolve().parent
start = time.monotonic()
j = json.loads((P / "eight_dual_probe_QQ_v0_sum.json").read_text())
z, a, b, c, d = s.symbols("z a b c d")
vs = (z, a, b, c, d)
G = s.groebner([s.sympify(g) for g in j["groebner_basis"]], *vs, order="grevlex", domain=s.QQ)
print("FGLM start", flush=True)
L = G.fglm("lex")
print("FGLM finished", round(time.monotonic() - start, 3), flush=True)
univ = [g for g in L.polys if g.as_expr().free_symbols <= {d}]
assert len(univ) == 1
pol = s.Poly(univ[0].as_expr(), d, domain=s.QQ).monic()
assert pol.degree() == 24 and s.gcd(pol, pol.diff()).degree() == 0
coords = {d: d}
for x in [z, a, b, c]:
    matches = [
        g.as_expr()
        for g in L.polys
        if x in g.as_expr().free_symbols and g.as_expr().free_symbols <= {x, d}
    ]
    assert len(matches) == 1
    g = s.Poly(matches[0], x)
    assert g.degree() == 1
    coords[x] = s.rem(s.Poly(-g.nth(0) / g.nth(1), d), pol).as_expr()
Q = s.sympify(j["Q"])
C = s.sympify(j["C"])
H = 2 * a + 3 * b + 5 * c + 7 * d


def reduce(expr):
    return s.rem(
        s.Poly(s.expand(expr.subs(coords, simultaneous=True)), d, domain=s.QQ), pol
    ).as_expr()


assert reduce(Q) == reduce(C) == 0
q0, q1 = s.diff(Q, a), s.diff(Q, b)
c0, c1 = s.diff(C, a), s.diff(C, b)
det = reduce(q0 * c1 - q1 * c0)
detinv = s.invert(s.Poly(det, d), pol).as_expr()
lam = reduce((2 * c1 - 3 * c0) * detinv)
mu = reduce((3 * q0 - 2 * q1) * detinv)
for x, coeff in zip([a, b, c, d], [2, 3, 5, 7]):
    assert reduce(coeff - lam * s.diff(Q, x) - mu * s.diff(C, x)) == 0
coords[s.Symbol("lambda")] = lam
coords[s.Symbol("mu")] = mu
coords[s.Symbol("u")] = reduce(H)


def asc(expr):
    pp = s.Poly(expr, d, domain=s.QQ)
    return [str(pp.nth(i)) for i in range(pp.degree() + 1)]


out = {
    "verified": True,
    "parameter": "d",
    "base_v": "0",
    "polynomial_coefficients_ascending": asc(pol.as_expr()),
    "coordinate_order": ["a", "b", "c", "d", "lambda", "mu"],
    "coordinate_coefficients_ascending": {
        str(x): asc(coords[x])
        for x in [a, b, c, d, s.Symbol("lambda"), s.Symbol("mu"), s.Symbol("u")]
    },
    "equations_checked": "Q=C=0 and grad(H0)=lambda grad(Q)+mu grad(C) modulo the squarefree degree24 polynomial.",
    "seconds": time.monotonic() - start,
}
(P / "eight_polar_rur_v0.json").write_text(json.dumps(out, indent=2) + "\n")
print(
    "PASS exact degree24 RUR with six polar coordinates and u.",
    round(out["seconds"], 3),
    flush=True,
)
