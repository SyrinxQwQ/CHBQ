#!/usr/bin/env python3
"""Exact polar probe for a six-A2 K3 section; no pi1 theorem is assumed."""

from pathlib import Path
import argparse, json, time
import sympy as s
from sympy.polys.matrices import DomainMatrix

P = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--prime", type=int, default=101)
ap.add_argument("--v", type=int, default=0)
ap.add_argument("--chart", choices=["e", "sum"], default="sum")
ap.add_argument("--unsaturated", action="store_true")
args = ap.parse_args()
started = time.monotonic()
a, b, c, d, z = s.symbols("a b c d z")
xs = (a, b, c, d)
e = 1 if args.chart == "e" else 1 - a - b - c - d
f = a + 2 * b + 3 * c + 5 * d + 7 * e
Q = s.expand(a * c + b * e + d * f)
C = s.expand(a * d * e + b * c * f)
ell = s.expand(2 * a + 3 * b + 5 * c + 7 * d + args.v * (a - 2 * b + 4 * c - 3 * d))
dQ = [s.diff(Q, x) for x in xs]
dC = [s.diff(C, x) for x in xs]
J = s.Matrix([dQ, dC, [s.diff(ell, x) for x in xs]])
D = s.expand(dQ[0] * dC[1] - dQ[1] * dC[0])
if args.unsaturated:
    from itertools import combinations

    eqs = [Q, C] + [s.expand(J[:, list(ii)].det()) for ii in combinations(range(4), 3)]
    variables = xs
else:
    eqs = [Q, C] + [s.expand(J[:, list(ii)].det()) for ii in [(0, 1, 2), (0, 1, 3)]] + [z * D - 1]
    variables = (z, a, b, c, d)
domain = s.QQ if args.prime == 0 else s.GF(args.prime)
print("Groebner polar start", args.prime, args.v, flush=True)
G = s.groebner(eqs, *variables, order="grevlex", domain=domain)
print("Groebner complete", len(G.polys), round(time.monotonic() - started, 3), flush=True)
assert G.is_zero_dimensional
gens = G.gens
lm = [p.LM(order=G.order).exponents for p in G.polys]


def standard(m):
    return not any(all(x >= y for x, y in zip(m, n)) for n in lm)


zero = (0,) * len(gens)
basis = {zero}
queue = [zero]
for m in queue:
    for i in range(len(gens)):
        n = tuple(v + (j == i) for j, v in enumerate(m))
        if n not in basis and standard(n):
            basis.add(n)
            queue.append(n)
assert len(basis) < 1000
basis = sorted(basis, key=lambda m: (sum(m), m))
idx = {m: i for i, m in enumerate(basis)}


def mon(m):
    return s.prod(x**i for x, i in zip(gens, m))


rows = [[domain.zero] * len(basis) for _ in basis]
for j, m in enumerate(basis):
    rem = s.Poly(G.reduce(ell * mon(m))[1], *gens, domain=domain)
    for n, v in rem.terms():
        rows[idx[n]][j] = domain.convert(v)
DM = DomainMatrix(rows, (len(basis), len(basis)), domain)
coeff = DM.charpoly()
t = s.symbols("t")
poly = s.Poly.from_list([domain.to_sympy(v) for v in coeff], t, domain=domain)
fixed = []
if args.unsaturated:
    assert args.chart == "sum"
    points = [
        (0, 0, 7, 0, -3),
        (1, 0, 0, 0, 0),
        (0, 5, 0, -2, 0),
        (2, -1, 0, 0, 0),
        (0, 0, 5, -3, 0),
        (0, 0, 0, 0, 1),
    ]
    divisor = s.Poly(1, t, domain=domain)
    for point in points:
        value = ell.subs(dict(zip(xs, [s.Rational(x, sum(point)) for x in point[:4]])))
        fixed.append(str(value))
        value = s.Rational(value)
        divvalue = domain.to_sympy(domain.convert(value.p) / domain.convert(value.q))
        divisor *= s.Poly(t - divvalue, t, domain=domain) ** 3
    poly, rem = s.div(poly, divisor)
    assert rem.is_zero and poly.degree() == 24 and len(basis) == 42
assert poly.gcd(poly.diff()).degree() == 0
out = {
    "verified_polar_probe": True,
    "scope": "Critical algebra in one affine chart; projective completeness still required.",
    "prime": args.prime,
    "v": args.v,
    "affine_chart": args.chart,
    "Q": str(Q),
    "C": str(C),
    "height": str(ell),
    "inverted_minor": str(D),
    "algebra_dimension": len(basis),
    "residual_degree": poly.degree(),
    "fixed_node_values": fixed,
    "critical_value_polynomial_coefficients": [str(v) for v in poly.all_coeffs()],
    "squarefree": True,
    "groebner_basis": [str(p.as_expr()) for p in G.polys],
    "standard_monomials": [list(m) for m in basis],
    "seconds": time.monotonic() - started,
}
target = P / (
    "eight_dual_probe_"
    + ("QQ" if args.prime == 0 else str(args.prime))
    + "_v"
    + str(args.v)
    + "_"
    + args.chart
    + ("_unsaturated" if args.unsaturated else "")
    + ".json"
)
target.write_text(json.dumps(out, indent=2) + "\n")
print(
    "PASS critical algebra dimension",
    len(basis),
    "squarefree value polynomial degree",
    poly.degree(),
    flush=True,
)
print("seconds", round(out["seconds"], 3), flush=True)
