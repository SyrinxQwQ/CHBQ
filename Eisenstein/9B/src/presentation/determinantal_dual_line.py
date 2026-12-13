#!/usr/bin/env python3
"""Exact line in the degree-30 dual hypersurface for a six-nodal cubic.

This is an independent computation from the radial pencil.  In the affine
chart sum(x_i)=1 put z=ell(x).  Tangencies to Q(x)-z^3=0 satisfy
partial_i Q=3*z^2*partial_i ell and Q=z^3.  Multiplication by
u=z-ell_0(x) gives the complete line discriminant.  The six fixed singular
points have algebraic multiplicity 3.  The other 30 points are reduced.
"""

from pathlib import Path
import argparse, itertools, json, time
import sympy as s

P = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--prime", type=int, default=32003)
ap.add_argument("--v", type=int, default=0)
args = ap.parse_args()
t0 = time.monotonic()
data = json.loads((P / "six_node_chart_pencil.json").read_text())
x = s.symbols("x0:4")
z, u = s.symbols("z u")
vs = (*x, z)
f = s.sympify(data["affine_f"])
# ell=ell0+u*sum(x), ell0 restricted to sum(x)=1.
ell0 = 2 + sum((a + args.v * b) * xx for a, b, xx in zip([1, 3, 7, 11], [2, 5, 13, 23], x))
eq = [s.diff(f, xx) - 3 * z * z * s.diff(ell0, xx) for xx in x] + [f - z**3]
domain = s.QQ if args.prime == 0 else s.GF(args.prime)
print("Groebner start", args.prime, args.v, flush=True)
gb = s.groebner(eq, *vs, order="grevlex", domain=domain)
leading = [tuple(g.LM(order=gb.order).exponents) for g in gb.polys]


def divisible(a, b):
    return all(ai >= bi for ai, bi in zip(a, b))


standard = []
for degree in range(20):
    new = []
    for a in itertools.product(range(degree + 1), repeat=5):
        if sum(a) != degree or any(divisible(a, b) for b in leading):
            continue
        new.append(a)
    standard.extend(new)
    if not new:
        break
print("Critical algebra dimension", len(standard), "seconds", time.monotonic() - t0, flush=True)
assert len(standard) == 48
bs = [s.prod(v**a for v, a in zip(vs, p)) for p in standard]
where = {p: i for i, p in enumerate(standard)}
M = s.zeros(48)
for j, b in enumerate(bs):
    rem = s.Poly(gb.reduce(s.expand((z - ell0) * b))[1], *vs, domain=domain)
    for exponent, c in rem.terms():
        M[where[exponent], j] = c
    print("column", j, flush=True) if j % 8 == 0 else None
if args.prime:
    from sympy.polys.matrices import DomainMatrix

    dm = DomainMatrix.from_Matrix(M).convert_to(domain)
    coeff = dm.charpoly()
    poly = s.Poly.from_list([int(c) for c in coeff], u, domain=domain)
else:
    poly = s.Poly(M.charpoly(u).as_expr(), u, domain=domain)
fixed = s.Poly(1, u, domain=domain)
nodes = data["six_affine_nodes"]
nodevalues = []
for p in nodes:
    q = s.expand(-ell0).subs(dict(zip(x, map(s.Rational, p))))
    nodevalues.append(str(q))
    qfield = q if args.prime == 0 else int(q.p) * pow(int(q.q), -1, args.prime) % args.prime
    fixed *= s.Poly(u - qfield, u, domain=domain) ** 3
quot, rem = s.div(poly, fixed)
assert rem.is_zero and quot.degree() == 30
assert s.gcd(quot, quot.diff()).degree() == 0
assert s.gcd(quot, fixed).degree() == 0
out = {
    "verified": True,
    "prime": args.prime,
    "plane_v": args.v,
    "ell0_affine": str(ell0),
    "critical_algebra_dimension": 48,
    "fixed_node_u_values": nodevalues,
    "fixed_node_exponents": 3,
    "residual_degree": 30,
    "residual_squarefree": True,
    "disjoint_from_fixed_nodes": True,
    "line_dual_polynomial_coefficients": [str(c) for c in quot.all_coeffs()],
    "groebner_basis": [str(g.as_expr()) for g in gb.polys],
    "standard_monomials": [list(q) for q in standard],
    "seconds": time.monotonic() - t0,
    "scope": "Exact line discriminant; no full braid-monodromy presentation is inferred.",
}
name = (
    "determinantal_dual_line_" + ("QQ" if args.prime == 0 else str(args.prime)) + "_v" + str(args.v)
)
(P / (name + ".json")).write_text(json.dumps(out, indent=2) + "\n")
print("PASS", name, "seconds", out["seconds"], flush=True)
