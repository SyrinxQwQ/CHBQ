#!/usr/bin/env python3
"""A smaller, everywhere affine 30-point polar algebra (set cyclic z=1).

The retained dual tangencies have z!=0.  With ell=u*sum(x)+ell0,
subtracting gradient components eliminates u.  Four quadrics and Q=1
have exactly 30 affine points; the six fixed triple points are at infinity.
This algebra is intended for certified low-degree homotopy continuation.
"""

from pathlib import Path
import argparse, itertools, json, time
import sympy as s

P = Path(__file__).resolve().parent
t = time.monotonic()
x = s.symbols("x0:5")
u = s.Symbol("u")
data = json.loads((P / "six_node_chart_pencil.json").read_text())
Q = s.sympify(data["Q"])
a = [1, 3, 7, 11]
b = [2, 5, 13, 23]
ap = argparse.ArgumentParser()
ap.add_argument("--v", default="0")
args = ap.parse_args()
vbase = s.Rational(args.v)
eq = [s.diff(Q, x[i]) - s.diff(Q, x[4]) - 3 * (a[i] + vbase * b[i]) for i in range(4)] + [Q - 1]
print("Polar30 QQ Groebner", flush=True)
gb = s.groebner(eq, *x, order="grevlex", domain=s.QQ)
leading = [tuple(g.LM(order=gb.order).exponents) for g in gb.polys]


def divisible(a, b):
    return all(ai >= bi for ai, bi in zip(a, b))


std = []
for degree in range(20):
    new = []
    for a0 in itertools.product(range(degree + 1), repeat=5):
        if sum(a0) != degree or any(divisible(a0, b0) for b0 in leading):
            continue
        new.append(a0)
    std += new
    if not new:
        break
assert len(std) == 30
bm = [s.prod(z**a0 for z, a0 in zip(x, p)) for p in std]
where = {p: i for i, p in enumerate(std)}


def red(poly):
    out = s.zeros(30, 1)
    for m, c in s.Poly(gb.reduce(s.expand(poly))[1], *x).terms():
        out[where[m]] = c
    return out


upoly = s.diff(Q, x[4]) / 3 - 2
M = s.Matrix.hstack(*[red(upoly * y) for y in bm])
characteristic = s.Poly(M.charpoly(u).as_expr(), u)
target = json.loads((P / "determinantal_dual_plane.json").read_text())
reference = s.Poly(
    sum(s.Integer(c) * u ** m[0] * vbase ** m[1] for m, c in target["terms"]), u
).monic()
assert characteristic == reference
print("Characteristic agrees independent D30", time.monotonic() - t, flush=True)
unit = red(s.Integer(1))
columns = [unit]
for k in range(1, 30):
    columns.append(M * columns[-1])
K = s.Matrix.hstack(*columns)
print("Rational univariate representation solve", flush=True)
rhs = s.Matrix.hstack(*[red(z) for z in x])
solution = K.inv() * rhs
out = {
    "verified": True,
    "v": str(vbase),
    "affine_polar_algebra_dimension": 30,
    "system": [str(e) for e in eq],
    "u_function": str(upoly),
    "standard_monomials": [list(a0) for a0 in std],
    "groebner_basis": [str(g.as_expr()) for g in gb.polys],
    "u_polynomial_coefficients_descending": [str(c) for c in characteristic.all_coeffs()],
    "x_coordinates_as_u_polynomials_ascending": [
        [str(c) for c in solution[:, i]] for i in range(5)
    ],
    "seconds": time.monotonic() - t,
}
name = "determinantal_polar30" if vbase == 0 else "determinantal_polar30_vminus_half"
(P / (name + ".json")).write_text(json.dumps(out, indent=2) + "\n")
print("PASS 30 point exact RUR", out["seconds"], flush=True)
