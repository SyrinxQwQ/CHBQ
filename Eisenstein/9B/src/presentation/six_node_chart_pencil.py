#!/usr/bin/env python3
"""Exact affine critical-value pencil in the cyclic determinantal chart.

Six projective points in general position in P4 can be normalized to the
five coordinate points and (1:1:1:1:1).  Cubics singular at them form the
explicit five-dimensional vector space below.  For a generic member Q,
the pencil Q-t*l^3 has six nodes at t=0 and ten further critical values.
This script certifies one pencil.  It does NOT infer the full fundamental
group from this pencil without a separate surjectivity theorem.
"""

from pathlib import Path
import itertools
import json
import time
import sympy as sp

D = Path(__file__).resolve().parent
start = time.monotonic()
x = sp.symbols("x0:5")
triples = list(itertools.combinations(range(5), 3))
incidence = sp.Matrix([[int(i in t) for t in triples] for i in range(5)])
assert incidence.rank() == 5
basis_vectors = incidence.nullspace()
assert len(basis_vectors) == 5
monomials = [sp.prod(x[i] for i in t) for t in triples]
Qbasis = [sp.expand(sum(c * m for c, m in zip(v, monomials))) for v in basis_vectors]
coefficients = [1, 2, 4, 7, 11]
Q = sp.expand(sum(c * q for c, q in zip(coefficients, Qbasis)))
ell = sum(x)
f = sp.Poly(Q.subs(x[4], 1 - sum(x[:4])), *x[:4]).as_expr()
gradient = [sp.diff(f, z) for z in x[:4]]
nodes = [tuple(int(i == j) for i in range(4)) for j in range(5)]
nodes.append((sp.Rational(1, 5),) * 4)
H = sp.hessian(f, x[:4])
hessians = []
for point in nodes:
    substitution = dict(zip(x[:4], point))
    assert f.subs(substitution) == 0
    assert all(g.subs(substitution) == 0 for g in gradient)
    determinant = sp.factor(H.subs(substitution).det())
    assert determinant != 0
    hessians.append(str(determinant))
print("Five-dimensional cubic system and six ordinary affine nodes PASS", flush=True)
print("Computing complete critical algebra over QQ", flush=True)
gb = sp.groebner(gradient, *x[:4], order="grevlex", domain=sp.QQ)
leading = [tuple(g.LM(order=gb.order).exponents) for g in gb.polys]


def divisible(a, b):
    return all(ai >= bi for ai, bi in zip(a, b))


standard = []
for degree in range(17):
    this_degree = []
    for a in itertools.product(range(degree + 1), repeat=4):
        if sum(a) != degree or any(divisible(a, b) for b in leading):
            continue
        this_degree.append(a)
    standard.extend(this_degree)
    if not this_degree:
        break
assert len(standard) == 16, standard
bmon = [sp.prod(z**a for z, a in zip(x[:4], powers)) for powers in standard]
lookup = {a: i for i, a in enumerate(standard)}


def multiplication(poly):
    out = sp.zeros(16)
    for column, b in enumerate(bmon):
        remainder = sp.Poly(gb.reduce(sp.expand(poly * b))[1], *x[:4], domain=sp.QQ)
        for exponent, coefficient in remainder.terms():
            out[lookup[exponent], column] = coefficient
    return out


mf = multiplication(f)
t = sp.Symbol("t")
char = sp.Poly(mf.charpoly(t).as_expr(), t)
assert char.degree() == 16
quotient, remainder = sp.div(char, sp.Poly(t**6, t))
assert remainder.is_zero and quotient.degree() == 10 and quotient.eval(0) != 0
assert sp.gcd(quotient, quotient.diff()).degree() == 0
assert mf.rank() == 10
assert (mf * mf).rank() == 10
denom, numerator = quotient.clear_denoms(convert=True)
content, primitive = numerator.primitive()
assert primitive.LC() > 0
discriminant = int(sp.discriminant(primitive.as_expr(), t))
assert discriminant != 0
isolations = []
for interval, multiplicity in sp.polys.polytools.intervals(primitive, eps=sp.Rational(1, 10**9)):
    isolations.append({"interval": [str(z) for z in interval], "multiplicity": multiplicity})
out = {
    "verified": True,
    "six_projective_points": "e0,e1,e2,e3,e4,(1:1:1:1:1)",
    "all_cubics_singular_at_six_points_dimension": 5,
    "squarefree_monomial_triples": [list(t) for t in triples],
    "five_exact_coefficient_vectors": [[int(c) for c in v] for v in basis_vectors],
    "five_cubics": [str(q) for q in Qbasis],
    "chosen_coefficients": coefficients,
    "Q": str(Q),
    "ell": str(ell),
    "affine_f": str(f),
    "six_affine_nodes": [[str(c) for c in p] for p in nodes],
    "six_nonzero_hessian_determinants": hessians,
    "critical_algebra_dimension": 16,
    "groebner_basis": [str(g.as_expr()) for g in gb.polys],
    "standard_monomial_exponents": [list(a) for a in standard],
    "multiplication_f_rank": 10,
    "multiplication_f_squared_rank": 10,
    "critical_characteristic_polynomial": str(char.as_expr()),
    "nonzero_critical_value_primitive_integer_polynomial": str(primitive.as_expr()),
    "nonzero_critical_value_coefficients": [int(c) for c in primitive.all_coeffs()],
    "nonzero_critical_value_discriminant": str(discriminant),
    "nonzero_critical_values_distinct": True,
    "real_nonzero_critical_value_isolations": isolations,
    "finite_distinct_pencil_singular_values": 11,
    "t0_ordinary_nodes": 6,
    "other_singular_values_one_ordinary_node_each": 10,
    "seconds": time.monotonic() - start,
    "scope": "One exact pencil and its complete affine critical algebra. No assertion of full-chart pi1 generation is made here.",
}
(D / "six_node_chart_pencil.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS: 16 critical points, six at0 and ten distinct nonzero values", flush=True)
print("P10 =", primitive.as_expr(), flush=True)
print("seconds", out["seconds"], flush=True)
