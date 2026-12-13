#!/usr/bin/env python3
"""Small exact algebra used by the determinantal period/chart proof."""

from pathlib import Path
from itertools import combinations, product
from fractions import Fraction
import json
import sympy as s

D = Path(__file__).resolve().parent
y = s.symbols("y0:5")
G = 25 * sum(t**3 for t in y) - sum(y) ** 3
pt = dict(zip(y, [1] * 5))
assert all(s.diff(G, t).subs(pt) == 0 for t in y)
H = s.hessian(G, y).subs(pt)
assert H == 150 * s.eye(5) - 30 * s.ones(5)
assert H.rank() == 4 and H * s.ones(5, 1) == s.zeros(5, 1)
b = [1, 1, 1, 1, 1, -5]
zero_subsets = []
for mask in range(1, 63):
    if sum(b[i] for i in range(6) if mask >> i & 1) == 0:
        zero_subsets.append(mask)
assert not zero_subsets

# The putative generic algebraic H4 lattice has h^2 characteristic.
A = s.Matrix([[3, 0, 0], [0, 4, -2], [0, -2, 4]])
assert A.det() == 36
tests = {}
for p in (2, 3):
    out = []
    for v in product(range(p), repeat=3):
        if v == (0, 0, 0):
            continue
        z = s.Matrix(v) / p
        if any(t.q != 1 for t in A * z):
            continue
        norm = (z.T * A * z)[0]
        degree = (s.Matrix([[1, 0, 0]]) * A * z)[0]
        integral = norm.q == 1
        characteristic = integral and (int(norm) - int(degree)) % 2 == 0
        out.append(
            {
                "numerator": list(v),
                "denominator": p,
                "norm": str(norm),
                "degree": str(degree),
                "integral": integral,
                "compatible_with_characteristic_h_squared": characteristic,
            }
        )
        assert not characteristic
    tests[str(p)] = out
assert len(tests["2"]) == 3 and len(tests["3"]) == 8

src = D.parent / "presentation/six_node_chart_pencil.json"
dd = json.loads(src.read_text())
assert dd["verified"] and dd["critical_algebra_dimension"] == 16
assert dd["t0_ordinary_nodes"] == 6 and dd["other_singular_values_one_ordinary_node_each"] == 10
assert dd["nonzero_critical_values_distinct"]
out = {
    "verified": True,
    "conormal_cubic": str(G),
    "six_weights": b,
    "proper_zero_sum_subsets": zero_subsets,
    "hessian_at_unique_node": [list(map(int, H.row(i))) for i in range(5)],
    "projective_hessian_rank": 4,
    "algebraic_lattice_gram": [list(map(int, A.row(i))) for i in range(3)],
    "determinant": 36,
    "prime_overlattice_tests": tests,
    "all_characteristic_integral_overlattices_excluded": True,
    "scope": "Small algebraic inputs; geometric singular-point uniqueness and the period argument are proved in the companion markdown.",
}
(D / "conormal_and_hodge_certificate.json").write_text(json.dumps(out, indent=2) + "\n")
print(
    "PASS: conormal has unique sign solution and projective Hessian rank4; no compatible prime-index integral Hodge overlattice."
)
