#!/usr/bin/env python3
"""Certify that the displayed chordal-boundary F has precisely four A2s.

Ranks in characteristic 101 plus Gotzmann persistence bound the entire
projective Jacobian scheme by length eight. The four characteristic-zero
A2 germs already computed supply that length, excluding any further point.
"""

from pathlib import Path
import itertools, json, time
import sympy as s
from flint import nmod_mat

D = Path(__file__).resolve().parent
start = time.monotonic()
p = 101
d = json.loads((D / "chordal_boundary.json").read_text())
x = s.symbols("x0:5")
dic = dict(zip(map(str, x), x))
Q = s.sympify(d["Q0"], locals=dic)
ell = s.sympify(d["ell"], locals=dic)
F = s.Poly(Q - ell**3, *x)
_, F = F.clear_denoms(convert=True)
gradient = [s.Poly(s.diff(F.as_expr(), v), *x, modulus=p) for v in x]


def mons(total, n=5):
    if n == 1:
        return [(total,)]
    return [(a,) + v for a in range(total + 1) for v in mons(total - a, n - 1)]


def rank_at(degree):
    targets = mons(degree)
    lookup = {a: i for i, a in enumerate(targets)}
    sources = mons(degree - 2)
    nr = 5 * len(sources)
    nc = len(targets)
    rows = []
    for g in gradient:
        for exponent in sources:
            row = [0] * nc
            for e, c in g.terms():
                row[lookup[tuple(a + b for a, b in zip(e, exponent))]] = int(c) % p
            rows.extend(row)
    m = nmod_mat(nr, nc, rows, p)
    r = m.rank()
    return {
        "degree": degree,
        "matrix_shape": [nr, nc],
        "rank_mod_101": r,
        "quotient_hilbert_function": nc - r,
    }


results = [rank_at(k) for k in [8, 9]]
assert all(r["quotient_hilbert_function"] == 8 for r in results), results
# Every already-proved A2 germ contributes projective Jacobian length 2.
assert len(d["four_A2_singularities"]) == 4
assert all(
    a["hessian_rank"] == 3 and s.Rational(a["nonzero_cubic_along_kernel"]) != 0
    for a in d["four_A2_singularities"]
)
out = {
    "verified": True,
    "prime": p,
    "homogeneous_integral_F": str(F.as_expr()),
    "macaulay_results": results,
    "jacobian_ideal_generated_in_degree": 2,
    "gotzmann_input": "H(8)=H(9)=8 and 8^{<8>}=8; hence H(d)=8 for d>=8 in characteristic101",
    "characteristic_zero_upper_bound": "Each rational Macaulay rank is at least its characteristic101 rank, in every degree; hence projective length at most8",
    "characteristic_zero_lower_bound": "Four exact A2 germs give four disjoint local Jacobian schemes of length2",
    "entire_singular_scheme_length": 8,
    "exactly_four_A2_singularities": True,
    "seconds": time.monotonic() - start,
}
(D / "chordal_complete_singular_scheme.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS: complete projective singular scheme consists of exactly four A2 germs", flush=True)
print(results, flush=True)
print("seconds", out["seconds"], flush=True)
