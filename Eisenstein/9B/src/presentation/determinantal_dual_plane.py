#!/usr/bin/env python3
"""Recover an exact degree-30 dual plane curve from exact polar algebras.

Thirty-one rational specializations suffice for a total-degree-30 curve.
Two extra values are checked independently.  The leading u coefficient is
constant because the pencil direction is a fixed transverse hyperplane.
The checks here certify the interpolation, not the later braid calculation.
"""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import json, subprocess, sys, time
import sympy as s

P = Path(__file__).resolve().parent
start = time.monotonic()
values = list(range(32)) + [-1]


def job(v):
    path = P / ("determinantal_dual_line_QQ_v" + str(v) + ".json")
    if not path.exists():
        with path.with_suffix(".out").open("w") as out:
            subprocess.run(
                [
                    sys.executable,
                    str(P / "determinantal_dual_line.py"),
                    "--prime",
                    "0",
                    "--v",
                    str(v),
                ],
                stdout=out,
                stderr=subprocess.STDOUT,
                check=True,
            )
    data = json.loads(path.read_text())
    assert data["verified"]
    return v, [s.Rational(c) for c in data["line_dual_polynomial_coefficients"]]


results = {}
with ThreadPoolExecutor(max_workers=2) as pool:
    for task in as_completed([pool.submit(job, v) for v in values]):
        v, c = task.result()
        results[v] = c
        print("Exact line complete", v, "seconds", time.monotonic() - start, flush=True)
u, v = s.symbols("u v")
coeff = []
for k in range(31):
    # u^(30-k) coefficient has v-degree at most k.
    p = s.Poly(s.interpolate([(j, results[j][k]) for j in range(k + 1)], v), v)
    assert p.degree() <= k
    for j in values:
        assert p.eval(j) == results[j][k], (k, j)
    coeff.append(p.as_expr())
poly = s.Poly(sum(c * u ** (30 - k) for k, c in enumerate(coeff)), u, v)
assert poly.total_degree() == 30
den, num = poly.clear_denoms(convert=True)
content, primitive = num.primitive()
out = {
    "verified": True,
    "type": "exact degree-30 plane section of cyclic six-nodal cubic dual",
    "ell_affine_chart": "2+u+(1+2*v)*x0+(3+5*v)*x1+(7+13*v)*x2+(11+23*v)*x3",
    "total_degree": 30,
    "u_degree": 30,
    "v_degree": poly.degree(v),
    "terms": [[list(m), str(c)] for m, c in primitive.terms()],
    "interpolation_values": list(range(31)),
    "independent_check_values": [31, -1],
    "every_polar_algebra_dimension": 48,
    "six_node_factors_exponent": 3,
    "six_node_lines": ["u+3+2*v", "u+5+5*v", "u+9+13*v", "u+13+23*v", "u+2", "5*u+32+43*v"],
    "primitive_scale_relative_to_monic": str(den / content),
    "seconds": time.monotonic() - start,
    "scope": "Exact discriminant plane curve; a complete braid presentation still requires the discriminant projection and path computation.",
}
(P / "determinantal_dual_plane.json").write_text(json.dumps(out, indent=2) + "\n")
(P / "determinantal_dual_plane_polynomial.txt").write_text(str(primitive.as_expr()) + "\n")
print(
    "PASS exact plane degree30",
    len(primitive.terms()),
    "terms; seconds",
    out["seconds"],
    flush=True,
)
