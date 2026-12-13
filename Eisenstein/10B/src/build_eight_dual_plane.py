#!/usr/bin/env python3
"""Interpolate and independently specialize the exact degree-24 dual plane."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess, sys, json, math, time
import sympy as s

P = Path(__file__).resolve().parent
started = time.monotonic()


def run(v):
    target = P / f"eight_dual_probe_QQ_v{v}_sum_unsaturated.json"
    if not target.exists():
        r = subprocess.run(
            [
                sys.executable,
                str(P / "eight_dual_probe.py"),
                "--prime",
                "0",
                "--v",
                str(v),
                "--chart",
                "sum",
                "--unsaturated",
            ],
            capture_output=True,
            text=True,
        )
        if r.returncode:
            raise RuntimeError((v, r.stdout, r.stderr))
    j = json.loads(target.read_text())
    assert j["algebra_dimension"] == 42 and j["residual_degree"] == 24
    print("line", v, "ready", flush=True)
    return v, [s.Rational(c) for c in j["critical_value_polynomial_coefficients"]]


with ThreadPoolExecutor(max_workers=4) as pool:
    lines = dict(pool.map(run, range(27)))
u, v = s.symbols("u v")
expr = 0
for i in range(25):
    vals = [lines[j][i] for j in range(25)]
    differences = []
    while vals:
        differences.append(vals[0])
        vals = [b - a for a, b in zip(vals, vals[1:])]
    # Coefficient of u^(24-i) must have v-degree at most i.
    assert all(x == 0 for x in differences[i + 1 :])
    factor = 1
    cv = 0
    for j, delta in enumerate(differences):
        if j:
            factor = s.expand(factor * (v - j + 1) / j)
        cv += delta * factor
    cv = s.Poly(cv, v)
    assert cv.degree() <= i or cv.is_zero
    assert cv.eval(25) == lines[25][i] and cv.eval(26) == lines[26][i]
    expr += cv.as_expr() * u ** (24 - i)
poly = s.Poly(expr, u, v, domain=s.QQ)
den, poly = poly.clear_denoms(convert=True)
content, poly = poly.primitive()
assert poly.total_degree() == 24
for val in [0, 1]:
    old = json.loads((P / f"eight_dual_probe_QQ_v{val}_sum.json").read_text())
    assert lines[val] == list(map(s.Rational, old["critical_value_polynomial_coefficients"]))
raw = json.loads((P / "eight_dual_probe_QQ_v0_sum.json").read_text())
data = {
    "verified": True,
    "scope": "Exact homogeneous-dual restriction to a specified affine plane; braid relations not yet computed.",
    "degree": 24,
    "degree_u": poly.degree(u),
    "degree_v": poly.degree(v),
    "variables": ["u", "v"],
    "terms": [[list(m), str(c)] for m, c in poly.terms()],
    "polynomial": str(poly.as_expr()),
    "u_leading_coefficient": str(poly.coeff_monomial(u**24)),
    "interpolation_values": list(range(25)),
    "independent_check_values": [25, 26],
    "saturated_polar_crosschecks": [0, 1],
    "fixed_surface_Q": raw["Q"],
    "fixed_surface_C": raw["C"],
    "affine_coordinates": ["a", "b", "c", "d"],
    "affine_chart": "a+b+c+d+e=1",
    "height_H0": "2*a+3*b+5*c+7*d",
    "height_H1": "a-2*b+4*c-3*d",
    "height_convention": "u=H0+v*H1 at a critical point of the fixed surface",
    "seconds": time.monotonic() - started,
}
(P / "eight_dual_plane.json").write_text(json.dumps(data, indent=2) + "\n")
(P / "eight_dual_plane_polynomial.txt").write_text(str(poly.as_expr()) + "\n")
print(
    "PASS exact degree24 plane",
    len(poly.terms()),
    "terms; two independent specializations and two saturated comparisons.",
)
print("seconds", round(data["seconds"], 3))
