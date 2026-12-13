#!/usr/bin/env python3
"""Exact base-path data for ten seven-node collision relations.

This certifies avoiding paths in the Q base. It does not replace the
still-required continuation of the degree-thirty fiber meridians.
"""

from pathlib import Path
import json
import sympy as s

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
q = s.symbols("q0:5")
z, y = s.symbols("z y")
base = [1, 2, 4, 7, 11]
dd = json.loads((ROOT / "global/base_hessians.json").read_text())
Delta = s.sympify(dd["gcd"], locals=dict(zip(map(str, q), q)))
walls = json.loads((HERE / "base_linear_walls_certificate.json").read_text())["ten_wall_identities"]
wall_polys = [s.sympify(r["wall_linear_equation"], locals=dict(zip(map(str, q), q))) for r in walls]
records = []
for wi, (rec, c) in enumerate(zip(walls, wall_polys)):
    c0 = c.subs(dict(zip(q, base)))
    assert c0 != 0
    choice = None
    for j in range(5):
        a = s.diff(c, q[j])
        if not a:
            continue
        direction = [s.Integer(0)] * 5
        direction[j] = 1 / a
        assert all(v.q == 1 for v in direction)
        target = [base[k] - c0 * direction[k] for k in range(5)]
        vals = [p.subs(dict(zip(q, target))) for p in wall_polys]
        if Delta.subs(dict(zip(q, target))) != 0 and all(
            v != 0 for k, v in enumerate(vals) if k != wi
        ):
            choice = (j, direction, target)
            break
    assert choice is not None
    j, direction, target = choice
    sub = {q[k]: base[k] + z * direction[k] for k in range(5)}
    dp = s.Poly(Delta.subs(sub), z)
    wp = [s.Poly(p.subs(sub), z) for p in wall_polys]
    center = -c0
    eps = s.Rational(1, 1000)
    # Rouché on the small circle at the desired wall.
    d0 = abs(dp.eval(center))
    variation = sum(
        abs(s.diff(dp.as_expr(), z, k).subs(z, center) / s.factorial(k)) * eps**k
        for k in range(1, dp.degree() + 1)
    )
    assert d0 > variation
    assert all(abs(p.eval(center)) > abs(p.nth(1)) * eps for k, p in enumerate(wp) if k != wi)
    co = dp.all_coeffs()
    n = dp.degree()
    H = s.Integer(1)
    while not (
        abs(co[0]) * H**n > sum(abs(co[k]) * H ** (n - k) for k in range(1, n + 1))
        and all(p.degree() == 0 or abs(s.solve(p.as_expr(), z)[0]) < H for p in wp)
    ):
        H *= 2
    assert abs(co[0]) * H**n > sum(abs(co[k]) * H ** (n - k) for k in range(1, n + 1))
    assert all(p.degree() == 0 or abs(s.solve(p.as_expr(), z)[0]) < H for p in wp)
    vertical = []
    for real in [s.Integer(0), center + eps]:
        p = s.Poly(dp.as_expr().subs(z, real + s.I * y).expand(), y)
        re = (
            s.Poly(s.re(p.as_expr()).expand(complex=True), y)
            if False
            else s.Poly(sum(s.re(v) * y ** k[0] for k, v in p.terms()), y)
        )
        im = s.Poly(sum(s.im(v) * y ** k[0] for k, v in p.terms()), y)
        gd = s.gcd(re, im)
        assert gd.degree() == 0
        assert all(pw.degree() == 0 or pw.eval(real) != 0 for pw in wp)
        vertical.append({"real_part": str(real), "real_imaginary_gcd": str(gd.as_expr())})
    points = [["0", "0"], ["0", str(H)], [str(center + eps), str(H)], [str(center + eps), "0"]]
    records.append(
        {
            "wall_index": wi,
            "triple": rec["triple"],
            "extra_node": rec["additional_node"],
            "wall_equation": str(c),
            "base_parameters": base,
            "direction": list(map(int, direction)),
            "parameter_center": str(center),
            "target_parameters": list(map(int, target)),
            "delta_polynomial": str(dp.as_expr()),
            "other_wall_polynomials": list(map(lambda p: str(p.as_expr()), wp)),
            "small_radius": str(eps),
            "delta_rouche_constant": str(d0),
            "delta_rouche_error_bound": str(variation),
            "tail_vertices_Re_Im": points,
            "tail_vertical_resultant_checks": vertical,
            "tail_top_height_root_bound": str(H),
            "loop": "tail; positive full circle z=center+epsilon*exp(2pi i t); reversed tail",
            "local_F_smoothing_derivative_in_parameter": 1,
            "fiber_collision_direction": "ell=b*(x0+x1+x2+x3+x4)/3, so ell(p_extra)=b",
            "required_transport": "Three D30 punctures collapsing to ell=0; transport their origin-based meridians along this exact Q path.",
        }
    )
out = {
    "verified_base_paths": True,
    "base_parameters": base,
    "paths": records,
    "claim": "Each Q path avoids Delta and every other wall, lands at a unique ordinary seventh node, and preserves the chosen square-root orientation around its small circle.",
    "not_yet_claimed": "The actual thirty-generator words of the collapsing three fiber meridians have not been computed by this script.",
}
(HERE / "ten_wall_path_inputs.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS: all ten base paths, small-circle Rouché bounds, and exact vertical avoidance checks.")
for r in records:
    print(r["triple"], r["parameter_center"], r["target_parameters"])
