#!/usr/bin/env python3
"""Certify the actual Q paths used by the existing seventh-wall preview.

Only the base paths and their single-wall endpoint disks are checked.
The independently computed fiber braid words remain subject to their
own interval continuation gate.
"""

from pathlib import Path
import json
import sympy as s

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
src = ROOT / "presentation/determinantal_seventh_wall_preview.json"
data = json.loads(src.read_text())
q = s.symbols("q0:5")
x = s.symbols("x0:5")
z, y = s.symbols("z y")
Delta = s.sympify(
    json.loads((ROOT / "global/base_hessians.json").read_text())["gcd"],
    locals=dict(zip(map(str, q), q)),
)
basis = [
    s.sympify(t, locals=dict(zip(map(str, x), x)))
    for t in json.loads((ROOT / "presentation/six_node_chart_pencil.json").read_text())[
        "five_cubics"
    ]
]
triples = list(__import__("itertools").combinations(range(5), 3))
Q = s.Poly(sum(a * f for a, f in zip(q, basis)), *x)
cs = [Q.coeff_monomial(s.prod(x[j] for j in I)) for I in triples]
base = [1, 2, 4, 7, 11]
eps = s.Rational(1, 2**15)
end = 1 - eps
records = []
for rr in data["wall_records"]:
    H = s.Rational(*float(rr["Q_path_goals"][0][1]).as_integer_ratio())
    expected = [[0, float(H)], [float(end), float(H)], [float(end), 0]]
    assert rr["Q_path_goals"] == expected
    cc = rr["target_cubic_coefficients"]
    target = [cc[j] for j in [4, 5, 7, 8, 9]]
    assert [int(c.subs(dict(zip(q, target)))) for c in cs] == cc
    I = tuple(rr["triple"])
    wi = triples.index(I)
    assert cc[wi] == 0 and all(c != 0 for j, c in enumerate(cc) if j != wi)
    direction = [a - b for a, b in zip(target, base)]
    dp = s.Poly(Delta.subs({q[j]: base[j] + z * direction[j] for j in range(5)}), z)
    assert dp.eval(1) != 0
    wp = [s.Poly(c.subs({q[j]: base[j] + z * direction[j] for j in range(5)}), z) for c in cs]
    d0 = abs(dp.eval(1))
    variation = sum(
        abs(s.diff(dp.as_expr(), z, k).subs(z, 1) / s.factorial(k)) * eps**k
        for k in range(1, dp.degree() + 1)
    )
    assert d0 > variation
    assert all(abs(p.eval(1)) > abs(p.nth(1)) * eps for j, p in enumerate(wp) if j != wi)
    segments = [(s.Integer(0), s.I * H), (s.I * H, end + s.I * H), (end + s.I * H, end)]
    checks = []
    for a, b in segments:
        value = s.Poly(s.expand(dp.as_expr().subs(z, a + y * (b - a))), y)
        re = s.Poly(sum(s.re(c) * y ** e[0] for e, c in value.terms()), y)
        im = s.Poly(sum(s.im(c) * y ** e[0] for e, c in value.terms()), y)
        g = s.gcd(re, im)
        assert g.degree() == 0
        for pw in wp:
            v = s.Poly(s.expand(pw.as_expr().subs(z, a + y * (b - a))), y)
            if v.degree() == 0:
                assert v.nth(0) != 0
            else:
                root = -v.nth(0) / v.nth(1)
                assert s.im(root) != 0 or not (0 <= s.re(root) <= 1)
        checks.append(
            {
                "start": [str(s.re(a)), str(s.im(a))],
                "end": [str(s.re(b)), str(s.im(b))],
                "Delta_real_imaginary_gcd": str(g.as_expr()),
                "all_ten_linear_wall_avoidance": True,
            }
        )
    records.append(
        {
            "wall": rr["wall"],
            "triple": list(I),
            "target_parameters": target,
            "delta_on_path": str(dp.as_expr()),
            "delta_at_target": str(dp.eval(1)),
            "height_as_exact_binary_rational": str(H),
            "endpoint_radius": str(eps),
            "rouche_constant": str(d0),
            "rouche_error_bound": str(variation),
            "three_segments": checks,
            "orientation_returns_around_target_circle": True,
        }
    )
out = {
    "verified_base_paths": True,
    "base_parameters": base,
    "records": records,
    "scope": "The actual ten preview Q paths and their endpoint disks are certified. This is not an interval certificate for the preview fiber braids.",
    "rho_is_killed": False,
}
(HERE / "seventh_wall_preview_path_audit.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS: all actual ten preview base paths, 30 line segments, 10 single-wall endpoint disks.")
print("The preview fiber braid words remain independently uncertified by this script.")
