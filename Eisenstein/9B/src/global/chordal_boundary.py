#!/usr/bin/env python3
"""An exact generic Hessian-boundary point and its four A2 singularities.

The singularities and the transversal parameter are certified over QQ.
The program does not replace the separate topological/marking calculation
of the corresponding based meridian.
"""

from pathlib import Path
import json, time
import sympy as s

D = Path(__file__).resolve().parent
start = time.monotonic()
x = s.symbols("x0:5")
y = s.symbols("y0:5")
q = s.symbols("q0:5")
a = s.symbols("a")
data = json.loads((D.parent / "presentation/six_node_chart_pencil.json").read_text())
basis = [s.sympify(f, locals=dict(zip(map(str, x), x))) for f in data["five_cubics"]]


def r(t):
    return s.Matrix([1, t, t * t, t**3, t**4])


parameters = [0, 1, -1, 2, -2]
T = s.Matrix.hstack(*[r(t) for t in parameters])
pinf = s.Matrix([0, 0, 0, 0, 1])
c = T.inv() * pinf
assert all(v != 0 for v in c)
S = T * s.diag(*c)
assert S * s.ones(5, 1) == pinf
chordal = s.det(s.Matrix([[y[0], y[1], y[2]], [y[1], y[2], y[3]], [y[2], y[3], y[4]]]))
Q0 = s.Poly(chordal.subs(dict(zip(y, S * s.Matrix(x))), simultaneous=True), *x)
_, Q0 = Q0.clear_denoms(convert=True)
_, Q0 = Q0.primitive()
Q0 = Q0.as_expr()
generic = s.expand(sum(a * b for a, b in zip(q, basis)))
solution = s.solve(s.Poly(generic - Q0, *x).coeffs(), q)
assert len(solution) == 5 and s.expand(generic.subs(solution) - Q0) == 0
delta = s.sympify(
    json.loads((D / "base_hessians.json").read_text())["gcd"], locals=dict(zip(map(str, q), q))
)
assert delta.subs(solution) == 0
dgradient = [s.diff(delta, v).subs(solution) for v in q]
assert any(dgradient)
# In the original rational-normal-curve coordinates choose ell whose four
# intersections have parameters 3,4,5,6, disjoint from all six marked nodes.
ell_pol = s.Poly(s.prod(a - t for t in [3, 4, 5, 6]), a)
ell_y = sum(ell_pol.nth(i) * y[i] for i in range(5))
ell = s.expand(ell_y.subs(dict(zip(y, S * s.Matrix(x))), simultaneous=True))
F = s.expand(Q0 - ell**3)
records = []
Q1 = sum(a * b for a, b in zip(data["chosen_coefficients"], basis))
direction = dict(zip(q, data["chosen_coefficients"]))
delta_derivative = sum(v * direction[z] for v, z in zip(dgradient, q))
if delta_derivative == 0:
    i = next(i for i, v in enumerate(dgradient) if v != 0)
    Q1 = basis[i]
    direction = {v: int(j == i) for j, v in enumerate(q)}
    delta_derivative = dgradient[i]
for t0 in [3, 4, 5, 6]:
    p = S.inv() * r(t0)
    chart = next(i for i, z in enumerate(p) if z != 0)
    p = p / p[chart]
    vs = [z for i, z in enumerate(x) if i != chart]
    aff = F.subs(x[chart], 1)
    sub = {z: p[i] for i, z in enumerate(x) if i != chart}
    assert aff.subs(sub) == 0
    assert all(s.diff(aff, z).subs(sub) == 0 for z in vs)
    H = s.hessian(aff, vs).subs(sub)
    assert H.rank() == 3
    k = H.nullspace()[0]
    v0 = s.Matrix([sub[z] for z in vs])
    restriction = s.Poly(aff.subs(dict(zip(vs, v0 + a * k)), simultaneous=True), a)
    assert restriction.nth(0) == restriction.nth(1) == restriction.nth(2) == 0
    assert restriction.nth(3) != 0
    q1value = Q1.subs(dict(zip(x, p)))
    assert q1value != 0
    records.append(
        {
            "rational_normal_parameter": t0,
            "projective_point": [str(z) for z in p],
            "affine_chart_nonzero_coordinate": chart,
            "hessian_rank": 3,
            "hessian": [[str(z) for z in row] for row in H.tolist()],
            "kernel": [str(z) for z in k],
            "nonzero_cubic_along_kernel": str(restriction.nth(3)),
            "transversal_smoothing_derivative": str(q1value),
            "type": "A2",
        }
    )
out = {
    "verified": True,
    "six_original_curve_parameters": parameters + ["infinity"],
    "normalizing_matrix": [[str(z) for z in row] for row in S.tolist()],
    "Q0": str(Q0),
    "Q0_coefficients": [str(solution[z]) for z in q],
    "delta_at_Q0": "0",
    "delta_gradient_at_Q0": [str(z) for z in dgradient],
    "delta_smooth_at_Q0": True,
    "ell": str(ell),
    "ell_on_original_curve": str(ell_pol.as_expr()),
    "transversal_Q1": str(Q1),
    "delta_transversal_derivative": str(delta_derivative),
    "four_A2_singularities": records,
    "seconds": time.monotonic() - start,
    "scope": "Four specified A2 germs and a transversal base direction. No global braid word is asserted.",
}
(D / "chordal_boundary.json").write_text(json.dumps(out, indent=2) + "\n")
print(
    "PASS: smooth Delta-boundary point, four A2 germs, nonzero smoothing in every germ", flush=True
)
print("Q0 coefficient vector", out["Q0_coefficients"], flush=True)
print("Delta gradient", out["delta_gradient_at_Q0"], flush=True)
print("elapsed", out["seconds"], flush=True)
