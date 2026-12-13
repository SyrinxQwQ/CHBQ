#!/usr/bin/env python3
"""Actual A1+A1 chart and vertical vanishing noose for pencil node00.

The fixed origin is one Morse point.  A second, disjoint Morse point has
critical value beta(t), with a unique simple zero in the isolated node
disc.  Hence the actual two-parameter cubic discriminant has coordinates
u=0 and u=beta(t).  A pencil node noose at u=-delta is the vertical beta
meridian in this genuine local normal-crossing model.  The Maxwell locus
beta=0 is included, not artificially removed or split off in B17.
"""

from pathlib import Path
import json, time
import hl_critical_certificate as C
from hl_node_transport import undyadic, reduce_word, observer_segment
from flint import acb, arb, acb_mat
import sympy as sp

HERE = Path(__file__).resolve().parent
started = time.time()
d = json.loads((HERE / "hl_node_00_detour.json").read_text())
node = json.loads((HERE / "kondo_branch_node_00.json").read_text())
C.FAMILY = C.Family(C.md.FAMILY)
C.EXACT_ORIGIN = 5
C.OBSERVER = -(arb(2) ** -80)
F = C.FAMILY
center = undyadic(node["access"]["center"])
outer = undyadic(d["first_local_endpoint"])
inner = center + (outer - center) * arb(2) ** -20
roots = [[undyadic(v) for v in Z] for Z in d["endpoint_roots"]]
roots[5] = [acb(0)] * 4
roots, extension = C.track(outer, inner, roots)
(HERE / "hl_node_00_local_access.json").write_text(
    json.dumps(
        {
            "outer": C.dyadic(outer),
            "inner": C.dyadic(inner),
            "roots": [[C.dyadic(v) for v in Z] for Z in roots],
            "extension_word": reduce_word(extension),
            "cells": C.CELLS,
            "statistics": C.STATS,
        },
        indent=2,
    )
    + "\n"
)
print("PASS local radial access", len(extension), flush=True)

# Uniform polydisc roots over a full complex parameter disc, not a path.
R = arb(2) ** -20
Zs = F.numerical(roots, inner, center)
assert Zs is not None
df = C.compile_poly(sp.diff(C.md.ft, C.md.t), C.md.t)
chart = []
bvals = []
bder = []
radii = []
for i, Z in enumerate(Zs):
    sep = min(max(abs(Z[k] - ZZ[k]).lower() for k in range(4)) for j, ZZ in enumerate(Zs) if i != j)
    r = sep / 8
    A = F.hess(Z, center).inv()
    # Certify the tiny center enclosure used for beta(center) below.
    tiny_residual = A * acb_mat([[v] for v in F.grad(Z, center)])
    tiny_linear = C.IDENT - A * F.hess(C.box(Z, C.POINT_RADIUS), center)
    assert (
        max(abs(tiny_residual[k, 0]).upper() for k in range(4))
        + C.matrix_norm(tiny_linear) * C.POINT_RADIUS
        < C.POINT_RADIUS
    )
    R0 = C.matrix_norm(C.IDENT - A * F.hess(Z, center))
    nz = sum(C.matrix_norm(A * F.matrix(v, Z, center)) for v in F.hz)
    nzs = sum(C.matrix_norm(A * F.matrix(v, Z, center)) for v in F.hzs)
    nbs = C.matrix_norm(A * F.matrix(F.hs, Z, center))
    correction = A * acb_mat([[v] for v in F.grad(Z, center)])
    dg0 = [C.evaluate(v, Z, center) for v in F.dg]
    dmove = A * acb_mat([[v] for v in dg0])
    move = max(abs(correction[k, 0]).upper() for k in range(4)) + R * max(
        abs(dmove[k, 0]).upper() for k in range(4)
    )
    proposed = 4 * move + 4 * C.POINT_RADIUS
    if proposed < r:
        r = proposed.upper()
    for trial in range(40):
        kappa = R0 + r * nz + R * nbs + r * R * nzs
        if move + kappa * r < r and kappa < arb("1/2"):
            break
        r /= 2
    else:
        raise AssertionError(("no full-disc Morse chart", i))
    assert all(abs(roots[i][k] - Z[k]) + C.POINT_RADIUS < r for k in range(4))
    # The enclosure of beta' is the partial t derivative at its critical point.
    beta = C.evaluate(F.f, C.box(Z, C.POINT_RADIUS), center)
    derivative = C.evaluate(df, C.box(Z, r), center)
    bvals.append(acb(0) if i == 5 else beta)
    bder.append(acb(0) if i == 5 else derivative)
    radii.append(r)
    chart.append(
        {
            "label": i,
            "center": [C.dyadic(v) for v in Z],
            "radius": str(r),
            "Krawczyk_kappa": str(kappa),
            "relative_inclusion_gap": str((r - move - kappa * r) / r),
            "critical_value_at_center": str(beta),
            "critical_value_derivative_over_disk": str(derivative),
        }
    )
for i in range(16):
    for j in range(i):
        assert any(abs(Zs[i][k] - Zs[j][k]) > radii[i] + radii[j] for k in range(4))
vanishing = [i for i in range(16) if i != 5 and abs(bvals[i]) < arb(2) ** -35]
assert len(vanishing) == 1, vanishing
j = vanishing[0]
d0 = C.evaluate(df, C.box(Zs[j], C.POINT_RADIUS), center)
deviation = abs(bder[j] - d0).upper()
assert deviation < abs(d0) / 4
# Rouché on the parameter disc gives one simple beta zero, and the
# derivative disc gives univalence on this whole convex parameter disc.
assert abs(bvals[j]) + R * deviation < R * abs(d0)
for i in range(16):
    if i not in (5, j):
        assert abs(bvals[i]) > R * abs(bder[i]) + arb(2) ** -60
assert abs(bvals[j]) + R * deviation + abs(C.OBSERVER) < R * abs(d0)
product_radius = (R * (abs(d0) - deviation) - abs(bvals[j])).lower() / 4
assert product_radius > 0

# An actual vertical noose at the terminal t, with certified fixed-value
# avoiding tail and a small positive square enclosing only beta_j.
values = [C.evaluate(F.f, C.box(Z, C.POINT_RADIUS), inner) for Z in roots]
values[5] = acb(0)
c = C.mid(values[j])
base = acb(C.OBSERVER)
for exponent in range(4, 100):
    v = (base - c) * arb(2) ** -exponent
    if abs(values[j] - c) * 32 < abs(v) and all(
        abs(z - c) > 32 * abs(v) for k, z in enumerate(values) if k != j
    ):
        break
else:
    raise AssertionError("no isolating vertical square")
vertical_vertices = [base, c + v, c + acb(0, 1) * v, c - v, c - acb(0, 1) * v, c + v, base]
assert all(
    abs(u) < product_radius and abs(u - values[j]) < product_radius for u in vertical_vertices
)
assert abs(C.OBSERVER) + abs(bvals[j]) + abs(inner - center) * abs(bder[j]) < product_radius
vertical_word = []
for u, v in zip(vertical_vertices, vertical_vertices[1:]):
    vertical_word += observer_segment(u, v, values)
assert sum(1 if a > 0 else -1 for a in vertical_word) == 2
out = {
    "verified": True,
    "node_index": 0,
    "origin_HL_label_zero_based": 5,
    "vanishing_critical_point_HL_label_zero_based": j,
    "actual_local_type": "A1+A1 at u=0,t=t_node",
    "full_parameter_disk_center": C.dyadic(center),
    "full_parameter_disk_radius": "2^-20",
    "inner_access_endpoint": C.dyadic(inner),
    "parameter_disk_scope": "Adjoin the exact leading-cubic Macaulay disc certificate; these sixteen disjoint uniform Morse charts then exhaust all finite critical points.",
    "beta_derivative_center": str(d0),
    "beta_derivative_variation_upper": str(deviation),
    "product_punctured_bidisc_radius": str(product_radius),
    "beta_has_unique_simple_zero": True,
    "all_other_nonorigin_values_stay_nonzero": True,
    "Maxwell_argument": "The two-parameter cubic discriminant is u=0 and u=beta(t). "
    "Its local complement is a product of two punctured discs. The pencil "
    "node noose at u=-delta and the vertical beta noose have winding (0,1), "
    "so they are based-homotopic. The Maxwell line beta=0 is included.",
    "uniform_Morse_charts": chart,
    "extension_word_B17": reduce_word(extension),
    "vertical_noose_vertices": [C.dyadic(v) for v in vertical_vertices],
    "vertical_noose_word_B17": reduce_word(vertical_word),
    "full_access_B17_word": reduce_word(d["complete_access_B17_word"] + extension),
    "seconds": time.time() - started,
}
(HERE / "hl_node_00_local_chart.json").write_text(json.dumps(out, indent=2) + "\n")
print(
    "PASS actual A1+A1 local chart, vanishing label",
    j,
    "vertical braid",
    reduce_word(vertical_word),
    flush=True,
)
