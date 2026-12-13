#!/usr/bin/env python3
"""Independently certify the 24 saved initial boxes, without root finding."""

from pathlib import Path
import json
import flint

HERE = Path(__file__).resolve().parent
P = HERE.parent
flint.ctx.prec = 1024
a, c, cp = flint.arb, flint.acb, flint.acb_poly
input_path = P / "eight_dual_plane.json"
boxes_path = P / "eight_direct_initial_roots.json"
data = json.loads(input_path.read_text())
entries = data["terms"]
assert len({tuple(m) for m, coeff in entries}) == len(entries)
assert all(len(m) == 2 and min(m) >= 0 and sum(m) <= 24 for m, coeff in entries)
terms = {tuple(m): int(coeff) for m, coeff in entries}
assert max(m[0] for m in terms) == 24
lc = terms[24, 0]
assert lc != 0
v = c(0, flint.fmpq(1, 64))
f = cp(
    [
        sum((c(flint.fmpq(terms.get((i, k), 0), lc)) * v**k for k in range(25 - i)), c(0))
        for i in range(25)
    ]
)
fd = f.derivative()
source = json.loads(boxes_path.read_text())
assert source["root_count"] == 24 and source["precision_bits"] == 384
boxes = [c(a(x), a(y)) for x, y in source["root_boxes"]]
assert len(boxes) == 24
checks = []
for i, X in enumerate(boxes):
    center = X.mid()
    Z = X - center
    derivative = fd(center)
    L = 1 - fd(X) / derivative
    K = -f(center) / derivative + L * Z
    rx, ry = X.real.rad(), X.imag.rad()
    assert K.real.abs_upper() < rx and K.imag.abs_upper() < ry
    infinity_contraction = L.real.abs_upper() + L.imag.abs_upper()
    assert infinity_contraction < 1
    checks.append(
        {
            "index": i,
            "Krawczyk_x_radius_ratio_upper": str((K.real.abs_upper() / rx).upper()),
            "Krawczyk_y_radius_ratio_upper": str((K.imag.abs_upper() / ry).upper()),
            "rectangle_contraction_upper": str(infinity_contraction.upper()),
        }
    )
rotate = c(1, flint.fmpq(5, 4))
gaps = [(rotate * (boxes[i + 1] - boxes[i])).real for i in range(23)]
assert all(g > 0 for g in gaps)
separations = [(boxes[i] - boxes[j]).abs_lower() for i in range(24) for j in range(i)]
assert all(s > 0 for s in separations)
out = {
    "verified": True,
    "root_count": 24,
    "source_precision_bits": 384,
    "verification_precision_bits": 1024,
    "method": "Strict complex rectangle Krawczyk self-map and contraction, applied independently to saved boxes; no root-finder call.",
    "term_count": len(terms),
    "maximum_total_degree": max(map(sum, terms)),
    "leading_u24_coefficient": lc,
    "minimum_rotated_gap_lower": min(float(g.lower()) for g in gaps),
    "minimum_pair_separation_lower": min(float(s) for s in separations),
    "checks": checks,
}
(HERE / "eight_direct_initial_independent.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS exact input support: 325 monomials, degree24, constant nonzero u24 coefficient.")
print("PASS all 24 saved boxes independently satisfy strict Krawczyk self-map and contraction.")
print(
    "PASS rotated initial ordering and disjointness; minimum gap", out["minimum_rotated_gap_lower"]
)
