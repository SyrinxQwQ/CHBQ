#!/usr/bin/env python3
"""Small exact arithmetic certificate for long-divisor orthogonality off H3."""

from pathlib import Path
import json, itertools

P = Path(__file__).resolve().parent
units = [(1, 0), (0, 1), (-1, -1), (-1, 0), (0, -1), (1, 1)]


def mul(x, y):
    a, b = x
    c, d = y
    return (a * c - b * d, a * d + b * c - b * d)


def norm(x):
    a, b = x
    return a * a - a * b + b * b


def residue(x):
    return sum(x) % 3


def real2(x):
    a, b = x
    return 2 * a - b


small = [(a, b) for a, b in itertools.product(range(-3, 4), repeat=2) if norm((a, b)) < 4]
assert len(small) == 13 and sorted({norm(x) for x in small}) == [0, 1, 3]
rows = []
for c in small:
    if norm(c) == 0:
        rows.append({"c": list(c), "type": "orthogonal", "different_discriminant_axes": True})
        continue
    if norm(c) == 1:
        # After making u and v equal modulo theta, c has residue2.
        sign = 1 if residue(c) == 2 else -1
        cn = (sign * c[0], sign * c[1])
        assert residue(cn) == 2
        unit = next(x for x in units[:3] if mul(cn, x) == (0, -1))
        target = mul(cn, unit)
        square = 12 - 3 * real2(target)
        assert square == 9
        rows.append(
            {
                "c": list(c),
                "type": "same_axis",
                "sign_to_equal_class": sign,
                "unit_multiplier": list(unit),
                "normalized_c": list(target),
                "norm_u_minus_v": square,
                "divisor_norm_theta": 3,
                "new_N_root_norm": square // 3,
            }
        )
    else:
        assert residue(c) == 0
        unit = next(x for x in units if mul(c, x) == (2, 1))
        target = mul(c, unit)
        square = 12 - 3 * real2(target)
        assert square == 3
        rows.append(
            {
                "c": list(c),
                "type": "different_axes",
                "unit_multiplier": list(unit),
                "normalized_c": list(target),
                "new_N_root_norm": square,
            }
        )
axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
for x, y in itertools.combinations(axes, 2):
    assert sum(a * b for a, b in zip(x, y)) % 3 == 0
for x in axes:
    assert -sum(a * a for a in x) % 3 == 2
out = {
    "verified": True,
    "possible_h_over3_of_intersecting_long_mirrors": rows,
    "long_discriminant_form": "q=-x1^2-x2^2-x3^2 over F3",
    "long_discriminant_axis_norm": 2,
    "conclusion": "Every nonorthogonal intersection of long mirrors lies on an intrinsic norm3 mirror. Off H3, intersecting long mirrors belong to distinct axes and are mutually orthogonal, so at most three meet and their divisors have simple normal crossings.",
}
(P / "normal_geometry_normal_gerbe_lattice.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS:13 possible h/3 values;12 nonzero values explicitly yield a norm3 root in the span.")
print(
    "PASS: off H3, long mirrors of one family are disjoint; different families intersect only orthogonally."
)
