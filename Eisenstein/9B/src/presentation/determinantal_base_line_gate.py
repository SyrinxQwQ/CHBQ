#!/usr/bin/env python3
"""Record the actual transverse line used for the 30 meridian generators."""

from pathlib import Path
from fractions import Fraction
import json

P = Path(__file__).resolve().parent
d = json.loads((P / "determinantal_dual_plane.json").read_text())
b = json.loads((P / "determinantal_common_base_order.json").read_text())
p = json.loads((P / "determinantal_polar_properness.json").read_text())
assert d["verified"] and d["total_degree"] == d["u_degree"] == 30
top = [int(c) for powers, c in d["terms"] if powers == [30, 0]]
assert len(top) == 1 and top[0] != 0
assert all(sum(powers) <= 30 for powers, c in d["terms"])
assert b["verified"] and b["all_thirty_root_boxes_ordered"]
assert b["v"] == [-0.5, 0.015625] and Fraction(b["minimum_projected_gap"]) > 0
assert p["verified"] and p["affine_polar_length_for_every_v"] == 30
assert p["projective_section_is_smooth"]
out = {
    "verified": True,
    "base_v_exact": "-1/2 + i/64",
    "degree": 30,
    "constant_nonzero_u30_coefficient": str(top[0]),
    "actual_line_has_thirty_distinct_certified_intersections": True,
    "line_at_infinity_avoids_projective_discriminant": True,
    "conclusion": "This actual affine line is transverse to D30 and avoids its singular locus. The affine Lefschetz line theorem gives a surjection of its complement fundamental group onto pi1(C5 minus D30). Only this surjection is used; no isomorphism for the specially chosen two-plane is asserted.",
}
(P / "determinantal_base_line_gate.json").write_text(json.dumps(out, indent=2) + "\n")
print(
    "PASS actual base line: degree30, 30 distinct points, nonzero infinity coefficient", flush=True
)
