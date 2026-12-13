#!/usr/bin/env python3
"""A certified smooth-curve detour for the first old-HL node access.

The straight access passes very close to an auxiliary critical-value
degeneracy, which is not a singular curve.  An explicit triangle containing
no curve-discriminant point supplies a genuine based homotopy of the
access.  Its two new sides have independent Macaulay infinity certificates.
"""

from pathlib import Path
import json, time
import hl_critical_certificate as C
from hl_node_transport import undyadic, reduce_word
from flint import acb, arb, acb_poly

HERE = Path(__file__).resolve().parent
started = time.time()
prefix = json.loads((HERE / "hl_node_00_access_prefix.json").read_text())
node = json.loads((HERE / "kondo_branch_node_00.json").read_text())
disc = json.loads((HERE / "kondo_pencil_exact_discriminant.json").read_text())
A = undyadic(prefix["current_parameter"])
B = acb(arb("-27/8"), arb("3/8"))
D = undyadic(node["vertices"][1])
triangle = [A, B, D]
orientation = ((B - A).conjugate() * (D - A)).imag
assert orientation > 0 or orientation < 0
roots = acb_poly([int(v) for v in disc["factors"][0]["coefficients"][::-1]]).roots(
    tol=2.0**-150, maxprec=2048
)
assert len(roots) == 34
exclusions = []
for r in roots:
    cross = [
        ((v - u).conjugate() * (r - u)).imag for u, v in zip(triangle, triangle[1:] + triangle[:1])
    ]
    witnesses = (
        [i for i, x in enumerate(cross) if x < 0]
        if orientation > 0
        else [i for i, x in enumerate(cross) if x > 0]
    )
    assert witnesses, ("curve node inside detour triangle", r, cross)
    exclusions.append({"root": str(r), "exterior_edge": witnesses[0]})
data = {
    "verified_smooth_curve_triangle": True,
    "triangle_vertices": [C.dyadic(v) for v in triangle],
    "new_access_edges": [[C.dyadic(A), C.dyadic(B)], [C.dyadic(B), C.dyadic(D)]],
    "curve_discriminant_root_exclusions": exclusions,
    "homotopy": "The triangle is disjoint from all 34 curve-discriminant points; "
    "its two-edge boundary detour is based-homotopic to the original radial tail. "
    "Auxiliary critical-value or leading-cubic degeneracies inside the triangle are not removed curve strata.",
}
(HERE / "hl_node_00_detour_input.json").write_text(json.dumps(data, indent=2) + "\n")
print("PASS smooth-curve detour triangle", flush=True)

C.FAMILY = C.Family(C.md.FAMILY)
C.EXACT_ORIGIN = 5
C.OBSERVER = -(arb(2) ** -80)
current = [[undyadic(z) for z in Z] for Z in prefix["roots"]]
current[5] = [acb(0)] * 4
C.CELLS = prefix["cells"].copy()
C.STATS = prefix["statistics"].copy()
word = [a for cell in C.CELLS for a in cell["braid_B17"]]


def save(T, rr):
    out = {
        "current_parameter": C.dyadic(T),
        "roots": [[C.dyadic(z) for z in Z] for Z in rr],
        "cells": C.CELLS,
        "word": reduce_word([a for cell in C.CELLS for a in cell["braid_B17"]]),
        "statistics": C.STATS,
    }
    (HERE / "hl_node_00_detour_running.json").write_text(json.dumps(out, indent=2) + "\n")


C.CHECKPOINT = save
segments = []
for j, (u, v) in enumerate(zip(triangle, triangle[1:])):
    n = len(C.CELLS)
    current, w = C.track(u, v, current)
    word += w
    segments.append({"index": j, "cells": len(C.CELLS) - n, "word": reduce_word(w)})
    save(v, current)
    print("DETOUR SEGMENT", j, len(C.CELLS) - n, len(w), flush=True)
data.update(
    {
        "verified_finite_critical_transport": True,
        "first_local_endpoint": C.dyadic(D),
        "endpoint_roots": [[C.dyadic(z) for z in Z] for Z in current],
        "complete_access_B17_word": reduce_word(word),
        "segments": segments,
        "cells": C.CELLS,
        "statistics": C.STATS,
        "seconds": time.time() - started,
    }
)
(HERE / "hl_node_00_detour.json").write_text(json.dumps(data, indent=2) + "\n")
print(
    "PASS actual detoured node00 access", len(reduce_word(word)), time.time() - started, flush=True
)
