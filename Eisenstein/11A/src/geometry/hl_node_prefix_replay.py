#!/usr/bin/env python3
"""Replay every accepted cell of the saved node00 access prefix.

The saved endpoint root centers are not trusted as a monodromy label.
Starting with the certified HL connection endpoint, this program
successively certifies every entire cell and every braid crossing.
"""

from pathlib import Path
import json, time
import hl_critical_certificate as C
from hl_node_transport import undyadic
from flint import acb, arb

HERE = Path(__file__).resolve().parent
started = time.time()
connection = json.loads((HERE / "hl_critical_certificate.json").read_text())
prefix = json.loads((HERE / "hl_node_00_access_prefix.json").read_text())
roots = [[undyadic(v) for v in Z] for Z in connection["target_critical_point_centers"]]
roots[5] = [acb(0)] * 4
C.FAMILY = C.Family(C.md.FAMILY)
C.EXACT_ORIGIN = 5
C.OBSERVER = -(arb(2) ** -80)
point = acb(0, 1)
gap = 1.0
letters = 0
for i, cell in enumerate(prefix["cells"]):
    start, end = undyadic(cell["start"]), undyadic(cell["end"])
    assert start == point
    cert = C.certificate(start, end, roots)
    assert cert is not None, i
    rr, values, g = cert
    word = C.braid(values)
    assert word == cell["braid_B17"], i
    roots = rr
    point = end
    gap = min(gap, g)
    letters += len(word)
    if (i + 1) % 250 == 0:
        print("REPLAY", i + 1, flush=True)
assert point == undyadic(prefix["current_parameter"])
for Z, ZZ in zip(roots, prefix["roots"]):
    assert all(abs(a - undyadic(b)) < 2 * C.POINT_RADIUS for a, b in zip(Z, ZZ))
out = {
    "verified": True,
    "accepted_cells_replayed": len(prefix["cells"]),
    "raw_braid_letters": letters,
    "minimum_Krawczyk_gap": gap,
    "normal_smoothing_band": "All nonorigin values avoid |u|<=2^-80 on every entire cell.",
    "seconds": time.time() - started,
}
(HERE / "hl_node_prefix_replay.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS independent exact prefix replay", len(prefix["cells"]), out["seconds"], flush=True)
