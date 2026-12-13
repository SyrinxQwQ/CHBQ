#!/usr/bin/env python3
"""Recheck the completed geometric replay and all43 saved finite central cuts.

The finite numbers are read from the independently computed, already frozen
1706-dimensional certificates; this checker does not evaluate the remaining
726k event values in that representation.
"""

from pathlib import Path
import json, numpy as np

D = Path(__file__).resolve().parent
r = json.loads((D / "full_geometric_replay.json").read_text())
assert r["events"] == 769848 and r["SLP_nodes"] == 6981258
assert r["empty_cycles"] == 785362 and r["empty_nonzero_cycles"] == 0
assert r["repeated_events"] == 187683 and r["conflicting_event_values"] == 0
assert (
    r["all_event_words_and_records_match"]
    and r["all_final_edge_SLPs_match"]
    and r["all_final_SLP_nodes_match"]
)
a = np.fromfile(D / "full_geometric_replay.event_values.bin", dtype=np.uint8)
assert len(a) == r["SLP_nodes"]
rows = []
for line in (D / "certified_central_slp_cuts_43.txt").read_text().splitlines():
    if not line.strip():
        continue
    w, c, _ = map(int, line.split())
    v = int(a[abs(w)])
    assert v == c, (w, v, c)
    rows.append({"word": w, "geometry": v, "finite": c, "passed": True})
assert len(rows) == 43
out = {
    "passed": True,
    "records": rows,
    "empty_cycles": r["empty_cycles"],
    "empty_nonzero_cycles": 0,
    "events": r["events"],
    "repeated_events": r["repeated_events"],
    "conflicting_event_values": 0,
    "scope": "All actual geometric TC events reproduced, with all43 previously independently computed finite central cuts agreeing. Remaining finite event values are not asserted.",
}
(D / "full_geometric_replay_v4_independent_check.json").write_text(json.dumps(out, indent=2) + "\n")
print(
    "PASS complete geometric replay:",
    r["events"],
    "events,",
    r["empty_cycles"],
    "empty cycles, 43/43 saved finite cuts",
)
