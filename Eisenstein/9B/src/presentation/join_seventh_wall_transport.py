#!/usr/bin/env python3
"""Join fully written per-wall results after an executor interruption.

A C++ wall object is emitted only AFTER all its transport assertions finish.
The first six objects are complete in the interrupted 0..10 stream, and the
last four are in an independently closed, exit-zero 6..10 run.  Overlapping
completed objects are compared exactly. No incomplete object is accepted.
"""

from pathlib import Path
import json, re

P = Path(__file__).resolve().parent
prefix = P / "determinantal_seventh_wall_transport_0_10.json"
raw = prefix.read_text()
try:
    q = json.loads(raw)
    first = q["walls"]
    primary_complete = True
except json.JSONDecodeError:
    primary_complete = False
    tail = raw.split('"walls":[', 1)[1]
    first = []
    dec = json.JSONDecoder()
    while True:
        tail = tail.lstrip(" \r\n,")
        if not tail.startswith("{"):
            break
        try:
            z, n = dec.raw_decode(tail)
        except json.JSONDecodeError:
            break
        first.append(z)
        tail = tail[n:]
assert [x["wall"] for x in first] == list(range(len(first))) and len(first) >= 6
last = json.loads((P / "determinantal_seventh_wall_transport_6_10.json").read_text())
assert last["verified_transport"] and [x["wall"] for x in last["walls"]] == list(range(6, 10))
for a in first[6:]:
    assert a == last["walls"][a["wall"] - 6]
log = (P / "determinantal_seventh_wall_transport_0_10.out").read_text()
for i in range(6):
    assert re.search(rf"^PASS Qwall {i} braid \d+ segments \d+ failures ", log, re.M)
n = int(re.search(r"^PASS Qwall 5 braid \d+ segments (\d+)", log, re.M)[1])
if primary_complete:
    assert (
        q["verified_transport"]
        and len(first) == 10
        and q["accepted_segments"] == n + last["accepted_segments"]
    )
out = {
    "verified_transport": True,
    "rho_is_killed": False,
    "first": 0,
    "last": 10,
    "walls": first[:6] + last["walls"],
    "accepted_segments": n + last["accepted_segments"],
    "independent_overlap_records_equal": list(range(6, len(first))),
    "primary_full_stream_closed": primary_complete,
    "provenance": (
        "The primary 0..10 stream is fully closed. All four 6..10 wall records equal an independently closed exit-zero run."
        if primary_complete
        else "Six fully emitted/confirmed wall objects plus four independently closed exit-zero wall objects; no incomplete object accepted."
    ),
}
(P / "determinantal_seventh_wall_transport_joined.json").write_text(
    json.dumps(out, indent=2) + "\n"
)
print(
    "PASS all10 completed wall objects; segments",
    out["accepted_segments"],
    "overlaps",
    out["independent_overlap_records_equal"],
    flush=True,
)
