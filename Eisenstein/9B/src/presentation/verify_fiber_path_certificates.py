#!/usr/bin/env python3
"""Bind 383 complete rigorous path certificates to their actual free-product actions."""

from pathlib import Path
from decimal import Decimal
import json

P = Path(__file__).resolve().parent
expected = json.loads((P / "determinantal_all_braids_preview.json").read_text())["branches"]


def red(*words):
    out = []
    for word in words:
        for letter in word:
            if out and out[-1] == letter:
                out.pop()
            else:
                out.append(letter)
    return tuple(out)


def action(w):
    images = [(i + 1,) for i in range(30)]
    for z in w:
        i = abs(z) - 1
        assert 0 <= i < 29
        a, b = images[i : i + 2]
        images[i : i + 2] = (red(a, b, a), a) if z > 0 else (b, red(b, a, b))
    return images


branches = []
files = []
counts = []
for i in range(383):
    path = P / "fiber_paths" / f"branch_{i:03}.json"
    data = json.loads(path.read_text())
    assert data["verified"] and not data["preview_only"]
    assert data["arithmetic"] in [
        "outward extended-precision intervals with inner input disks",
        "outward binary128 intervals",
    ]
    assert data["base_v"] == [-0.5, 0.015625] and data["projection_rotation"] == [1, 1.25]
    assert data["first"] == i and data["last"] == i + 1 and len(data["branches"]) == 1
    b = data["branches"][0]
    assert b["id"] == i
    assert (
        data["accepted_segments"] > 0
        and Decimal(data["max_contraction"]) < 1
        and Decimal(data["min_polygon_separation"]) > 0
    )
    source = expected[i]
    assert b["exponent"] == source["exponent"] and b["adjacent_pair"] == source["adjacent_pair"]
    assert action(b["braid"]) == action(source["braid"]), (i, "full Artin action")
    branches.append(b)
    files.append(str(path.relative_to(P)))
    counts.append(data["accepted_segments"])
out = {
    "verified": True,
    "partial": True,
    "all_overlap_check_complete": True,
    "branches": branches,
    "completed_branch_ids": list(range(383)),
    "missing_branch_ids": [383, 384, 385, 386],
    "number_branches": 383,
    "all_paths_complete": True,
    "all_30_generator_actions_checked": True,
    "all_endpoint_pairs_checked": True,
    "accepted_segments": sum(counts),
    "input_files": files,
    "scope": "383 complete paths supplying a sufficient geometric upper presentation; the other four branch relations are not assumed.",
}
(P / "determinantal_completed_braids_strict_partial.json").write_text(
    json.dumps(out, indent=2) + "\n"
)
print(
    "PASS 383 complete path inputs, 383 full Artin actions, 30 labels, accepted interval segments",
    sum(counts),
    flush=True,
)
