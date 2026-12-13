#!/usr/bin/env python3
"""Independent final-coverage audit; never treats a partial run as complete."""

from pathlib import Path
import json
import time

import numpy as np

D = Path(__file__).resolve().parent
Q = D.parents[1]
ROOT = Q.parent
N = 177144
started = time.monotonic()


complete = json.loads((D / "full_tensor_central_complete_certificate.json").read_text())
assert complete["verified"] is True
assert complete["marks"] == N
assert complete["workers"] == 8
assert complete["finite_geometric_mismatches"] == 0
assert complete["total_instances_checked"] == 264 * N == 46766016


geo = np.memmap(
    D / "full_geometric_cochain.bin", dtype=np.uint8, mode="r", offset=32, shape=(296, N)
)
histogram = np.zeros(4, dtype=np.int64)
kinds = np.zeros(296, dtype=np.int64)
intervals = []
marks_checked = source_checked = local_checked = 0
for i in range(8):
    path = D / f"full_tensor_worker_{i}.json"
    report = json.loads(path.read_text())
    assert report == complete["workers_results"][i]
    lo, hi = N * i // 8, N * (i + 1) // 8
    assert (report["first_mark"], report["last_mark"], report["stride"]) == (lo, hi, 1)
    assert report["passed"] is True
    assert report["marks_checked"] == hi - lo
    assert report["source_instances_checked"] == 248 * (hi - lo)
    assert report["local_instances_checked"] == 16 * (hi - lo)
    assert report["total_instances_checked"] == 264 * (hi - lo)
    assert report["projective27_failures"] == report["finite_geometric_mismatches"] == 0
    expected_histogram = [int(np.count_nonzero(geo[:, lo:hi] == c)) for c in range(4)]
    expected_kinds = np.count_nonzero(geo[:, lo:hi] != 255, axis=1)
    assert report["normal_code_histogram"] == expected_histogram
    assert np.array_equal(report["kind_counts"], expected_kinds)
    histogram += expected_histogram
    kinds += expected_kinds
    intervals.append([lo, hi])
    marks_checked += report["marks_checked"]
    source_checked += report["source_instances_checked"]
    local_checked += report["local_instances_checked"]

assert intervals[0][0] == 0 and intervals[-1][1] == N
assert all(intervals[i][1] == intervals[i + 1][0] for i in range(7))
assert (marks_checked, source_checked, local_checked) == (N, 248 * N, 16 * N)
assert complete["normal_code_histogram"] == histogram.tolist()
assert complete["kind_counts"] == kinds.tolist()
assert np.all(kinds[:248] == N)
assert int(kinds[248:].sum()) == 16 * N
assert int(histogram.sum()) == 264 * N


report = {
    "verified": True,
    "actual_worker_reports_rebound": 8,
    "disjoint_complete_intervals": intervals,
    "marks_checked": marks_checked,
    "source_instances_checked": source_checked,
    "local_instances_checked": local_checked,
    "total_instances_checked": source_checked + local_checked,
    "normal_code_histogram": histogram.tolist(),
    "all296_kind_counts_match_each_worker_geometry": True,
    "finite_geometric_mismatches": 0,
    "seconds": time.monotonic() - started,
}
(D / "full_tensor_completion_independent_audit.json").write_text(
    json.dumps(report, indent=2) + "\n"
)
print(json.dumps(report, indent=2))
