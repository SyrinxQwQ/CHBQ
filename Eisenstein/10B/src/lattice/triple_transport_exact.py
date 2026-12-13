#!/usr/bin/env python3
"""Exact triangles including the missing mixed and recursive orthogonal source paths."""

from transport_arithmetic import *
import time

started = time.monotonic()
jobs = json.loads((HERE / "triple_transport_centers.json").read_text())
unitvec = [np.array(u, dtype=object) for u in [(1, 0), (0, 1), (-1, -1), (-1, 0), (0, -1), (1, 1)]]


def equal_line(x, y):
    return any(np.array_equal(x, ar.mul(y, u)) for u in unitvec)


results = []
failures = []
for kind in [3, 6]:
    cp = HERE / (
        "triple_transport_ordinary_candidates.json"
        if kind == 3
        else "triple_transport_long_candidates.json"
    )
    data = json.loads(cp.read_text())
    assert len(data["balls"]) == len(jobs)
    for job, ball in zip(jobs, data["balls"]):
        U = np.array(ball["root_mirrors_real_N"], dtype=object).reshape(-1, 11, 2)
        center = np.array(ball["center_E_N"], dtype=object)
        expected_fixed = [
            np.array(v, dtype=object)
            for v in job["fixed_ordinary_root_columns" if kind == 3 else "fixed_long_root_columns"]
        ]
        for task in job["triangles"]:
            V = [np.array(v, dtype=object) for v in task["vertices"]]
            target = np.array(task["target_root_column"], dtype=object)
            row = triangle_certificate(V, U, center, 1, 2)
            z, w = [batchpair(covectors(U), v) for v in V[:2]]
            fixed = []
            feet = []
            bad = []
            for i, (x, y) in enumerate(zip(z, w)):
                if not x.any():
                    assert not y.any() and any(equal_line(U[i], r) for r in expected_fixed)
                    fixed.append(i)
                elif not y.any():
                    feet.append(i)
                    if kind != 3 or not equal_line(U[i], target):
                        bad.append([i, "unexpected_foot"])
                elif esign(cross(plane(x), plane(y))) == 0 and esign(dot(plane(x), plane(y))) <= 0:
                    bad.append([i, "base_segment_crossing"])
            assert len(fixed) == len(expected_fixed)
            assert len(feet) == (1 if kind == 3 else 0)
            row.update(
                {
                    "job": job["tags"][0],
                    "side": task["side"],
                    "candidate_norm": kind,
                    "candidate_count": len(U),
                    "normal_containing_triangle_indices": fixed,
                    "target_foot_indices": feet,
                    "bad_boundary": bad,
                    "support_root_columns": [
                        U[i].astype(int).tolist() for i in row["support_indices"]
                    ],
                    "candidate_source": str(cp),
                }
            )
            if row["bad_indices"] or bad:
                failures.append(row)
            results.append(row)
            print(
                "norm",
                kind,
                "job",
                job["tags"][0],
                "side",
                task["side"],
                "candidates",
                len(U),
                "local",
                len(row["support_indices"]),
                "bad",
                len(row["bad_indices"]),
                "boundary_bad",
                len(bad),
                flush=True,
            )
out = {
    "verified": not failures,
    "triangle_count": len(results),
    "triangles": results,
    "failures": failures,
    "seconds": time.monotonic() - started,
}
(HERE / "triple_transport_exact.json").write_text(json.dumps(out, indent=2) + "\n")
assert not failures, [
    (r["job"], r["side"], r["candidate_norm"], r["bad_indices"], r["bad_boundary"])
    for r in failures
]
print("PASS all triple common-source triangles", len(results), "seconds", round(out["seconds"], 3))
