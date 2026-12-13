#!/usr/bin/env python3
"""Exact all-trace transport of the three ribbons INSIDE the braid eight-ball."""

from transport_arithmetic import *
import time

started = time.monotonic()
q = project([BE[0]])
unitvec = [np.array(u, dtype=object) for u in [(1, 0), (0, 1), (-1, -1), (-1, 0), (0, -1), (1, 1)]]


def equal_line(x, y):
    return any(np.array_equal(x, ar.mul(y, u)) for u in unitvec)


rows = []
failures = []
for kind in [3, 6]:
    cp = HERE / (
        "mixed_ribbon_ordinary_candidates.json"
        if kind == 3
        else "mixed_ribbon_long_candidates.json"
    )
    data = json.loads(cp.read_text())
    for tags, ball in zip(data["transport_triples"], data["balls"]):
        p = project([BE[0]] + [RE[t] for t in tags])
        U = np.array(ball["root_mirrors_real_N"], dtype=object).reshape(-1, 11, 2)
        center = np.array(ball["center_E_N"], dtype=object)
        for tag in tags:
            foot = project([BE[0], RE[tag]])
            vertices = [q, foot, p]
            row = triangle_certificate(vertices, U, center, 3, 20)
            Q = covectors(U)
            z, w = [batchpair(Q, clear(v)) for v in vertices[:2]]
            fixed = []
            feet = []
            bad = []
            for i, (x, y) in enumerate(zip(z, w)):
                if not x.any():
                    assert not y.any()
                    assert kind == 6 and any(equal_line(U[i], BE[j]) for j in [0, 2])
                    fixed.append(i)
                elif not y.any():
                    feet.append(i)
                    if kind != 3 or not equal_line(U[i], RE[tag]):
                        bad.append([i, "unexpected_foot"])
                elif esign(cross(plane(x), plane(y))) == 0 and esign(dot(plane(x), plane(y))) <= 0:
                    bad.append([i, "base_segment_crossing"])
            assert len(fixed) == (2 if kind == 6 else 0)
            assert len(feet) == (1 if kind == 3 else 0)
            row.update(
                {
                    "support_tags": tags,
                    "side": tag,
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
            rows.append(row)
            print(
                "norm",
                kind,
                "support",
                tags,
                "side",
                tag,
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
    "mode": "mixed-seven-ball-ribbon",
    "source_base": "q_B1 = projection of tau9 to B1 perpendicular",
    "target_seven_ball_base": "q_B1_a = projection of tau9 to B1 and a perpendicular",
    "ordinary_and_long_all_trace_triangle_count": len(rows),
    "triangles": rows,
    "failures": failures,
    "seconds": time.monotonic() - started,
}
(HERE / "mixed_ribbon_transport_exact.json").write_text(json.dumps(out, indent=2) + "\n")
assert not failures
print(
    "PASS all mixed-seven-ball ribbon transports, triangles",
    len(rows),
    "seconds",
    round(out["seconds"], 3),
)
