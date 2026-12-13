#!/usr/bin/env python3
"""Find and exactly certify positive-cusp root words in the eleven mirrors.

Best-first search is only a discovery device. Every reported word is replayed
in the integral lattice. No bounded search is used to assert exhaustion.
"""

from pathlib import Path
import heapq
import json
import time
from functools import lru_cache
import numpy as np
import lattice_basics as m

D = Path(__file__).resolve().parent
data = json.loads((D / "lattice_basics.json").read_text())
keep = data["P_basis_N_indices"]
H = np.array(data["Hermitian_Gram"], dtype=np.int64)
R = np.array(data["nearest_intrinsic_root_N_coordinates"], dtype=np.int64)[:, keep]
tags = data["nearest_intrinsic_root_labels"]
rows = m.mul(m.bar(R[:, :, None, :]), H[None, :, :, :]).sum(axis=1)
units = np.array([[1, 0], [0, 1], [-1, -1], [-1, 0], [0, -1], [1, 1]], dtype=np.int64)


@lru_cache(None)
def normalizing_unit(a, b):
    return min((tuple(m.mul(np.array([a, b]), u)), i) for i, u in enumerate(units))[1]


def canonical(x):
    a, b = x[np.flatnonzero(x.any(axis=1))[0]]
    y = m.mul(x, units[normalizing_unit(int(a), int(b))])
    return tuple(map(int, y.ravel()))


near = {canonical(r): t for r, t in zip(R, tags)}
inc = json.loads(m.source("roots/incidence_slice.json").read_text())
AM = np.array(inc["N_to_Allcock_columns"], dtype=np.int64).transpose(1, 0, 2)[:, keep]
tau0 = np.zeros((14, 2), dtype=np.int64)
tau0[0] = [4, 0]
for name in ["b1", "b2", "b3", "d1", "d2", "d3", "s", "e12", "e13", "e23"]:
    r = np.array(inc["root_columns"][inc["root_labels"].index(name)], dtype=np.int64)
    tau0[np.flatnonzero(r.any(axis=1))] = [1, 0]
row0 = m.mul(m.bar(tau0[:, None, :]), AM)
row0[0] *= -1
row0 = row0.sum(axis=0)
row1 = -AM[0]


def height(x):
    a = m.mul(row0, x).sum(axis=0)
    b = m.mul(row1, x).sum(axis=0)
    A = m.mul(m.bar(a), a) + 3 * m.mul(m.bar(b), b)
    B = m.mul(m.bar(a), b) + m.mul(m.bar(b), a)
    assert A[1] == B[1] == 0
    return int(A[0]), int(B[0])


def reflect(x, i, k):
    hr = m.mul(rows[i], x).sum(axis=0)
    co = m.mul(hr, np.array([-1, 1] if k == 1 else [-2, -1]))
    assert not np.any(co % 3)
    return x + m.mul(R[i], co // 3)


def search(start, limit=50000):
    key = canonical(start)
    paths = {key: None}
    queue = []
    A, B = height(np.array(key, dtype=np.int64).reshape(10, 2))
    heapq.heappush(queue, (A + B * 3**0.5, key))
    count = 0
    while queue and count < limit:
        _, key = heapq.heappop(queue)
        count += 1
        if key in near:
            path = []
            k = key
            while paths[k] is not None:
                previous, i, e = paths[k]
                path.append([tags[i], e])
                k = previous
            path = path[::-1]
            actual = start.copy()
            heights = [height(actual)]
            for tag, e in path:
                actual = reflect(actual, tags.index(tag), e)
                assert np.array_equal(m.hp(actual, actual, H), [3, 0])
                heights.append(height(actual))
            assert canonical(actual) == key
            return {
                "found": True,
                "nodes_popped": count,
                "nodes_discovered": len(paths),
                "start": start.tolist(),
                "successive_reflections": path,
                "terminal_nearest_mirror": near[key],
                "terminal_actual_vector": actual.tolist(),
                "exact_height_pairs": heights,
            }
        x = np.array(key, dtype=np.int64).reshape(10, 2)
        for i in range(len(R)):
            for k in [1, 2]:
                y = reflect(x, i, k)
                ky = canonical(y)
                if ky in paths:
                    continue
                paths[ky] = (key, i, k)
                A, B = height(y)
                heapq.heappush(queue, (A + B * 3**0.5, ky))
    return {"found": False, "nodes_popped": count, "nodes_discovered": len(paths)}


def main():
    started = time.monotonic()
    out = {}
    for name, offset in [("t1", 0), ("t2", 3), ("a13", 2), ("a23", 5), ("a33", 7)]:
        x = np.zeros((10, 2), dtype=np.int64)
        x[offset] = [1, 0]
        if name[0] == "t":
            x[offset + 1] = [-1, -2]
            x[offset + 2] = [-1, 0]
        assert np.array_equal(m.hp(x, x, H), [3, 0])
        rec = search(x)
        out[name] = rec
        print(
            name,
            rec["found"],
            rec["nodes_popped"],
            rec["nodes_discovered"],
            rec.get("successive_reflections"),
            flush=True,
        )
        (D / "cusp_seed_search.json").write_text(
            json.dumps(
                {
                    "roots": out,
                    "seconds": time.monotonic() - started,
                    "scope": "Exact arithmetic reflection words only; no based meridian homotopy is asserted.",
                },
                indent=2,
            )
            + "\n"
        )
    print("Seconds", round(time.monotonic() - started, 3), flush=True)


if __name__ == "__main__":
    main()
