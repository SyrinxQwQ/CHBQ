#!/usr/bin/env python3
"""Exact intertwiner: Fi23 centralizer roots <-> F4 Hermitian root lines."""

import json, itertools, time
from pathlib import Path
import numpy as np

P = Path(__file__).resolve().parent
t0 = time.monotonic()
j = json.loads((P / "su6_lift_check.json").read_text())
model = json.loads((P / "u6_fischer_action.json").read_text())
fits = json.loads((P / "d24_u6_fit.json").read_text())["solutions"]
M = np.array([[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]], dtype=np.uint8)
bar = np.array([0, 1, 3, 2], dtype=np.uint8)
H = np.array(j["Hermitian_Gram"], dtype=np.uint8)
I = np.eye(6, dtype=np.uint8)


def mm(A, B):
    return np.bitwise_xor.reduce(M[A[:, :, None], B[None, :, :]], axis=1)


def norm(v):
    return int(np.bitwise_xor.reduce(M[np.bitwise_xor.reduce(M[v[:, None], H], axis=0), bar[v]]))


V = np.array(
    [
        t
        for t in itertools.product(range(4), repeat=6)
        if next((z for z in t if z), 0) == 1 and norm(np.array(t, dtype=np.uint8)) == 0
    ],
    dtype=np.uint8,
)
assert len(V) == 693
where = {tuple(v): i for i, v in enumerate(V)}


def trans(v):
    return I ^ M[v[:, None], np.bitwise_xor.reduce(M[H, bar[v][None, :]], axis=1)[None, :]]


def action(A):
    av = np.bitwise_xor.reduce(M[A[None, :, :], V[:, None, :]], axis=2)
    first = np.argmax(av != 0, axis=1)
    lead = av[np.arange(693), first]
    av = M[bar[lead][:, None], av]
    return np.array([where[tuple(v)] for v in av], dtype=np.int32)


success = []
for fi, f in enumerate(fits):
    pp = (
        np.array([model["root_permutations"][f[str(i)] - 1] for i in range(1, 13)], dtype=np.int32)
        - 1
    )
    for mi, s in enumerate(j["solutions"]):
        mats = [trans(np.array(s["vectors"][str(i)], dtype=np.uint8)) for i in range(1, 13)]
        assert all(
            np.array_equal(mm(bar[A].T, mm(H, A)), H) and np.array_equal(mm(A, A), I) for A in mats
        )
        qq = np.array([action(A) for A in mats], dtype=np.int32)
        old = f["1"] - 1
        new = where[tuple(s["vectors"]["1"])]
        mapping = np.full(693, -1, dtype=np.int32)
        mapping[old] = new
        queue = [old]
        ok = True
        for x in queue:
            for p, q in zip(pp, qq):
                y = int(p[x])
                z = int(q[mapping[x]])
                if mapping[y] < 0:
                    mapping[y] = z
                    queue.append(y)
                elif mapping[y] != z:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            assert len(queue) == 693 and len(set(map(int, mapping))) == 693
            assert all(np.array_equal(mapping[p], q[mapping]) for p, q in zip(pp, qq))
            success.append(
                {
                    "finite_fit": fi,
                    "unitary_fit": mi,
                    "mapping_zero_based": mapping.tolist(),
                    "verified_generator_edges": 12 * 693,
                }
            )
assert success
conjugate = all(
    j["solutions"][1]["vectors"][str(i)]
    == bar[np.array(j["solutions"][0]["vectors"][str(i)], dtype=np.uint8)].tolist()
    for i in range(1, 13)
)
out = {
    "verified": True,
    "root_count": 693,
    "intertwiners": success,
    "two_unitary_fits_interchanged_by_field_conjugation": conjugate,
    "Hermitian_Gram": H.tolist(),
    "seconds": time.monotonic() - t0,
    "scope": "Faithful permutation-conjugacy certificate, independent of any order upper bound on the source presentation.",
}
(P / "unitary_fischer_identification.json").write_text(json.dumps(out, indent=2) + "\n")
print(
    "PASS",
    [(z["finite_fit"], z["unitary_fit"]) for z in success],
    "edges",
    12 * 693,
    "field_conjugate",
    conjugate,
    "seconds",
    out["seconds"],
)
