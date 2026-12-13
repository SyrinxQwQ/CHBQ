#!/usr/bin/env python3
"""Diagnostic exact finite fit of the preview presentation to the 693 roots."""

from pathlib import Path
import json, time, itertools, collections
import numpy as np

P = Path(__file__).resolve().parent
t0 = time.monotonic()
d = json.loads((P / "preview_all249_short.json").read_text())
model = json.loads((P / "u6_fischer_action.json").read_text())
perms = np.array(model["root_permutations"], dtype=np.int32) - 1
n = d["generators"]
N = len(perms)
identity = np.arange(N, dtype=np.int32)
commute = perms == identity[None, :]
rr = [list(map(abs, w)) for w in d["relators"]]
pairs = {}
for w in rr:
    if len(w) in (4, 6) and len(set(w)) == 2 and all(w[i] == w[i % 2] for i in range(len(w))):
        pairs[tuple(sorted(set(w)))] = len(w) // 2
std = [i - 1 for i in model["standard_root_indices"]]
assignment = {1: std[1], 2: std[0], 3: std[2], 6: std[5], 7: std[4], 10: std[6]}
for (i, j), m in pairs.items():
    if i in assignment and j in assignment:
        assert bool(commute[assignment[i], assignment[j]]) == (m == 2)


def eval_word(w, ass):
    out = identity.copy()
    for i in w:
        out = perms[ass[i]][out]
    return out


supports = [set(w) for w in rr]
count = 0
solutions = []


def rec(ass):
    global count
    count += 1
    if count % 1000 == 0:
        print("VISITED", count, "assigned", len(ass), "seconds", time.monotonic() - t0, flush=True)
    for w, sup in zip(rr, supports):
        if sup.issubset(ass) and not np.array_equal(eval_word(w, ass), identity):
            return
    if len(ass) == n:
        solutions.append(dict(ass))
        print("SOLUTION", ass, "seconds", time.monotonic() - t0, flush=True)
        return
    opts = []
    for j in range(1, n + 1):
        if j in ass:
            continue
        mask = np.ones(N, dtype=bool)
        for i, r in ass.items():
            m = pairs.get(tuple(sorted((i, j))))
            if m == 2:
                mask &= commute[r]
            elif m == 3:
                mask &= (~commute[r]) | (identity == r)
        candidates = np.flatnonzero(mask).tolist()
        opts.append((len(candidates), j, candidates))
    size, j, candidates = min(opts)
    if len(ass) == 6:
        print("DOMAINS", [(s, j) for s, j, c in opts], flush=True)
    for r in candidates:
        ass[j] = r
        rec(ass)
        del ass[j]


rec(assignment)
out = {
    "verified_finite_fit": bool(solutions),
    "allows_equal_images_in_order_divides_3_constraints": True,
    "exhaustive_with_fixed_standard_E6": True,
    "verified_geometric_source": False,
    "presentation": "preview_all249_short.json",
    "model": "u6_fischer_action.json",
    "fixed_E6_assignment": {str(k): v + 1 for k, v in assignment.items()},
    "solutions": [{str(k): v + 1 for k, v in a.items()} for a in solutions],
    "visited": count,
    "seconds": time.monotonic() - t0,
}
(P / "d24_u6_fit.json").write_text(json.dumps(out, indent=2) + "\n")
print("DONE", len(solutions), "VISITED", count, "SECONDS", out["seconds"], flush=True)
