#!/usr/bin/env python3
"""All 91 standard-node Artin relations with every inherited mirror trace.

The existing T_+ norm-three certificate already excludes all N norm-three
mirrors.  This file adds a complete search of the long-mirror lattice near
the pair triangles, and exact Q(sqrt(3)) tests for every one of them.
"""

import itertools, json
from pathlib import Path
import numpy as np

D = Path(__file__).parent
inc = json.loads((D / "incidence_slice.json").read_text())
grid = json.loads((D / "segre_grid_slice.json").read_text())
long = json.loads((D / "standard_pair_long_candidates.json").read_text())
old = json.loads((D / "tk10_rank2_triangles.json").read_text())
from quadratic_plane import (
    mul,
    bar,
    hp,
    norm,
    sign,
    qm,
    sub,
    cross,
    dot,
    iszero,
    contains_zero,
    plane,
    fm,
    fp,
)

labels = inc["root_labels"]
allambient = np.array(inc["root_columns"], dtype=object)
coords = [0] + [
    next(i for i, z in enumerate(allambient[labels.index(n)]) if any(z))
    for n in grid["ten_point_roots"]
]
R = allambient[:, coords, :]
AM = np.array(inc["N_to_Allcock_columns"], dtype=object).transpose(1, 0, 2)


def ambient(v):
    return mul(AM, np.array(v, dtype=object)[None, :, :]).sum(axis=1)[coords]


U = np.array([ambient(v) for v in long["union_root_columns"]], dtype=object)
assert len(U) == 6 and all(np.array_equal(hp(u, u), [6, 0]) for u in U)
ci = ambient(long["balls"][0]["center_E_N"])
c = np.stack([ci, np.zeros_like(ci)], axis=1)
cc = fp(c, c)
assert np.array_equal(cc[1], [0, 0]) and cc[0, 1] == 0 and cc[0, 0] < 0
tau = np.zeros((11, 2, 2), dtype=object)
tau[0, 0] = [4, 0]
tau[0, 1] = [1, 0]
tau[1:, 0, 0] = 1


def vp(v):
    return np.stack([np.array([hp(u, v[:, k, :]) for u in U]) for k in range(2)], axis=1)


def rv(r, v):
    return np.stack([hp(r, v[:, k, :]) for k in range(2)])


def rm(r, v):
    return np.stack([mul(r, v[k]) for k in range(2)], axis=1)


def radius(v):
    vv = fp(v, v)
    cv = fp(c, v)
    margin = 5 * fm(cc, vv) - 4 * fm(cv, bar(cv))
    assert all(z == 0 for z in margin[:, 1]) and sign(margin[:, 0]) > 0
    return list(map(int, margin[:, 0]))


base_margin = radius(tau)
V0 = vp(6 * tau)
results = []
failures = []
oldpairs = {tuple(z["pair"]): z for z in old["pairs"]}
for i, j in itertools.combinations(range(14), 2):
    r, s = R[i], R[j]
    g = hp(r, s)
    vr, vs = rv(r, tau), rv(s, tau)
    pr = 6 * tau - 2 * rm(r, vr)
    ps = 6 * tau - 2 * rm(s, vs)
    q = (
        6 * tau - rm(r, 3 * vr - mul(g, vs)) - rm(s, 3 * vs - mul(bar(g), vr))
        if g.any()
        else 6 * tau - 2 * rm(r, vr) - 2 * rm(s, vs)
    )
    margins = [radius(v) for v in [pr, ps, q]]
    for v, w in [(tau, pr), (tau, ps), (tau, q), (pr, q), (ps, q)]:
        z = fp(v, w)
        assert all(z[:, 1] == 0) and sign(z[:, 0]) < 0
    Vq = vp(q)
    tri = []
    for side, p in enumerate([pr, ps]):
        Vp = vp(p)
        hits = [
            k for k in range(len(U)) if contains_zero([plane(V0[k]), plane(Vp[k]), plane(Vq[k])])
        ]
        if hits:
            failures.append({"pair": [labels[i], labels[j]], "side": side, "long_hits": hits})
        tri.append(hits)
    oldpair = oldpairs[labels[i], labels[j]]
    assert all(
        set(z) <= set(oldpair["normal_root_indices"]) for z in oldpair["triangle_hit_indices"]
    )
    results.append(
        {
            "pair": [labels[i], labels[j]],
            "relation": "braid" if g.any() else "commute",
            "strict_radius_margin_polynomials": margins,
            "inherited_long_triangle_hits": tri,
        }
    )
assert not failures
out = {
    "scope": "All ambient inherited mirror traces, for the original fourteen standard roots.",
    "pair_count": 91,
    "triangle_count": 182,
    "long_search_lattice": "{u in N:h(u,N) subset 3E}",
    "search_lattice_index": 3**8,
    "long_ellipsoid_bound": 6,
    "covering_ball_sinh_squared_bound": "1/4",
    "complete_long_candidates": len(U),
    "long_candidate_N_columns": long["union_root_columns"],
    "norm3_source": "tk10_rank2_triangles.json (stronger T_+ arrangement)",
    "pairs": results,
    "failures": failures,
    "conclusion": "All 91 based Artin relations survive the addition of every inherited long mirror trace.",
}
(D / "standard_pair_inherited_triangles.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS: 91 pairs, 182 triangles, 6 complete long-mirror candidates; zero extra hits.")
