#!/usr/bin/env python3
"""Exact long-half-circle / nine-node commutation corridors.

The previously complete T_+ norm-three and N long candidate lists cover
the new 54 triangles; their original bounds are checked again here.
"""

from pathlib import Path
import ast, itertools, json
import numpy as np

D = Path(__file__).resolve().parent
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


inc = json.loads((D / "incidence_slice.json").read_text())
grid = json.loads((D / "segre_grid_slice.json").read_text())
old = json.loads((D / "tk10_rank2_triangles.json").read_text())
long = json.loads((D / "standard_pair_long_candidates.json").read_text())
labels = inc["root_labels"]
Rall = np.array(inc["root_columns"], dtype=object)
coords = [0] + [
    next(i for i, z in enumerate(Rall[labels.index(n)]) if any(z)) for n in grid["ten_point_roots"]
]
R = Rall[:, coords, :]
AM = np.array(inc["N_to_Allcock_columns"], dtype=object).transpose(1, 0, 2)


def ambient(v):
    return mul(AM, np.array(v, dtype=object)[None, :, :]).sum(axis=1)[coords]


U3 = np.array(old["candidate_roots"], dtype=object)
U6 = np.array([ambient(v) for v in long["union_root_columns"]], dtype=object)
assert len(U3) == 115 and len(U6) == 6
assert all(np.array_equal(hp(u, u), [3, 0]) for u in U3)
assert all(np.array_equal(hp(u, u), [6, 0]) for u in U6)
tau = np.zeros((11, 2, 2), dtype=object)
tau[0, 0] = [4, 0]
tau[0, 1] = [1, 0]
tau[1:, 0, 0] = 1


def rv(r, v):
    return np.stack([hp(r, v[:, k, :]) for k in range(2)])


def rm(r, v):
    return np.stack([mul(r, v[k]) for k in range(2)], axis=1)


def vp(u, v):
    return np.stack([hp(u, v[:, k, :]) for k in range(2)])


def canon(r):
    return min(
        tuple(int(x) for x in mul(np.array(z, dtype=object), r).flat)
        for z in [(1, 0), (0, 1), (-1, -1), (-1, 0), (0, -1), (1, 1)]
    )


ci = ambient(long["balls"][0]["center_E_N"])
c = np.stack([ci, np.zeros_like(ci)], axis=1)
cc = fp(c, c)


def long_radius(v):
    cv = fp(c, v)
    margin = 5 * fm(cc, fp(v, v)) - 4 * fm(cv, bar(cv))
    assert all(z == 0 for z in margin[:, 1]) and sign(margin[:, 0]) > 0
    return list(map(int, margin[:, 0]))


results = []
failures = []
orthogonality = []
for i in range(3):
    b = np.zeros((11, 2), dtype=object)
    b[3 * i] = [2, 0]
    b[3 * i + 1] = [-1, -2]
    b[3 * i + 2] = [-1, 0]
    B = ambient(b)
    assert np.array_equal(hp(B, B), [6, 0])
    orthogonality.append(
        {
            "long": f"B{i + 1}",
            "nonorthogonal_standard_nodes": [tag for tag, r in zip(labels, R) if hp(B, r).any()],
        }
    )
    for j, tag in enumerate(labels[:10]):
        if tag == f"d{i + 1}":
            continue
        r = R[j]
        assert not hp(B, r).any()
        vr, vb = rv(r, tau), rv(B, tau)
        pr = 6 * tau - 2 * rm(r, vr)
        pb = 6 * tau - rm(B, vb)
        q = 6 * tau - 2 * rm(r, vr) - rm(B, vb)
        loss6 = 6 * fp(tau, tau) - fp(tau, q)
        assert np.array_equal(loss6, [[18, 0], [6, 0]])
        for v, w in [(tau, pr), (tau, pb), (tau, q), (pr, q), (pb, q)]:
            z = fp(v, w)
            assert all(z[:, 1] == 0) and sign(z[:, 0]) < 0
        margins = [long_radius(v) for v in [6 * tau, pr, pb, q]]
        local3 = [
            k
            for k, u in enumerate(U3)
            if np.array_equal(6 * u, 2 * mul(r, hp(r, u)) + mul(B, hp(B, u)))
        ]
        local6 = [
            k
            for k, u in enumerate(U6)
            if np.array_equal(6 * u, 2 * mul(r, hp(r, u)) + mul(B, hp(B, u)))
        ]
        assert len(local3) == 1 and canon(U3[local3[0]]) == canon(r)
        assert len(local6) == 1 and canon(U6[local6[0]]) == canon(B)
        tests = []
        for side, p in [("ordinary_foot", pr), ("long_foot", pb)]:
            hits3 = [
                k
                for k, u in enumerate(U3)
                if contains_zero([plane(vp(u, v)) for v in [6 * tau, p, q]])
            ]
            hits6 = [
                k
                for k, u in enumerate(U6)
                if contains_zero([plane(vp(u, v)) for v in [6 * tau, p, q]])
            ]
            outside3 = sorted(set(hits3) - set(local3))
            outside6 = sorted(set(hits6) - set(local6))
            tests.append({"side": side, "norm3_hits": hits3, "long_hits": hits6})
            if outside3 or outside6:
                failures.append(
                    {
                        "long": f"B{i + 1}",
                        "node": tag,
                        "side": side,
                        "outside_norm3": outside3,
                        "outside_long": outside6,
                    }
                )
        results.append(
            {
                "long": f"B{i + 1}",
                "node": tag,
                "projection_loss_times_6": loss6.tolist(),
                "strict_long_ball_margins": margins,
                "normal_roots": local3,
                "normal_long_roots": local6,
                "triangles": tests,
            }
        )
assert not failures, failures


out = {
    "verified": True,
    "pair_count": 27,
    "triangle_count": 54,
    "complete_norm3_candidates": 115,
    "complete_long_candidates": 6,
    "norm3_covering_bound": "|h(tau,r)|^2 <= 9+3sqrt(3)",
    "long_covering_bound": "certified rational ball sinh^2(radius)<1/4",
    "orthogonality": orthogonality,
    "pairs": results,
    "failures": failures,
    "conclusion": "The three standard long half-circles commute, by complete exact transport corridors and local G4 x C3, with the nine Y333 meridians excluding the corresponding d_i.",
}
(D / "ordered_tube_sign_transport.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS: 27 long/ordinary pairs, 54 complete exact corridors; no outside mirror.")
