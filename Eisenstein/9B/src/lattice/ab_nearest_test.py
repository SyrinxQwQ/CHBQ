#!/usr/bin/env python3
"""Exact test of Allcock--Basak Theorem1.2's distance hypothesis.

A failure is a complete, exact counterexample to that sufficient criterion
for the eleven nearest triflections. It is not a counterexample to meridian
generation by some other proof.
"""

from pathlib import Path
from itertools import product
import json
import time
import numpy as np
import lattice_basics as m
import cusp_seed_search as c

D = Path(__file__).resolve().parent
T = np.array([[-11, 0], [-9, 0]], dtype=np.int64)


def qm(a, b):
    return np.stack(
        [m.mul(a[0], b[0]) + 3 * m.mul(a[1], b[1]), m.mul(a[0], b[1]) + m.mul(a[1], b[0])]
    )


def qabs(a):
    return qm(m.bar(a), a)


def hr(x):
    return np.stack([m.mul(c.row0, x).sum(axis=0), m.mul(c.row1, x).sum(axis=0)])


def deltas(x):
    u = hr(x)
    Q3 = 3 * T - qabs(u)
    ans = []
    for i, s in enumerate(c.R):
        v = hr(s)
        w = m.hp(s, x, c.H)
        z3 = np.array([[9, 0], [0, 0]]) - qm(
            qm(v, np.stack([w, np.zeros(2, dtype=np.int64)])), m.bar(u)
        )
        for k in [1, 2]:
            factor = np.array([[-2, -1] if k == 1 else [-1, 1], [0, 0]])
            value = 3 * Q3 + qm(factor, z3)
            delta = qabs(value) - 9 * qm(Q3, Q3)
            assert not np.any(delta[:, 1])
            a, b = map(int, delta[:, 0])
            ans.append(
                {
                    "nearest": c.tags[i],
                    "power": k,
                    "delta_times81": [a, b],
                    "sign": m.sqrt3_sign(a, b),
                }
            )
    return ans


def positive_roots(n):
    G = m.chain(n)
    bounds = [2, 3, 2] if n == 3 else [1, 1]
    choices = [
        [
            np.array([a, b], dtype=np.int64)
            for a, b in product(range(-2, 3), repeat=2)
            if a * a - a * b + b * b <= bound
        ]
        for bound in bounds
    ]
    ans = []
    for v in product(*choices):
        v = np.array(v, dtype=np.int64)
        if np.array_equal(m.hp(v, v, G), [3, 0]):
            ans.append(v)
    assert len(ans) == (72 if n == 3 else 24)
    return ans


def independent_vector_check(x, values):
    """Recompute actual reflected vectors and feet, without the scalar formula."""
    inc = json.loads(m.source("roots/incidence_slice.json").read_text())
    AM = np.array(inc["N_to_Allcock_columns"], dtype=np.int64).transpose(1, 0, 2)
    B = np.zeros((11, 2), dtype=np.int64)
    B[6] = [2, 0]
    B[7] = [-1, -2]
    B[8] = [-1, 0]
    B = m.mul(AM, B[None]).sum(axis=1)
    A = np.zeros((14, 14, 2), dtype=np.int64)
    A[:, :, 0] = np.diag([-1] + [1] * 13)
    tau1 = np.zeros((14, 2), dtype=np.int64)
    tau1[0] = [1, 0]
    tau = np.stack([c.tau0, tau1])

    def qh(a, b):
        return np.stack(
            [
                m.hp(a[0], b[0], A) + 3 * m.hp(a[1], b[1], A),
                m.hp(a[0], b[1], A) + m.hp(a[1], b[0], A),
            ]
        )

    def rh(r, b):
        return np.stack([m.hp(r, b[0], A), m.hp(r, b[1], A)])

    def rv(r, z):
        return m.mul(r[None], z[:, None])

    p6 = 6 * tau - rv(B, rh(B, tau))
    assert not rh(B, p6).any() and np.array_equal(qh(p6, p6), 36 * T)
    ax = m.mul(c.AM, x[None]).sum(axis=1)
    foot = 3 * p6 - rv(ax, rh(ax, p6))
    assert not rh(ax, foot).any()
    baseline = qh(3 * p6, foot)
    for rec in values:
        s = m.mul(c.AM, c.R[c.tags.index(rec["nearest"])][None]).sum(axis=1)
        factor = np.array([-1, 1] if rec["power"] == 1 else [-2, -1])
        moved = 3 * p6 + rv(s, m.mul(factor, rh(s, p6)))
        assert np.array_equal(qh(moved, moved), 9 * qh(p6, p6))
        actual = qabs(qh(moved, foot)) - qabs(baseline)
        expected = np.array([[rec["delta_times81"][0], 0], [rec["delta_times81"][1], 0]])
        assert np.array_equal(actual, 1296 * expected)
    return len(values)


def main():
    started = time.monotonic()
    positive = []
    for offset, n in [(0, 3), (3, 3), (6, 2)]:
        for r in positive_roots(n):
            x = np.zeros((10, 2), dtype=np.int64)
            x[offset : offset + n] = r
            positive.append(x)
    assert len(positive) == 168
    roots = {}
    small = [np.array([0, 0]), *c.units]
    for x in positive:
        for beta in small:
            y = x.copy()
            y[9] = beta
            roots[c.canonical(y)] = y
        for a in range(-1, 2):
            y = x.copy()
            y[8] = [1, 0]
            y[9] = [a, 0]
            roots[c.canonical(y)] = y
    for a in range(-2, 3):
        y = np.zeros((10, 2), dtype=np.int64)
        y[8] = [1, 0]
        y[9] = [a, -1]
        roots[c.canonical(y)] = y
    # Explicit special root supported in the two E6 blocks.
    special = np.zeros((10, 2), dtype=np.int64)
    for offset in [0, 3]:
        special[offset] = [1, 0]
        special[offset + 1] = [-1, -2]
        special[offset + 2] = [-2, 0]
    special[8] = [1, 2]
    special[9] = [-2, -1]
    assert np.array_equal(m.hp(special, special, c.H), [3, 0])
    roots[c.canonical(special)] = special
    ordered = sorted(
        roots.values(), key=lambda x: sum(a * b for a, b in zip(c.height(x), [1, 3**0.5]))
    )
    tested = 0
    failure = None
    for x in ordered:
        assert np.array_equal(m.hp(x, x, c.H), [3, 0])
        if c.canonical(x) in c.near:
            continue
        tested += 1
        values = deltas(x)
        if not any(v["sign"] < 0 for v in values):
            row = m.mul(m.bar(x[:, None, :]), c.H).sum(axis=0)
            NN = np.zeros((11, 2), dtype=np.int64)
            NN[c.keep] = x
            failure = {
                "P_coordinates": x.tolist(),
                "N_coordinates": NN.tolist(),
                "norm": 3,
                "h_p_root_squared": list(c.height(x)),
                "cusp_height_alpha_norm": int(m.mul(m.bar(x[8]), x[8])[0]),
                "special_divisibility3": not bool(np.any(row % 3)),
                "all22_exact_differences": values,
            }
            failure["independent_explicit_vector_comparisons"] = independent_vector_check(x, values)
            print(
                "EXACT FAILURE after", tested, "non-nearest roots; height", c.height(x), flush=True
            )
            print("P coordinates", x.tolist(), flush=True)
            print("Signs", [v["sign"] for v in values], flush=True)
            break
    result = {
        "verified": True,
        "positive_norm3_roots_exhaustively_enumerated": 168,
        "finite_test_pool_size": len(roots),
        "non_nearest_roots_tested_until_failure": tested,
        "failure": failure,
        "difference_definition": "81*(|h(R_s^k p,projection_H p)|^2-|h(p,projection_H p)|^2); same norms cancel in the hyperbolic-distance comparison",
        "p_norm": "-11-9sqrt(3)",
        "nearest_mirrors": c.tags,
        "theorem_source": "https://web.ma.utexas.edu/users/allcock/research/braidlike.pdf Theorem1.2",
        "scope": "A negative difference is required by Theorem1.2. A recorded failure disproves this sufficient eleven-nearest-mirror criterion, not geometric meridian generation in general.",
        "seconds": time.monotonic() - started,
    }
    (D / "ab_nearest_test.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Seconds", round(result["seconds"], 3), flush=True)


if __name__ == "__main__":
    main()
