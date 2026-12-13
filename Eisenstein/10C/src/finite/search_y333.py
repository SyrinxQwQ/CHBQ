#!/usr/bin/env python3
"""Exact Y333 root-involution reconstruction in the 27-dimensional E6 model."""

from itertools import combinations, product
from pathlib import Path
import json, time
import numpy as np
import e6_finite_model as m

THETA = m.SIMPLE[5]
P = np.flatnonzero(np.array(m.WEIGHTS) @ THETA == 1)
M = np.flatnonzero(np.array(m.WEIGHTS) @ THETA == -1)
Z = np.flatnonzero(np.array(m.WEIGHTS) @ THETA == 0)
assert (len(P), len(M), len(Z)) == (6, 6, 15)
minus = m.root_operator(m.neg(THETA))[np.ix_(M, P)]
plus = m.root_operator(THETA)[np.ix_(P, M)]
assert np.array_equal(m.mm(plus, minus), np.eye(6, dtype=np.uint8))
PAIRS = list(combinations(range(6), 2))
mid = []
for i, j in PAIRS:
    target = tuple(m.FORM @ THETA - np.array(m.WEIGHTS[P[i]]) - np.array(m.WEIGHTS[P[j]]))
    assert target in m.WI, target
    mid.append(m.WI[target])
assert set(mid) == set(Z)


def exterior2(u):
    out = np.zeros((15, 15), dtype=np.uint8)
    for i, (a, b) in enumerate(PAIRS):
        for j, (c, d) in enumerate(PAIRS):
            out[i, j] = m.MUL[u[a, c], u[b, d]] ^ m.MUL[u[a, d], u[b, c]]
    return out


def embed_levi(u):
    out = np.zeros((27, 27), dtype=np.uint8)
    out[np.ix_(P, P)] = u
    out[np.ix_(M, M)] = m.mm(m.mm(minus, u), plus)
    out[np.ix_(mid, mid)] = exterior2(m.inverse(u).T)
    return out


H6 = m.mm(m.H[np.ix_(P, M)], minus)
assert np.array_equal(H6, H6.T) and not np.any(np.diag(H6))
assert np.all(H6 < 2) and m.rank(H6) == 6


def symplectic_basis(j):
    remaining = np.eye(6, dtype=np.uint8)
    aa = []
    bb = []
    for _ in range(3):
        a = remaining[:, 0]
        b = next(v for v in remaining.T if (a @ j @ v) & 1)
        aa.append(a)
        bb.append(b)
        ker = m.kernel2(np.stack([a @ j @ remaining, b @ j @ remaining]) & 1)
        remaining = (remaining @ ker) & 1
    out = np.column_stack(aa + bb)
    form = np.zeros((6, 6), dtype=np.uint8)
    form[:3, 3:] = form[3:, :3] = np.eye(3, dtype=np.uint8)
    assert np.array_equal((out.T @ j @ out) & 1, form)
    return out


def main():
    for r in m.ROOTS:
        if np.array(r) @ m.FORM @ THETA == 0:
            g = m.root_element(r)
            assert np.array_equal(g, embed_levi(g[np.ix_(P, P)])), r
    print("Levi SL6 embedding verified on all 30 roots.", flush=True)
    f = symplectic_basis(H6)
    e1, e2, e3, f1, f2, f3 = f.T
    vectors = [e1, f1, e1 ^ e2, f2, e2 ^ e3, f3, e3]
    tags = ["d1", "c1", "b1", "a", "b2", "c2", "d2"]
    table = {}
    for tag, v in zip(tags, vectors):
        u = np.eye(6, dtype=np.uint8) ^ np.outer(v, (v @ H6) & 1)
        g = embed_levi(u)
        assert np.array_equal(m.mm(g, g), m.I)
        assert m.rank(g ^ m.I) == 6
        assert m.preserves_H(g) and m.preserves_cubic(g)
        table[tag] = g
    table["d3"] = m.root_element(THETA)
    table["c3"] = m.root_element(m.neg(THETA))
    for i, g in enumerate([table[t] for t in tags]):
        for j, h in enumerate([table[t] for t in tags]):
            assert np.array_equal(m.power(m.mm(g, h), 3 if abs(i - j) == 1 else 2), m.I)
    # b3 commutes with d3 and the six A7 nodes other than a.
    commuting = [table[t] for t in ["d1", "c1", "b1", "b2", "c2", "d2", "d3"]]
    eq = []
    for g in commuting:
        eq.append(m.binary_equations(np.array([m.mm(x, g) ^ m.mm(g, x) for x in m.LIE])))
    space = m.kernel2(np.vstack(eq))
    lie_basis = []
    for co in space.T:
        x = np.bitwise_xor.reduce(m.LIE[np.flatnonzero(co)], axis=0)
        lie_basis.append(x)
    lie_basis = np.array(lie_basis, dtype=np.uint8)
    print("b3 commuting-root Lie slice dimension:", len(lie_basis), flush=True)
    assert len(lie_basis) <= 24
    stats = {
        "total": 0,
        "square_zero": 0,
        "rank6": 0,
        "braid_a": 0,
        "braid_c3": 0,
        "cubic": 0,
        "spider": 0,
    }
    answers = []
    candidates = []
    coxeter_tuples = []
    for bits in product([0, 1], repeat=len(lie_basis)):
        stats["total"] += 1
        idx = np.flatnonzero(bits)
        if not len(idx):
            continue
        x = np.bitwise_xor.reduce(lie_basis[idx], axis=0)
        if np.any(m.mm(x, x)):
            continue
        stats["square_zero"] += 1
        if m.rank(x) != 6:
            continue
        stats["rank6"] += 1
        g = m.I ^ x
        if not np.array_equal(m.power(m.mm(g, table["a"]), 3), m.I):
            continue
        stats["braid_a"] += 1
        if not np.array_equal(m.power(m.mm(g, table["c3"]), 3), m.I):
            continue
        stats["braid_c3"] += 1
        assert m.preserves_H(g)
        if not m.preserves_cubic(g):
            continue
        stats["cubic"] += 1
        table["b3"] = g
        spider = m.I.copy()
        for tag in ["a", "b1", "c1", "a", "b2", "c2", "a", "b3", "c3"]:
            spider = m.mm(spider, table[tag])
        spider_order = m.exact_order(spider)
        spider_scalar = m.scalar(m.power(spider, 10))
        candidates.append(
            {
                "parameters": list(bits),
                "spider_order": spider_order,
                "spider_power10_scalar": spider_scalar,
            }
        )
        coxeter_tuples.append({k: v.copy() for k, v in table.items()})
        if spider_scalar not in [1, 2, 3]:
            print(
                "Coxeter tuple spider order",
                spider_order,
                "has noncentral tenth power; rejected.",
                flush=True,
            )
            continue
        stats["spider"] += 1
        print(
            "Projective Y333 tuple found; parameters",
            bits,
            "spider order",
            spider_order,
            "tenth-power scalar",
            spider_scalar,
            flush=True,
        )
        answers.append({k: v.copy() for k, v in table.items()})
    print("Search counts", stats, flush=True)
    output = Path(__file__).with_suffix(".npz")
    order = ["a", "b1", "c1", "d1", "b2", "c2", "d2", "b3", "c3", "d3"]
    np.savez_compressed(
        output,
        tuples=np.array([[a[t] for t in order] for a in answers], dtype=np.uint8),
        coxeter_tuples=np.array([[a[t] for t in order] for a in coxeter_tuples], dtype=np.uint8),
        slice_basis=lie_basis,
        slice_coordinates=space,
    )
    output.with_suffix(".json").write_text(
        json.dumps(
            {
                "tags": order,
                "counts": stats,
                "Coxeter_candidates": candidates,
                "scope": "Finite Y333 relation search; no global geometric descent asserted.",
            },
            indent=2,
        )
        + "\n"
    )
    print("Wrote", output, flush=True)


if __name__ == "__main__":
    main()
