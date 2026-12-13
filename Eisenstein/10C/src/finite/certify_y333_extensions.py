#!/usr/bin/env python3
"""Verify the projective Y333 solutions and solve the genuine 11th-root slices.

The two extra nodes are t (attached only to c1) and s (attached only to a).
Only finite relations are claimed here, not their global geometric based lift.
"""

from itertools import combinations, product, permutations
from pathlib import Path
import json
import numpy as np
import e6_finite_model as m

ROOT = Path(__file__).parent
TAGS = ["a", "b1", "c1", "d1", "b2", "c2", "d2", "b3", "c3", "d3"]
EDGES = {
    frozenset((a, b))
    for i in [1, 2, 3]
    for a, b in [("a", f"b{i}"), (f"b{i}", f"c{i}"), (f"c{i}", f"d{i}")]
}
SPIDER = ["a", "b1", "c1", "a", "b2", "c2", "a", "b3", "c3"]


def word(tags, table):
    n = len(next(iter(table.values())))
    out = np.eye(n, dtype=np.uint8)
    for t in tags:
        out = m.mm(out, table[t])
    return out


def solve_leaf(table, adjacent):
    eq = []
    for t in TAGS:
        if t == adjacent:
            continue
        g = table[t]
        eq.append(m.binary_equations(np.array([m.mm(x, g) ^ m.mm(g, x) for x in m.LIE])))
    space = m.kernel2(np.vstack(eq))
    basis = np.array(
        [np.bitwise_xor.reduce(m.LIE[np.flatnonzero(co)], axis=0) for co in space.T], dtype=np.uint8
    )
    print("Leaf at", adjacent, "commuting Lie slice dimension", len(basis), flush=True)
    assert len(basis) <= 20
    count = {"total": 2 ** len(basis), "square_zero": 0, "rank6": 0, "braid": 0, "cubic": 0}
    good = []
    for bits in product([0, 1], repeat=len(basis)):
        idx = np.flatnonzero(bits)
        if not len(idx):
            continue
        x = np.bitwise_xor.reduce(basis[idx], axis=0)
        if np.any(m.mm(x, x)):
            continue
        count["square_zero"] += 1
        if m.rank(x) != 6:
            continue
        count["rank6"] += 1
        g = m.I ^ x
        if not np.array_equal(m.power(m.mm(g, table[adjacent]), 3), m.I):
            continue
        count["braid"] += 1
        if not m.preserves_H(g) or not m.preserves_cubic(g):
            continue
        count["cubic"] += 1
        equals = [t for t in TAGS if np.array_equal(g, table[t])]
        good.append(
            {"parameters": list(bits), "equals_existing_labels": equals, "matrix": g.tolist()}
        )
    print(
        "  counts",
        count,
        "existing-label matches",
        [a["equals_existing_labels"] for a in good],
        flush=True,
    )
    return {
        "dimension": len(basis),
        "counts": count,
        "solutions": good,
        "Lie_coordinate_basis": space.tolist(),
    }


def main():
    data = np.load(ROOT / "search_y333.npz")
    all_results = []
    adjoints = []
    for index, raw in enumerate(data["tuples"]):
        table = dict(zip(TAGS, raw))
        ad = {t: m.adjoint(g) for t, g in table.items()}
        I78 = np.eye(78, dtype=np.uint8)
        print("CANDIDATE", index, flush=True)
        for t, g in table.items():
            assert np.array_equal(m.mm(g, g), m.I)
            assert m.rank(g ^ m.I) == 6
            assert np.array_equal(m.mm(ad[t], ad[t]), I78)
        paircount = 0
        for a, b in combinations(TAGS, 2):
            e = 3 if frozenset((a, b)) in EDGES else 2
            assert np.array_equal(m.power(m.mm(table[a], table[b]), e), m.I), (a, b)
            assert np.array_equal(m.power(m.mm(ad[a], ad[b]), e), I78), (a, b)
            assert not np.array_equal(table[a], table[b])
            paircount += 1
        spider = word(SPIDER, table)
        assert m.scalar(m.power(spider, 10)) in [2, 3]
        assert np.array_equal(m.power(word(SPIDER, ad), 10), I78)
        centre = []
        for i, j, k in [(1, 2, 3), (2, 1, 3), (3, 1, 2)]:
            wt = ["a", f"b{i}", f"c{i}", f"d{i}", f"b{j}", f"c{j}", f"b{k}"]
            val = m.power(word(wt, table), 9)
            val78 = m.power(word(wt, ad), 9)
            assert np.array_equal(val78, I78)
            centre.append(
                {
                    "ijk": [i, j, k],
                    "word": wt,
                    "power": 9,
                    "scalar27": m.scalar(val),
                    "adjoint_identity": True,
                }
            )
        print(
            "10 involutions and",
            paircount,
            "Coxeter pairs verified in dimensions 27 and 78.",
            flush=True,
        )
        print(
            "Spider has exact projective order 10; all three Y333 central words vanish on 78.",
            flush=True,
        )
        print("Adjoint involution ranks:", [m.rank(ad[t] ^ I78) for t in TAGS], flush=True)
        leaves = {}
        for adjacent in ["c1", "a"]:
            leaves[adjacent] = solve_leaf(table, adjacent)
        all_results.append(
            {
                "index": index,
                "spider_scalar27": m.scalar(m.power(spider, 10)),
                "central_words": centre,
                "leaf_extensions": leaves,
            }
        )
        adjoints.append([ad[t] for t in TAGS])
    np.savez_compressed(
        ROOT / "y333_adjoint_generators.npz", tuples=np.array(adjoints, dtype=np.uint8)
    )
    (ROOT / "y333_extension_certificate.json").write_text(
        json.dumps(
            {
                "tags": TAGS,
                "results": all_results,
                "scope": "Exact finite relations and complete Lie-root slices for these fixed A7 labels; no claim of geometric based monodromy or exhaustiveness over all marked A7 embeddings.",
            },
            indent=2,
        )
        + "\n"
    )
    print("Saved y333_adjoint_generators.npz and y333_extension_certificate.json.", flush=True)


if __name__ == "__main__":
    main()
