#!/usr/bin/env python3
"""Reconstruct the subdivided-K4 fourteen involutions and test all hexagons."""

from itertools import combinations, product, permutations
from pathlib import Path
import json
import numpy as np
import e6_finite_model as m

ROOT = Path(__file__).parent
YTAGS = ["a", "b1", "c1", "d1", "b2", "c2", "d2", "b3", "c3", "d3"]
VERTEX = ["a", "c1", "c2", "c3"]
LEAF = ["s", "d1", "d2", "d3"]
EDGE = {(0, 1): "b1", (0, 2): "b2", (0, 3): "b3", (1, 2): "e12", (1, 3): "e13", (2, 3): "e23"}


def edge(i, j):
    return EDGE[tuple(sorted([i, j]))]


def word(w, tab):
    out = np.eye(len(next(iter(tab.values()))), dtype=np.uint8)
    for t in w:
        out = m.mm(out, tab[t])
    return out


def solve(tab, adj):
    equations = []
    for t, g in tab.items():
        if t in adj:
            continue
        equations.append(m.binary_equations(np.array([m.mm(x, g) ^ m.mm(g, x) for x in m.LIE])))
    co = m.kernel2(np.vstack(equations))
    basis = np.array(
        [np.bitwise_xor.reduce(m.LIE[np.flatnonzero(c)], axis=0) for c in co.T], dtype=np.uint8
    )
    assert len(basis) <= 20
    good = []
    for bits in product([0, 1], repeat=len(basis)):
        ix = np.flatnonzero(bits)
        if not len(ix):
            continue
        x = np.bitwise_xor.reduce(basis[ix], axis=0)
        if np.any(m.mm(x, x)) or m.rank(x) != 6:
            continue
        g = m.I ^ x
        if not all(np.array_equal(m.power(m.mm(g, tab[t]), 3), m.I) for t in adj):
            continue
        if not m.preserves_cubic(g) or not m.preserves_H(g):
            continue
        good.append(g)
    return len(basis), good


def main():
    ydata = np.load(ROOT / "search_y333.npz")["tuples"]
    leaves = json.loads((ROOT / "y333_extension_certificate.json").read_text())["results"]
    full = []
    results = []
    names = YTAGS + ["s", "e12", "e13", "e23"]
    for candidate, yy in enumerate(ydata):
        tab = dict(zip(YTAGS, yy))
        tab["s"] = np.array(
            leaves[candidate]["leaf_extensions"]["a"]["solutions"][0]["matrix"], dtype=np.uint8
        )
        print("CANDIDATE", candidate, flush=True)
        options = {}
        words = {}
        for i, j in combinations([1, 2, 3], 2):
            name = edge(i, j)
            adj = [VERTEX[i], VERTEX[j]]
            dim, sol = solve(tab, adj)
            print(name, "slice dimension", dim, "root solutions", len(sol), flush=True)
            options[name] = sol
            chain = [VERTEX[i], edge(0, i), "a", edge(0, j), VERTEX[j]]
            w = list(reversed(chain[1:])) + [chain[0]] + chain[1:]
            value = word(w, tab)
            match = [n for n, g in enumerate(sol) if np.array_equal(g, value)]
            print("  five-chain recovery matches", match, flush=True)
            assert len(sol) == 1
            tab[name] = sol[0]
            words[name] = {
                "tested_recovery_word": w,
                "is_correct": len(match) == 1,
                "difference_rank": m.rank(m.mm(value, sol[0]) ^ m.I),
                "slice_dimension": dim,
                "number_of_root_solutions": len(sol),
            }
        graph_edges = {frozenset([VERTEX[i], LEAF[i]]) for i in range(4)}
        for (i, j), name in EDGE.items():
            graph_edges.update([frozenset([VERTEX[i], name]), frozenset([VERTEX[j], name])])
        assert len(graph_edges) == 16
        pairs = []
        for a, b in combinations(names, 2):
            e = 3 if frozenset([a, b]) in graph_edges else 2
            val = m.power(m.mm(tab[a], tab[b]), e)
            assert np.array_equal(val, m.I), (candidate, a, b, e)
            assert not np.array_equal(tab[a], tab[b])
            pairs.append({"pair": [a, b], "order": e})
        hexchecks = []
        cycle_orders = []
        for triple in combinations(range(4), 3):
            i, j, k = triple
            base = [VERTEX[i], edge(i, j), VERTEX[j], edge(j, k), VERTEX[k], edge(k, i)]
            val = word(base, tab)
            o = m.exact_order(val)
            po = o
            while po % 3 == 0 and m.scalar(m.power(val, po // 3)) in [1, 2, 3]:
                po //= 3
            cycle_orders.append({"cycle": base, "order27": o, "projective_order": po})
            for reverse in [False, True]:
                cycle = base[::-1] if reverse else base
                for offset in range(6):
                    w = cycle[offset:] + cycle[:offset]
                    firstfive = w[:5]
                    recover = list(reversed(firstfive[1:])) + [firstfive[0]] + firstfive[1:]
                    value = word(recover, tab)
                    diff = m.mm(value, tab[w[5]])
                    hexchecks.append(
                        {
                            "cycle": w,
                            "recovered_label": w[5],
                            "scalar_discrepancy": m.scalar(diff),
                            "rank_discrepancy": m.rank(diff ^ m.I),
                        }
                    )
        print("14 distinct involutions and all91 pairs checked.", flush=True)
        hist = {
            str(x): sum(r["scalar_discrepancy"] == x for r in hexchecks) for x in [1, 2, 3, None]
        }
        print("48 oriented hexagon recovery tests:", hist, flush=True)
        octchecks = []
        for tail in permutations([1, 2, 3]):
            if tail > tail[::-1]:
                continue
            vertices = (0,) + tail
            base = []
            for q, i in enumerate(vertices):
                base.extend([VERTEX[i], edge(i, vertices[(q + 1) % 4])])
            val = word(base, tab)
            o = m.exact_order(val)
            po = o
            while po % 3 == 0 and m.scalar(m.power(val, po // 3)) in [1, 2, 3]:
                po //= 3
            cycle_orders.append({"cycle": base, "order27": o, "projective_order": po})
            for reverse in [False, True]:
                cyc = base[::-1] if reverse else base
                for offset in range(8):
                    w = cyc[offset:] + cyc[:offset]
                    first = w[:7]
                    recover = list(reversed(first[1:])) + [first[0]] + first[1:]
                    diff = m.mm(word(recover, tab), tab[w[7]])
                    octchecks.append(
                        {
                            "cycle": w,
                            "scalar_discrepancy": m.scalar(diff),
                            "rank_discrepancy": m.rank(diff ^ m.I),
                        }
                    )
        print(
            "6/8-cycle product orders:",
            [(len(r["cycle"]), r["order27"], r["projective_order"]) for r in cycle_orders],
            flush=True,
        )
        print(
            "48 oriented octagon recovery tests:",
            {str(x): sum(r["scalar_discrepancy"] == x for r in octchecks) for x in [1, 2, 3, None]},
            flush=True,
        )
        results.append(
            {
                "candidate": candidate,
                "edge_words": words,
                "pair_relations": pairs,
                "hexagon_recoveries": hexchecks,
                "octagon_recoveries": octchecks,
                "cycle_product_orders": cycle_orders,
            }
        )
        full.append([tab[t] for t in names])
    np.savez_compressed(ROOT / "k4_fourteen_generators.npz", tuples=np.array(full, dtype=np.uint8))
    (ROOT / "k4_fourteen_certificate.json").write_text(
        json.dumps(
            {
                "tags": names,
                "results": results,
                "scope": "Explicit finite candidates. Geometric based paths and complete global relations are separate.",
            },
            indent=2,
        )
        + "\n"
    )
    print("Saved K4 fourteen-generator data.", flush=True)


if __name__ == "__main__":
    main()
