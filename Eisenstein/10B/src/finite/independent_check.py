#!/usr/bin/env python3
"""Independent integer-permutation verification of the algebraic Fi23 work.

GAP's completed Todd--Coxeter runs provide abstract index upper bounds.
This checker checks the resulting actions and a literal conjugacy with ATLAS.
It deliberately does NOT describe the spider relation as geometric.
"""

from pathlib import Path
from collections import deque
import json, re, time
import numpy as np

ROOT = Path(__file__).resolve().parent


def coxeter_words(arms, spider=True):
    n = 1 + sum(arms)
    branches = []
    edges = set()
    start = 2
    for length in arms:
        br = list(range(start, start + length))
        branches.append(br)
        edges.add((1, start))
        edges.update((j, j + 1) for j in br[:-1])
        start += length
    rels = [[i, i] for i in range(1, n + 1)]
    rels += [
        [i, j] * (3 if (i, j) in edges else 2) for i in range(1, n) for j in range(i + 1, n + 1)
    ]
    if spider:
        rels.append(sum(([1, b[0], b[1]] for b in branches), []) * 10)
    return n, rels


def special_words(n):
    edges = {(1, 2), (2, 3), (3, 4), (4, 5), (1, 6), (6, 7), (7, 8), (1, 9), (9, 10)}
    if n == 11:
        edges.add((5, 11))
    rels = [[i, i] for i in range(1, n + 1)]
    rels += [
        [i, j] * (3 if (i, j) in edges else 2) for i in range(1, n) for j in range(i + 1, n + 1)
    ]
    rels += [[1, 2, 3, 1, 6, 7, 1, 9, 10] * 10]
    return rels


def evaluate(gens, word, n=None):
    if n is None:
        n = len(gens[0])
    v = np.arange(n, dtype=np.int64)
    for k in word:
        g = gens[abs(k) - 1]
        if k < 0:
            g = np.argsort(g)
        v = g[v]
    return v


def table_check(name, n, rels, expected):
    p = ROOT / name
    d = json.loads(p.read_text())
    tab = np.asarray(d["table"], dtype=np.int64) - 1
    degree = tab.shape[1]
    assert tab.shape == (2 * n, expected), (name, tab.shape)
    ident = np.arange(degree)
    for j in range(2 * n):
        assert np.array_equal(np.sort(tab[j]), ident)
    for j in range(n):
        assert np.array_equal(tab[2 * j + 1][tab[2 * j]], ident)
    gens = tab[::2]
    for rel in rels:
        assert np.array_equal(evaluate(gens, rel), ident), (name, rel)
    for k in d["subgroup_indices"]:
        assert gens[k - 1, 0] == 0
    seen = np.zeros(degree, dtype=bool)
    seen[0] = True
    q = deque([0])
    while q:
        u = q.popleft()
        for g in gens:
            v = int(g[u])
            if not seen[v]:
                seen[v] = True
                q.append(v)
    assert seen.all()
    return {
        "file": name,
        "degree": degree,
        "generators": n,
        "relators": len(rels),
        "relator_cells": degree * len(rels),
        "directed_edges": degree * 2 * n,
    }


def atlas_perm(filename, n=31671):
    txt = (ROOT / filename).read_text()
    result = np.arange(n, dtype=np.int64)
    for block in re.findall(r"\(([\d,\s]+)\)", txt):
        cyc = [int(x) - 1 for x in block.replace("\n", "").split(",") if x.strip()]
        result[cyc] = np.roll(cyc, -1)
    assert np.array_equal(np.sort(result), np.arange(n))
    return result


def conjugacy_certificate(source, target):
    """source = ATLAS pair, target = standard pair in our TC model."""
    n = len(source[0])
    s = source + [np.argsort(g) for g in source]
    t = target + [np.argsort(g) for g in target]
    inverse = [2, 3, 0, 1]
    parent = np.full(n, -1, dtype=np.int64)
    letter = np.full(n, -1, dtype=np.int64)
    parent[0] = 0
    queue = [0]
    for u in queue:
        for j, g in enumerate(s):
            v = int(g[u])
            if parent[v] < 0:
                parent[v] = u
                letter[v] = j
                queue.append(v)
    assert len(queue) == n

    def path(u):
        a = []
        while u:
            a.append(int(letter[u]))
            u = int(parent[u])
        return a[::-1]

    candidates = np.arange(n, dtype=np.int64)
    loops = []
    for u in queue:
        pu = path(u)
        for j, g in enumerate(s):
            v = int(g[u])
            pv = path(v)
            w = pu + [j] + [inverse[x] for x in pv[::-1]]
            x = candidates.copy()
            for k in w:
                x = t[k][x]
            good = x == candidates
            if not good.all():
                loops.append(
                    {
                        "word": [k + 1 for k in w],
                        "before": len(candidates),
                        "after": int(good.sum()),
                    }
                )
                candidates = candidates[good]
            if len(candidates) <= 1:
                break
        if len(candidates) <= 1:
            break
    assert len(candidates) == 1, ("root candidates", len(candidates))
    root = int(candidates[0])
    mapping = np.full(n, -1, dtype=np.int64)
    mapping[0] = root
    queue = [0]
    for u in queue:
        for j, g in enumerate(s):
            v = int(g[u])
            w = int(t[j][mapping[u]])
            if mapping[v] < 0:
                mapping[v] = w
                queue.append(v)
            else:
                assert mapping[v] == w, ("edge conflict", u, j)
    assert len(queue) == n and np.array_equal(np.sort(mapping), np.arange(n))
    for j in range(4):
        assert np.array_equal(mapping[s[j]], t[j][mapping])
    np.save(ROOT / "atlas_to_tc_conjugator.npy", mapping.astype(np.uint16))
    return {
        "root_image_zero_based": root,
        "vertices": n,
        "checked_edges": 4 * n,
        "root_filters": loops,
    }


def main():
    t0 = time.time()
    report = {
        "scope": "Algebraic Y532 presentation only; spider is an input, not a proved geometric relation.",
        "tables": [],
    }
    specs = [
        ("E6_chain_table.json", [1, 2, 2], False, 51840),
        ("Y222_chain_table.json", [2, 2, 2], True, 243),
        ("Y322_chain_table.json", [3, 2, 2], True, 728),
        ("Y332_chain_table.json", [3, 3, 2], True, 28160),
    ]
    for filename, arms, spider, index in specs:
        n, rels = coxeter_words(arms, spider)
        report["tables"].append(table_check(filename, n, rels, index))
    report["tables"].append(table_check("y432_coset_table.json", 10, special_words(10), 31671))
    report["tables"].append(table_check("y532_over_y432_table.json", 11, special_words(11), 1))
    table = (
        np.asarray(
            json.loads((ROOT / "y432_coset_table.json").read_text())["table"], dtype=np.int64
        )
        - 1
    )
    gens = list(table[::2])
    n = len(gens[0])
    ident = np.arange(n)
    f123 = [1, 2, 3, 4, 6, 7, 9] * 9
    f213 = [1, 6, 7, 8, 2, 3, 9] * 9
    aa = evaluate(gens, f123)
    zz = evaluate(gens, f213)
    assert np.array_equal(zz, ident)
    assert not np.array_equal(aa, ident)
    assert np.array_equal(aa[aa], ident)
    gens11 = gens + [aa]
    for rel in special_words(11):
        assert np.array_equal(evaluate(gens11, rel), ident)
    # Extra two points record parity; every defining relation has even length.
    assert all(len(r) % 2 == 0 for r in special_words(11))
    assert len(f123) % 2 == 1 and len(f213) % 2 == 1
    report["central_words"] = {
        "f123": f123,
        "f213": f213,
        "f1_equals_f123": True,
        "f213_action": "identity on 31671 points, transposition on extra parity pair",
    }
    std = json.loads((ROOT / "standard_pair.json").read_text())
    sa = np.asarray(std["a"], dtype=np.int64) - 1
    sb = np.asarray(std["b"], dtype=np.int64) - 1
    assert np.array_equal(evaluate(gens, std["a_word"]), sa)
    assert np.array_equal(evaluate(gens, std["b_word"]), sb)
    atlas = [atlas_perm("F23G1-p31671B0.g1"), atlas_perm("F23G1-p31671B0.g2")]
    report["atlas_conjugacy"] = conjugacy_certificate(atlas, [sa, sb])
    report["upper_chain_indices"] = [51840, 243, 728, 28160, 31671, 1]
    upper = 1
    for value in report["upper_chain_indices"]:
        upper *= value
    report["upper_order"] = upper
    report["fi23_order"] = 4089470473293004800
    assert upper == 2 * report["fi23_order"]
    report["all_relator_cells"] = sum(x["relator_cells"] for x in report["tables"]) + n * 67
    report["seconds"] = time.time() - t0
    (ROOT / "independent_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ["central_words", "tables"]}, indent=2
        )
    )


if __name__ == "__main__":
    main()
