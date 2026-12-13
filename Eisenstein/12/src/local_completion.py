#!/usr/bin/env python3
"""Exact local root / saturation data for one fixed Eisenstein normal.

This enumerates finite local data; it does not by itself identify an
orbifold fundamental group. The geometric interpretation is in
the corresponding section of the paper.
"""

from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations, product
from math import isqrt, prod
from pathlib import Path
import json
import sympy as sp

HERE = Path(__file__).resolve().parent
ZERO = (0, 0)
ONE = (1, 0)
OMEGA = (0, 1)
THETA = (1, 2)
UNITS = [(1, 0), (0, 1), (-1, -1), (-1, 0), (0, -1), (1, 1)]


def add(x, y):
    return (x[0] + y[0], x[1] + y[1])


def neg(x):
    return (-x[0], -x[1])


def mul(x, y):
    a, b = x
    c, d = y
    return (a * c - b * d, a * d + b * c - b * d)


def conj(x):
    return (x[0] - x[1], -x[1])


def chain(n):
    g = [[ZERO] * n for _ in range(n)]
    for i in range(n):
        g[i][i] = (3, 0)
    for i in range(n - 1):
        g[i][i + 1] = neg(THETA)
        g[i + 1][i] = THETA
    return g


def herm(x, g, y):
    ans = ZERO
    for i in range(len(g)):
        for j in range(len(g)):
            ans = add(ans, mul(mul(conj(x[i]), g[i][j]), y[j]))
    return ans


def real_gram(g):
    n = len(g)
    basis = []
    for i in range(n):
        for unit in (ONE, OMEGA):
            v = [ZERO] * n
            v[i] = unit
            basis.append(v)
    entries = []
    for v in basis:
        row = []
        for w in basis:
            a, b = herm(v, g, w)
            q, r = divmod(2 * a - b, 3)
            assert r == 0
            row.append(q)
        entries.append(row)
    return sp.Matrix(entries)


def roots(q):
    lower, diag = q.LDLdecomposition(hermitian=False)
    upper = lower.T
    n = q.rows
    dd = [Fraction(diag[i, i]) for i in range(n)]
    uu = [[Fraction(upper[i, j]) for j in range(n)] for i in range(n)]
    v = [0] * n
    found = []
    nodes = 0

    def visit(i, budget):
        nonlocal nodes
        nodes += 1
        if i < 0:
            if budget == 0:
                found.append(v[:])
            return
        offset = sum((uu[i][j] * v[j] for j in range(i + 1, n)), Fraction(0))
        t = budget / dd[i]
        radius = isqrt(t.numerator // t.denominator) + 1
        center = (-offset).__floor__()
        for value in range(center - radius - 1, center + radius + 2):
            loss = dd[i] * (value + offset) ** 2
            if loss <= budget:
                v[i] = value
                visit(i - 1, budget - loss)

    visit(n - 1, Fraction(2))
    assert all((sp.Matrix(v).T * q * sp.Matrix(v))[0] == 2 for v in found)
    return found, nodes


def root_line(v):
    vv = list(zip(v[::2], v[1::2]))
    return min(tuple(x for z in vv for x in mul(z, u)) for u in UNITS)


def subspaces3(n):
    for dim in range(n + 1):
        for pivots in combinations(range(n), dim):
            free = [
                (i, j) for i, p in enumerate(pivots) for j in range(p + 1, n) if j not in pivots
            ]
            for values in product(range(3), repeat=len(free)):
                rows = [[0] * n for _ in range(dim)]
                for i, p in enumerate(pivots):
                    rows[i][p] = 1
                for (i, j), value in zip(free, values):
                    rows[i][j] = value
                vectors = [
                    tuple(sum(c * row[j] for c, row in zip(coeffs, rows)) % 3 for j in range(n))
                    for coeffs in product(range(3), repeat=dim)
                ]
                assert len(set(vectors)) == 3**dim
                yield dim, rows, vectors


def compose(a, b):
    return tuple(a[b[i]] for i in range(len(a)))


def transposition(n, i, j):
    p = list(range(n))
    p[i], p[j] = p[j], p[i]
    return tuple(p)


def main():
    root_data = []
    for n in range(1, 5):
        gg = chain(n)
        rr, count = roots(real_gram(gg))
        lines = sorted({root_line(v) for v in rr})
        vv = [list(zip(v[::2], v[1::2])) for v in lines]
        perpendicular = Counter(sum(herm(x, gg, y) == ZERO for y in vv) for x in vv)
        assert len(rr) == [6, 24, 72, 240][n - 1]
        assert set(perpendicular) == {[0, 0, 2, 12][n - 1]}
        degree = n + 1
        normal = transposition(degree, 0, 1)
        cc = [p for p in permutations(range(degree)) if compose(p, normal) == compose(normal, p)]
        effective_order = len(cc) // 2
        assert effective_order == [1, 1, 2, 6][n - 1]
        root_data.append(
            {
                "factor": f"L{n}",
                "root_count": len(rr),
                "mirror_lines": len(lines),
                "enumeration_nodes": count,
                "perpendicular_lines": dict(perpendicular),
                "centralizer_permutations": cc,
                "full_centralizer_order": len(cc),
                "effective_order": effective_order,
            }
        )

    cases = [
        ("single ordinary", [1, 1]),
        ("orthogonal pair", [1, 1, 1]),
        ("braid pair", [1, 2]),
        ("orthogonal triple", [1, 1, 1, 1]),
        ("isolated plus braid", [1, 1, 2]),
        ("A3 triple", [1, 3]),
        ("orthogonal four-flag", [1, 1, 1, 1, 1]),
        ("isolated plus A3", [1, 1, 3]),
    ]
    expected = [
        {0: 1},
        {0: 1, 1: 4},
        {0: 1},
        {0: 1, 1: 16, 2: 8},
        {0: 1},
        {0: 1, 1: 2},
        {0: 1, 1: 40, 2: 40},
        {0: 1, 1: 4},
    ]
    ade = {(2, 3): "L1", (4, 4): "L2", (6, 3): "L3", (8, 1): "L4"}
    discriminants = {1: 3, 2: 4, 3: 3}
    saturation_data = []
    for (name, factors), expected_counts in zip(cases, expected):
        ternary_indices = [i for i, k in enumerate(factors) if k in (1, 3)]
        signs = [1 if factors[i] == 1 else -1 for i in ternary_indices]
        spaces = list(subspaces3(len(signs)))
        isotropic = [
            s
            for s in spaces
            if all(sum(a * x * x for a, x in zip(signs, v)) % 3 == 0 for v in s[2])
        ]
        counts = dict(Counter(s[0] for s in isotropic))
        assert counts == expected_counts
        q = sp.diag(*(real_gram(chain(k)) for k in factors))
        offsets = []
        total = 0
        for k in factors:
            offsets.append(total)
            total += 2 * k
        records = []
        for dim, rows, vectors in isotropic:
            assert not any(
                any(v) and all(not x or ternary_indices[j] == 0 for j, x in enumerate(v))
                for v in vectors
            )
            parents = list(range(len(factors)))

            def find(i):
                while parents[i] != i:
                    i = parents[i]
                return i

            def union(i, j):
                parents[find(i)] = find(j)

            for v in vectors:
                support = [ternary_indices[j] for j, x in enumerate(v) if x]
                for i in support[1:]:
                    union(support[0], i)
            components = []
            for root in sorted({find(i) for i in range(len(factors))}):
                comp = {i for i in range(len(factors)) if find(i) == root}
                index = sum(
                    all(not x or ternary_indices[j] in comp for j, x in enumerate(v))
                    for v in vectors
                )
                rank = 2 * sum(factors[i] for i in comp)
                numerator = prod(discriminants[factors[i]] for i in comp)
                disc = numerator // index**2
                assert numerator == disc * index**2
                components.append(
                    {
                        "factors": sorted(comp),
                        "type": ade[(rank, disc)],
                        "index": index,
                        "contains_fixed_normal": 0 in comp,
                    }
                )
            lifts = []
            for row in rows:
                v = sp.zeros(q.rows, 1)
                for value, idx in zip(row, ternary_indices):
                    if value:
                        block = real_gram(chain(factors[idx]))
                        v[offsets[idx] : offsets[idx] + block.rows, 0] = block.inv()[:, 0] * (
                            1 if value == 1 else -1
                        )
                assert (v.T * q * v)[0] == 2
                assert all(x.q == 1 for x in q * v)
                lifts.append(v)
            assert all((u.T * q * v)[0].q == 1 for u in lifts for v in lifts)
            records.append(
                {
                    "dimension": dim,
                    "basis": rows,
                    "index": 3**dim,
                    "components": components,
                    "hull": "+".join(sorted(c["type"] for c in components)),
                    "norm_two_glue_vectors": [[str(x) for x in v] for v in lifts],
                }
            )
        saturation_data.append(
            {
                "name": name,
                "factors": factors,
                "subspaces_examined": len(spaces),
                "isotropic_subspaces": counts,
                "saturations": records,
                "hull_counts": dict(Counter(r["hull"] for r in records)),
            }
        )
        print(name, counts, saturation_data[-1]["hull_counts"], flush=True)
    result = {
        "status": "passed",
        "scope": "finite local facts, no global group identification",
        "fixed_normal": "one primitive L1",
        "root_blocks": root_data,
        "saturations": saturation_data,
        "outside_ordinary_divisor": ["L1", "L2"],
        "maximum_trace_codimension_outside": 1,
        "quasi_pullback_weight": 15,
        "two_primary_explanation": "At most one L2 block in each listed case; its discriminant is anisotropic.",
    }
    (HERE / "local_completion.json").write_text(json.dumps(result, indent=2) + "\n")
    print("PASS one-normal root blocks, all listed saturations and finite centralizer counts")


if __name__ == "__main__":
    main()
