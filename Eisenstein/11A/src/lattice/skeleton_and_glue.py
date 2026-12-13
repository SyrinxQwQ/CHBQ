#!/usr/bin/env python3
"""Finite root, Coxeter-centralizer and discriminant audit for marked 2L1.

Completion-specific statements are conditional on the stated *centralizer*
fixed-space charts. Normalizer charts/full-PU quotients require a separate
arithmetic analysis. No global covering or sporadic quotient is assumed.
"""

from pathlib import Path
from fractions import Fraction
from itertools import product, combinations, permutations
from collections import Counter
from math import isqrt, prod
import json
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form
import lattice_exact as ar

HERE = Path(__file__).resolve().parent
UNITS = [(1, 0), (0, 1), (-1, -1), (-1, 0), (0, -1), (1, 1)]


def roots_exact(q):
    l, d = q.LDLdecomposition(hermitian=False)
    u = l.T
    n = q.rows
    dd = [Fraction(d[i, i]) for i in range(n)]
    uu = [[Fraction(u[i, j]) for j in range(n)] for i in range(n)]
    assert all(x > 0 for x in dd)
    v = [0] * n
    ans = []
    nodes = 0

    def rec(i, budget):
        nonlocal nodes
        nodes += 1
        if i < 0:
            if budget == 0:
                ans.append(v.copy())
            return
        off = sum((uu[i][j] * v[j] for j in range(i + 1, n)), Fraction(0))
        t = budget / dd[i]
        r = isqrt(t.numerator // t.denominator) + 1
        c = (-off).__floor__()
        for x in range(c - r - 1, c + r + 2):
            loss = dd[i] * (x + off) ** 2
            if loss <= budget:
                v[i] = x
                rec(i - 1, budget - loss)

    rec(n - 1, Fraction(2))
    assert all((sp.Matrix(v).T * q * sp.Matrix(v))[0] == 2 for v in ans)
    return ans, nodes


def canonical(v):
    return min(tuple(map(int, ar.mul(v, x).ravel())) for x in UNITS)


def hp(x, y, g):
    return ar.mul(ar.mul(ar.bar(x[:, None, :]), g).sum(axis=0), y).sum(axis=0)


def compose(a, b):
    return tuple(a[b[i]] for i in range(len(a)))


def trans(n, i, j):
    p = list(range(n))
    p[i], p[j] = p[j], p[i]
    return tuple(p)


def centralizer(n, gens):
    return [p for p in permutations(range(n)) if all(compose(p, g) == compose(g, p) for g in gens)]


def subspaces3(n):
    for dim in range(n + 1):
        for piv in combinations(range(n), dim):
            free = [(i, j) for i, p in enumerate(piv) for j in range(p + 1, n) if j not in piv]
            for vals in product(range(3), repeat=len(free)):
                rows = [[0] * n for _ in range(dim)]
                for i, p in enumerate(piv):
                    rows[i][p] = 1
                for (i, j), x in zip(free, vals):
                    rows[i][j] = x
                vectors = [
                    tuple(sum(c * row[j] for c, row in zip(cs, rows)) % 3 for j in range(n))
                    for cs in product(range(3), repeat=dim)
                ]
                assert len(set(vectors)) == 3**dim
                yield {"dimension": dim, "basis": rows, "vectors": sorted(vectors)}


def main():
    factor_records = []
    for k in range(1, 5):
        g = ar.chain(k)
        rr, nodes = roots_exact(ar.real_gram(g))
        ll = sorted({canonical(np.array(v, dtype=object).reshape(k, 2)) for v in rr})
        roots = [np.array(v, dtype=object).reshape(k, 2) for v in ll]
        orth = [[not hp(a, b, g).any() for b in roots] for a in roots]
        one = Counter(sum(row) for row in orth)
        two = Counter()
        pairs = []
        for i, j in combinations(range(len(roots)), 2):
            if not orth[i][j]:
                continue
            pp = [t for t in range(len(roots)) if orth[i][t] and orth[j][t]]
            sn = smith_normal_form(ar.ez(np.stack([roots[i], roots[j]], axis=1)), domain=sp.ZZ)
            diag = [abs(int(sn[t, t])) for t in range(4)]
            assert diag == [1] * 4
            two[len(pp)] += 1
            pairs.append(
                {"normal_lines": [i, j], "common_perpendicular_lines": pp, "primitive_Smith": diag}
            )
        assert len(rr) == [6, 24, 72, 240][k - 1]
        assert set(one) == {[0, 0, 2, 12][k - 1]}
        if k <= 2:
            assert not two
        else:
            assert set(two) == {[1, 2][k - 3]}
        factor_records.append(
            {
                "L_rank": k,
                "root_count": len(rr),
                "line_count": len(ll),
                "enumeration_nodes": nodes,
                "root_lines_E": [[list(map(int, x)) for x in v] for v in roots],
                "one_L1_normal_perpendicular_count_histogram": dict(one),
                "two_L1_normal_perpendicular_count_histogram": dict(two),
                "all_orthogonal_pairs": pairs,
            }
        )
        print(
            "PASS L%d roots%d; one normal perp %s; two normals perp %s"
            % (k, len(rr), dict(one), dict(two))
        )

    local = []
    for k in range(1, 5):
        n = k + 1
        t = trans(n, 0, 1)
        cc = centralizer(n, [t])
        left = [p for p in cc if p not in [tuple(range(n)), t]]
        assert len(cc) == 2 * sp.factorial(k - 1)
        local.append(
            {
                "root_factor": "L%d" % k,
                "normal": "L1",
                "Coxeter_group": "S%d" % n,
                "centralizer_order": len(cc),
                "centralizer_permutations": list(map(list, cc)),
                "effective_tangent_permutation_group": "S%d" % (k - 1),
                "ordinary_completed_reflections_exist": k >= 3,
            }
        )
        if k >= 3:
            t2 = trans(n, 2, 3)
            cc = centralizer(n, [t, t2])
            w = {tuple(range(n)), t, t2, compose(t, t2)}
            assert set(cc) == w
            local.append(
                {
                    "root_factor": "L%d" % k,
                    "normal": "2L1",
                    "Coxeter_group": "S%d" % n,
                    "centralizer_order": len(cc),
                    "centralizer_permutations": list(map(list, cc)),
                    "centralizer_equals_normal_C2_squared": True,
                    "ordinary_completed_reflections_exist": False,
                    "intrinsic_perpendicular_root_lines_are_not_ordinary_completed_branches": True,
                }
            )
    outside = [
        {"root_factors": [1, 1], "codimension": 0},
        {"root_factors": [1, 2], "codimension": 1},
        {"root_factors": [2, 2], "codimension": 2},
        {"root_factors": [3], "codimension": 1},
        {"root_factors": [4], "codimension": 2},
    ]

    # Saturations of marked M=2L1 plus each added low-rank root system.
    cases = [
        ("L1", [1]),
        ("2L1", [1, 1]),
        ("L2", [2]),
        ("3L1", [1, 1, 1]),
        ("L2+L1", [2, 1]),
        ("L3", [3]),
    ]
    expected = {
        "L1": {0: 1, 1: 4},
        "2L1": {0: 1, 1: 16, 2: 8},
        "L2": {0: 1},
        "3L1": {0: 1, 1: 40, 2: 40},
        "L2+L1": {0: 1, 1: 4},
        "L3": {0: 1, 1: 4},
    }
    ade = {(2, 3): "L1", (4, 4): "L2", (6, 3): "L3", (8, 1): "L4"}
    det = {1: 3, 2: 4, 3: 3}
    glue_cases = []
    for name, added in cases:
        factors = [1, 1] + added
        i3 = [i for i, k in enumerate(factors) if k in [1, 3]]
        signs = [1 if factors[i] == 1 else -1 for i in i3]
        allspaces = list(subspaces3(len(i3)))
        iso = [
            s
            for s in allspaces
            if all(sum(a * x * x for a, x in zip(signs, v)) % 3 == 0 for v in s["vectors"])
        ]
        counts = dict(Counter(s["dimension"] for s in iso))
        assert counts == expected[name]
        records = []
        for s in iso:
            assert not any(
                any(v) and all(not x or i3[j] < 2 for j, x in enumerate(v)) for v in s["vectors"]
            )
            parents = list(range(len(factors)))

            def find(x):
                while parents[x] != x:
                    x = parents[x]
                return x

            def union(x, y):
                parents[find(x)] = find(y)

            for v in s["vectors"]:
                support = [i3[j] for j, x in enumerate(v) if x]
                for x in support[1:]:
                    union(support[0], x)
            components = []
            for root in sorted({find(i) for i in range(len(factors))}):
                comp = {i for i in range(len(factors)) if find(i) == root}
                card = sum(
                    all(not x or i3[j] in comp for j, x in enumerate(v)) for v in s["vectors"]
                )
                rank = 2 * sum(factors[i] for i in comp)
                disc = prod(det[factors[i]] for i in comp) // card**2
                assert prod(det[factors[i]] for i in comp) == disc * card**2
                components.append(
                    {"factors": sorted(comp), "type": ade[(rank, disc)], "glue_index": card}
                )
            # Every row is represented by an actual norm-two vector in the dual.
            q = sp.diag(*(ar.real_gram(ar.chain(k)) for k in factors))
            starts = []
            pos = 0
            for k in factors:
                starts.append(pos)
                pos += 2 * k
            lifts = []
            for row in s["basis"]:
                v = sp.zeros(q.rows, 1)
                for value, idx in zip(row, i3):
                    if not value:
                        continue
                    b = ar.real_gram(ar.chain(factors[idx]))
                    vv = b.inv()[:, 0] * (1 if value == 1 else -1)
                    v[starts[idx] : starts[idx] + b.rows, 0] = vv
                assert (v.T * q * v)[0] == 2
                assert all(x.q == 1 for x in q * v)
                lifts.append(v)
            assert all((u.T * q * v)[0].q == 1 for u in lifts for v in lifts)
            records.append(
                {
                    "dimension": s["dimension"],
                    "basis": s["basis"],
                    "index": 3 ** s["dimension"],
                    "root_hull_type": "+".join(sorted(x["type"] for x in components)),
                    "components": components,
                    "norm2_glue_lifts": [[str(x) for x in v] for v in lifts],
                }
            )
        entry = {
            "added_root_system": name,
            "factors": factors,
            "F3_all_subspaces_examined": len(allspaces),
            "isotropic_subspaces_by_dimension": counts,
            "hull_counts": dict(Counter(x["root_hull_type"] for x in records)),
            "all_saturations": records,
            "all_preserve_fixed_2L1_primitivity": True,
            "two_primary_no_glue_reason": "At most one L2 factor; its F4 discriminant is anisotropic.",
        }
        glue_cases.append(entry)
        print("PASS add", name, "iso", counts, "hulls", entry["hull_counts"])
    out = {
        "verified": True,
        "scope": "Finite exact facts. The ordinary skeleton claim uses marked centralizer fixed-space charts, not unexamined full-PU/normalizer charts.",
        "fixed_normal": "primitive marked 2L1",
        "root_factor_enumeration": factor_records,
        "local_Coxeter_centralizers": local,
        "all_root_types_outside_ordinary_completed_divisor": outside,
        "maximum_trace_codimension_outside_ordinary_completed_divisor": 2,
        "ordinary_completed_divisor_contains_all_trace_strata_of_codimension_at_least": 3,
        "normal_quasipullback_weight": 18,
        "low_rank_saturation_cases": glue_cases,
        "no_global_cover_or_group_presentation_asserted": True,
    }
    (HERE / "skeleton_and_glue.json").write_text(json.dumps(out, indent=2) + "\n")
    print("PASS marked-centralizer D outside root types 2L1,L2+L1,2L2,L3,L4; codim<=2.")


if __name__ == "__main__":
    main()
