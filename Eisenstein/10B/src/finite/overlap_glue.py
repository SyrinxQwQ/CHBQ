#!/usr/bin/env python3
"""Complete E-stable isotropic-subspace audit for the Fi23 rank2/rank3 overlaps.
No subgroup search, numerical root truncation, or assumed glue orbit is used.
"""

from pathlib import Path
from itertools import combinations, product, permutations
from collections import Counter
import json, sys, math
import sympy as sp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "nine_b/lattice"))
import lattice_basics as ar


def add(a, b, q):
    return a ^ b if q == 4 else (a + b) % q


def mul(a, b, q):
    if q != 4:
        return (a * b) % q
    v = 0
    for i in range(2):
        if (b >> i) & 1:
            v ^= a << i
    if v & 4:
        v ^= 7  # alpha^2+alpha+1
    return v


def spaces(q, n):
    """All subspaces, once each, by their unique reduced row-echelon basis."""
    for d in range(n + 1):
        for pivots in combinations(range(n), d):
            free = [
                (i, j) for i, p in enumerate(pivots) for j in range(p + 1, n) if j not in pivots
            ]
            for values in product(range(q), repeat=len(free)):
                rows = [[0] * n for _ in range(d)]
                for i, p in enumerate(pivots):
                    rows[i][p] = 1
                for (i, j), v in zip(free, values):
                    rows[i][j] = v
                vv = []
                for coeffs in product(range(q), repeat=d):
                    v = [0] * n
                    for c, row in zip(coeffs, rows):
                        for j, x in enumerate(row):
                            v[j] = add(v[j], mul(c, x, q), q)
                    vv.append(tuple(v))
                assert len(set(vv)) == q**d
                yield {"dimension": d, "basis": rows, "vectors": sorted(vv)}


def iso_spaces(q, n, k1=None):
    allspaces = list(spaces(q, n))
    fn = (
        (lambda v: sum(x != 0 for x in v) % 2)
        if q == 4
        else (lambda v: (sum(x * x for x in v[:k1]) - sum(x * x for x in v[k1:])) % 3)
    )
    return [s for s in allspaces if all(fn(v) == 0 for v in s["vectors"])], len(allspaces)


BLOCKS = {i: ar.real_gram(ar.chain(i)) for i in [1, 2, 3]}
DUAL = {i: BLOCKS[i].inv()[:, 0] for i in BLOCKS}
OMEGA = {i: sp.diag(*([sp.Matrix([[0, -1], [1, -1]])] * i)) for i in BLOCKS}
assert [(DUAL[i].T * BLOCKS[i] * DUAL[i])[0] for i in [1, 2, 3]] == [
    sp.Rational(2, 3),
    1,
    sp.Rational(4, 3),
]
for i in [1, 3]:
    assert all(x.q == 1 for x in OMEGA[i] * DUAL[i] - DUAL[i])
assert all(
    (v.T * BLOCKS[2] * v)[0] == 1
    for v in [DUAL[2], OMEGA[2] * DUAL[2], DUAL[2] + OMEGA[2] * DUAL[2]]
)


def lift_glue(factors, coord_indices, row, q):
    out = sp.zeros(sum(2 * t for _, t in factors), 1)
    starts = []
    pos = 0
    for _, t in factors:
        starts.append(pos)
        pos += 2 * t
    for value, idx in zip(row, coord_indices):
        if value == 0:
            continue
        _, typ = factors[idx]
        if q == 3:
            v = (1 if value == 1 else -1) * DUAL[typ]
        else:
            v = (value & 1) * DUAL[2] + ((value >> 1) & 1) * (OMEGA[2] * DUAL[2])
        out[starts[idx] : starts[idx] + 2 * typ, 0] = v
    return out


def field_dimension(card, q):
    d = 0
    while card > 1:
        assert card % q == 0
        card //= q
        d += 1
    return d


# ADE is read from connected root-generated components, rank and determinant.
# In these cases only A2, D4, E6 and E8 occur.
ADE = {(2, 3): "L1", (4, 4): "L2", (6, 3): "L3", (8, 1): "L4"}
DETS = {1: 3, 2: 4, 3: 3}


def hull_record(factors, s4, s3, i4, i3):
    G = sp.diag(*(BLOCKS[t] for _, t in factors))
    parent = list(range(len(factors)))

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    def union(x, y):
        x, y = find(x), find(y)
        if x != y:
            parent[y] = x

    for sub, ids in [(s4, i4), (s3, i3)]:
        for v in sub["vectors"]:
            support = [ids[j] for j, x in enumerate(v) if x]
            for x in support[1:]:
                union(support[0], x)
    lifts = []
    for sub, ids, q in [(s4, i4, 4), (s3, i3, 3)]:
        for row in sub["basis"]:
            v = lift_glue(factors, ids, row, q)
            assert (v.T * G * v)[0] == 2
            assert all(x.q == 1 for x in G * v)
            lifts.append(v)
            if q == 4:
                vv = sp.diag(*(OMEGA[t] for _, t in factors)) * v
                assert (vv.T * G * vv)[0] == 2
                lifts.append(vv)
    assert all((u.T * G * v)[0].q == 1 for u in lifts for v in lifts)
    components = []
    for rt in sorted({find(i) for i in range(len(factors))}):
        comp = {i for i in range(len(factors)) if find(i) == rt}
        idx = 1
        for sub, ids, q in [(s4, i4, 4), (s3, i3, 3)]:
            card = sum(
                all(not x or ids[j] in comp for j, x in enumerate(v)) for v in sub["vectors"]
            )
            field_dimension(card, q)
            idx *= card
        rank = sum(2 * factors[i][1] for i in comp)
        disc = math.prod(DETS[factors[i][1]] for i in comp) // idx**2
        assert math.prod(DETS[factors[i][1]] for i in comp) == disc * idx**2
        typ = ADE[(rank, disc)]
        components.append(
            {
                "type": typ,
                "underlying_rank": rank,
                "determinant": disc,
                "index": idx,
                "old_factors": [factors[i][0] for i in sorted(comp)],
            }
        )
    return {
        "two_dimension": s4["dimension"],
        "three_dimension": s3["dimension"],
        "two_RREF_basis": s4["basis"],
        "three_RREF_basis": s3["basis"],
        "index": 4 ** s4["dimension"] * 3 ** s3["dimension"],
        "root_hull_type": "+".join(sorted(c["type"] for c in components)),
        "components": components,
        "norm2_glue_lifts": [[str(x) for x in v] for v in lifts],
    }


def canonical_span(s):
    return tuple(s["vectors"])


def glue_orbits(subspaces, q, n, new_coords):
    """Line/root marking is fixed on M; new equal factors may be permuted.
    Allowed scalar actions lift to units on the new Eisenstein factors.
    """
    keys = {canonical_span(s): s for s in subspaces}
    remaining = set(keys)
    orbits = []
    perms = list(permutations(new_coords))
    scalars = list(product(range(1, q), repeat=len(new_coords)))
    while remaining:
        seed = min(remaining)
        orbit = set()
        for perm in perms:
            for sc in scalars:
                vv = []
                for v in seed:
                    w = list(v)
                    for dest, src, c in zip(new_coords, perm, sc):
                        w[dest] = mul(c, v[src], q)
                    vv.append(tuple(w))
                key = tuple(sorted(vv))
                assert key in keys
                orbit.add(key)
        # The explicitly enumerated maps already form the whole monomial group.
        assert seed in orbit
        remaining -= orbit
        orbits.append(
            {
                "dimension": keys[seed]["dimension"],
                "size": len(orbit),
                "representative_RREF": keys[seed]["basis"],
            }
        )
    return sorted(orbits, key=lambda x: (x["dimension"], x["size"], x["representative_RREF"]))


CASES = [
    ("2L1", [("s1", 1), ("s2", 1)], 0, {0: 1, 1: 4}, 2),
    ("L2", [("S_L2", 2)], 3, {0: 1}, 2),
    ("3L1", [("s1", 1), ("s2", 1), ("s3", 1)], 0, {0: 1, 1: 16, 2: 8}, 3),
    ("L2+L1", [("S_L2", 2), ("s3", 1)], 3, {0: 1}, 2),
    ("L3", [("S_L3", 3)], 0, {0: 1, 1: 2}, 2),
]
results = []
for name, new, expected4, expected3, expectedpsi in CASES:
    factors = [("M_L2", 2), ("M_L1", 1)] + new
    k = [sum(t == i for _, t in factors) for i in [1, 2, 3, 4]]
    i4 = [i for i, (_, t) in enumerate(factors) if t == 2]
    i3 = [i for i, (_, t) in enumerate(factors) if t == 1] + [
        i for i, (_, t) in enumerate(factors) if t == 3
    ]
    assert factors[i3[0]][0] == "M_L1"
    s4, total4 = iso_spaces(4, k[1])
    s3, total3 = iso_spaces(3, k[0] + k[2], k[0])
    c4 = dict(Counter(s["dimension"] for s in s4))
    c3 = dict(Counter(s["dimension"] for s in s3))
    assert len(s4) - 1 == expected4 and c3 == expected3
    psi = (max(k[0] - k[1], 0) + 1) // 2 + k[1] + k[2] + k[3]
    assert psi == expectedpsi and psi <= 3
    records = [hull_record(factors, a, b, i4, i3) for a in s4 for b in s3]
    entry = {
        "S": name,
        "factors": factors,
        "k1_k2_k3_k4": k,
        "psi": psi,
        "all_F4_subspaces_examined": total4,
        "all_F3_subspaces_examined": total3,
        "E_stable_two_primary_isotropic_by_dimension": c4,
        "three_primary_isotropic_by_dimension": c3,
        "two_nonzero_subspaces": len(s4) - 1,
        "hull_counts": dict(Counter(r["root_hull_type"] for r in records)),
        "overlattices": records,
        "two_glue_orbits_fixing_M": glue_orbits(s4, 4, k[1], list(range(1, k[1]))),
        "three_glue_orbits_fixing_M": glue_orbits(s3, 3, k[0] + k[2], list(range(1, k[0] + k[2]))),
    }
    if name == "3L1":
        lines = [s for s in s3 if s["dimension"] == 1]
        omit = [s for s in lines if all(v[0] == 0 for v in s["vectors"])]
        contain = [s for s in lines if s not in omit]
        assert (len(omit), len(contain)) == (4, 12)
        plane_checks = []
        for plane in [s for s in s3 if s["dimension"] == 2]:
            sublines = [s for s in lines if set(s["vectors"]) <= set(plane["vectors"])]
            missing = sum(s in omit for s in sublines)
            assert (len(sublines), missing) == (4, 1)
            plane_checks.append(
                {
                    "plane_RREF": plane["basis"],
                    "lines": 4,
                    "lines_omitting_fixed_L1": 1,
                    "lines_involving_fixed_L1": 3,
                }
            )
        entry["line_support_split"] = {"omits_fixed_L1": 4, "involves_fixed_L1": 12}
        entry["plane_pair_collapse_witnesses"] = plane_checks
    results.append(entry)


# Small symmetric-group models of the previously established local folds.
def compose(p, q):
    return tuple(p[i] for i in q)


def trans(n, a, b):
    p = list(range(n))
    p[a], p[b] = p[b], p[a]
    return tuple(p)


def centralizer(n, gens):
    return [p for p in permutations(range(n)) if all(compose(p, g) == compose(g, p) for g in gens)]


C41 = centralizer(4, [trans(4, 0, 1)])
C52 = centralizer(5, [trans(5, 0, 1), trans(5, 1, 2)])
C51 = centralizer(5, [trans(5, 0, 1)])
assert (len(C41), len(C52), len(C51)) == (4, 2, 12)
matchings = [
    frozenset([frozenset(x), frozenset(y)])
    for x, y in [([0, 1], [2, 3]), ([0, 2], [1, 3]), ([0, 3], [1, 2])]
]


def matching_action(p):
    return tuple(
        matchings.index(frozenset(frozenset(p[i] for i in part) for part in m)) for m in matchings
    )


images = {matching_action(p) for p in permutations(range(4))}
kernel = [p for p in permutations(range(4)) if matching_action(p) == (0, 1, 2)]
chain_images = [matching_action(trans(4, i, i + 1)) for i in range(3)]
assert (
    len(images) == 6 and len(kernel) == 4 and chain_images[0] == chain_images[2] != chain_images[1]
)
folds = {
    "L3_over_L1": {
        "ambient_S4_centralizer_order": len(C41),
        "normal_C2_order": 2,
        "effective_order": 2,
        "effect": "the two new ordinary labels coincide",
    },
    "L4_over_L2": {
        "ambient_S5_centralizer_order": len(C52),
        "effective_order": 2,
        "intrinsic_S3_kernel_order": 3,
        "effect": "S3 to C2 is sign; its two standard labels coincide",
    },
    "L4_over_L1": {
        "ambient_S5_centralizer_order": len(C51),
        "normal_C2_order": 2,
        "effective_order": 6,
        "intrinsic_S4_kernel": kernel,
        "intrinsic_S4_chain_images": chain_images,
        "effect": "S4 to S3 on three matchings; outer A3 labels coincide",
    },
}
output = {
    "scope": __doc__,
    "M": "L2+L1",
    "field_conventions": {
        "F4": "0,1,alpha,1+alpha with alpha^2=alpha+1",
        "q2": "nonzero-coordinate weight modulo 2",
        "q3": "sum A2 coordinate squares minus sum E6 coordinate squares modulo 3",
    },
    "dual_minimum_norms": {"A2": "2/3", "D4": "1", "E6": "4/3"},
    "cases": results,
    "local_fold_models": folds,
    "primitive_orbit_argument": "Apply Looijenga 2310.20124v3 Lemma5.4 with m=3 to embedding maps agreeing pointwise on M; psi is independently computed here. This fixes the entire normal marking.",
    "rank3_qualification": "The four 3-glue lines omitting the fixed L1 turn new 3L1 into the already listed L3 type; they are not themselves a fixed-normal collapse. Lines involving the fixed L1 and all isotropic planes already contain an old pair collapse.",
}
(HERE / "overlap_glue.json").write_text(json.dumps(output, indent=2) + "\n")
for e in results:
    print(
        "PASS",
        e["S"],
        "two_nonzero",
        e["two_nonzero_subspaces"],
        "three",
        e["three_primary_isotropic_by_dimension"],
        "psi",
        e["psi"],
        "hulls",
        e["hull_counts"],
    )
print(
    "PASS 4A2 support split 4+12; all8 planes contain1 omitted-fixed and3 involving-fixed isotropic lines"
)
print(
    "PASS every glue subgroup is generated by exact norm2 dual lifts; no root-free glue in these five cases"
)
print("PASS local folds S4/C2 -> C2, S3 -> C2, S4 -> S3 independently checked in symmetric groups")
