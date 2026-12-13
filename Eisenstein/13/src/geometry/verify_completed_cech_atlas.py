#!/usr/bin/env python3
"""Finite labels and literal face paths in a genuine completed Coxeter atlas.

This does NOT assert that a framed arithmetic pullback is that atlas.
The distinction is material: a raw orthogonal Hessian triple can carry
noncommuting completed labels at its common vertex.
"""

from itertools import permutations, product, combinations
from collections import Counter
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent


def comp(p, q):
    return tuple(p[q[i]] for i in range(len(p)))


def inv(p):
    return tuple(p.index(i) for i in range(len(p)))


def trans(n, i, j):
    p = list(range(n))
    p[i], p[j] = p[j], p[i]
    return tuple(p)


def conjugate(g, t):
    return comp(comp(g, t), inv(g))


def graph_kind(edges):
    unique = set(edges)
    if len(unique) == 1:
        return "all_equal"
    if len(unique) == 2:
        e, f = unique
        return "two_equal_other_commuting" if set(e).isdisjoint(f) else "two_equal_other_braided"
    vertices = set(sum((list(e) for e in unique), []))
    degree = Counter(v for e in unique for v in e)
    if len(vertices) == 3:
        return "dependent_S3"
    if len(vertices) == 4:
        return "S4_star" if max(degree.values()) == 3 else "S4_chain"
    if len(vertices) == 5:
        return "S3_times_S2"
    assert len(vertices) == 6
    return "three_distinct_commuting"


def main():
    out = {
        "verified": True,
        "scope": "Finite quotient-stack label classes and literal face paths in the completed atlas. Identification with the full arithmetic parent tube is a separate prerequisite.",
        "tube_nerve_formula": "[U x Ref(W)^(n+1) / W]; component stabilizer is the common centralizer of its ordered reflection labels.",
    }
    for n in [4, 5]:
        group = list(permutations(range(n)))
        s = trans(n, 0, 1)
        h = [g for g in group if comp(g, s) == comp(s, g)]
        refs = {trans(n, i, j): (i + 1, j + 1) for i, j in combinations(range(n), 2)}
        unseen = set(refs)
        orbits = []
        while unseen:
            t = next(iter(unseen))
            orb = {conjugate(g, t) for g in h}
            unseen -= orb
            label = (
                "diagonal"
                if t == s
                else ("distinct_commuting" if comp(s, t) == comp(t, s) else "braided")
            )
            centralizer = [g for g in h if comp(g, t) == comp(t, g)]
            orbits.append(
                {
                    "type": label,
                    "reflection_orbit_size": len(orb),
                    "double_coset_size": len(h) * len(orb),
                    "component_vertical_stabilizer_order": len(centralizer),
                }
            )
        assert len(orbits) == 3 and sum(r["double_coset_size"] for r in orbits) == len(group)
        triples = Counter(graph_kind(edges) for edges in product(refs.values(), repeat=3))
        assert sum(triples.values()) == len(refs) ** 3
        out[f"S{n}"] = {
            "order": len(group),
            "single_parent_centralizer_order": len(h),
            "double_components": sorted(orbits, key=lambda r: r["type"]),
            "all_ordered_triples": sum(triples.values()),
            "ordered_triple_type_counts": dict(triples),
        }
    # The three known faces of a genuine chain plus an isolated reflection.
    paths = {
        "s_t_l": {
            "z": [1, 1, 1, -3],
            "w": 0,
            "expected_equal_pairs": [[1, 2], [1, 3], [2, 3]],
            "type": "S3 times S2",
        },
        "s_u_l": {
            "z": [1, 1, -1, -1],
            "w": 0,
            "expected_equal_pairs": [[1, 2], [3, 4]],
            "type": "S2 cubed",
        },
        "t_u_l": {
            "z": [-3, 1, 1, 1],
            "w": 0,
            "expected_equal_pairs": [[2, 3], [2, 4], [3, 4]],
            "type": "S3 times S2",
        },
    }
    for path in paths.values():
        assert sum(path["z"]) == 0
        actual = [
            [i + 1, j + 1] for i, j in combinations(range(4), 2) if path["z"][i] == path["z"][j]
        ]
        assert actual == path["expected_equal_pairs"]
        path["parameterization"] = (
            "multiply all z-coordinates by a, with a != 0; w=0; limit a=0 is the common quadruple vertex"
        )
    out["genuine_S4_chain_plus_external_S2_face_paths"] = paths
    out["genuine_S4_star_reduction"] = {
        "four_labels": [[1, 2], [1, 3], [1, 4], [2, 3]],
        "other_face_types": [
            graph_kind(face) for face in combinations([(1, 2), (1, 3), (1, 4), (2, 3)], 3)
        ][1:],
    }
    assert sorted(out["genuine_S4_star_reduction"]["other_face_types"]) == [
        "S4_chain",
        "S4_chain",
        "dependent_S3",
    ]
    a, b, c = trans(4, 0, 1), trans(4, 2, 3), trans(4, 0, 2)
    assert comp(a, b) == comp(b, a) and comp(a, c) != comp(c, a) and comp(b, c) != comp(c, b)
    out["raw_strict_triple_warning"] = {
        "example_labels": [[1, 2], [3, 4], [1, 3]],
        "commuting_pair_count": 1,
        "all_three_labels_fix_the_Coxeter_origin": True,
        "consequence": "A raw orthogonal triple at a strict L3 vertex cannot be declared an all-commuting completed triple without a source-component theorem.",
    }
    (HERE / "completed_cech_atlas.json").write_text(json.dumps(out, indent=2) + "\n")
    print("PASS: full S4/S5 reflection-label nerve; all triple types; exact S4 x S2 face paths.")
    print("CAUTION: the arithmetic full-parent/source identification remains a separate lemma.")


if __name__ == "__main__":
    main()
