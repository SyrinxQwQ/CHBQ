#!/usr/bin/env python3
"""Finite tuple and four-face checks for the completed-label repair.

This deliberately does not assert that an arithmetic normalization is
the completed-label incidence stack; that is a separate source theorem.
"""

from collections import Counter
from itertools import combinations, permutations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def triple_type(edges):
    vertices = set(sum((list(e) for e in edges), []))
    remaining = set(vertices)
    components = []
    while remaining:
        seed = min(remaining)
        seen = {seed}
        while True:
            extra = {v for a, b in edges if a in seen or b in seen for v in (a, b)}
            if extra <= seen:
                break
            seen |= extra
        remaining -= seen
        components.append(len(seen))
    components.sort()
    if components == [2, 2, 2]:
        return "S2^3"
    if components == [2, 3]:
        return "S2 x S3"
    if components == [3]:
        return "dependent S3"
    assert components == [4]
    degrees = Counter(v for edge in edges for v in edge)
    return "S4 star" if max(degrees.values()) == 3 else "S4 chain"


def edge_word(i, j):
    assert i != j
    return [(min(i, j), max(i, j), 1 if i < j else -1)]


def defect(i, j, k):
    return edge_word(i, j) + edge_word(j, k) + edge_word(k, i)


def reduce(word):
    answer = []
    for x in word:
        if answer and answer[-1][:2] == x[:2] and answer[-1][2] == -x[2]:
            answer.pop()
        else:
            answer.append(x)
    return answer


def main():
    reports = {}
    for m in (4, 5, 6):
        edges = list(combinations(range(1, m + 1), 2))
        counts = Counter(triple_type(t) for t in permutations(edges, 3))
        assert sum(counts.values()) == len(edges) * (len(edges) - 1) * (len(edges) - 2)
        reports[f"S{m}"] = dict(counts)

    i, j, k, l = 0, 1, 2, 3
    lhs = reduce(defect(i, j, k) + defect(i, k, l))
    rhs = reduce(edge_word(i, j) + defect(j, k, l) + edge_word(j, i) + defect(i, j, l))
    assert lhs == rhs
    cyclic = reduce(edge_word(i, j) + defect(j, k, i) + edge_word(j, i))
    assert cyclic == reduce(defect(i, j, k))

    # C2 coefficients of the primitive four-orthogonal faces.
    normal = {i: 1, j: 2, k: 4, l: 8}
    left = (normal[i] ^ normal[j] ^ normal[k]) ^ (normal[i] ^ normal[k] ^ normal[l])
    right = (normal[j] ^ normal[k] ^ normal[l]) ^ (normal[i] ^ normal[j] ^ normal[l])
    assert left ^ right == 15

    # Same S4 x S2 chart for the external-axis chain argument.
    # Factor S2 acts as w -> -w; the points used all have w=0.
    curve_points = [(1, 1, 1, -3), (1, 1, -1, -1), (-3, 1, 1, 1)]
    point_stabilizers = []
    for point in curve_points:
        stabilizer = [
            p for p in permutations(range(4)) if tuple(point[p[a]] for a in range(4)) == point
        ]
        point_stabilizers.append(2 * len(stabilizer))
    assert point_stabilizers == [12, 8, 12]

    star = [(1, 2), (1, 3), (1, 4), (2, 3)]
    other_faces = [triple_type(tuple(star[r] for r in range(4) if r != omit)) for omit in (0, 1, 2)]
    assert Counter(other_faces) == Counter({"S4 chain": 2, "dependent S3": 1})
    s5point = (1, 1, 1, 1, -4)
    stabilizer5 = [
        p for p in permutations(range(5)) if tuple(s5point[p[a]] for a in range(5)) == s5point
    ]
    assert len(stabilizer5) == 24

    report = {
        "verified": True,
        "scope": "Finite labelled tuple and formal comparison-word audit only; actual source identification is not asserted.",
        "ordered_distinct_triple_counts": reports,
        "four_face_identity_in_free_edge_groupoid": True,
        "cyclic_defect_identity_in_free_edge_groupoid": True,
        "orthogonal_four_face_residual_mask": 15,
        "chain_facets_same_chart": {
            "ambient_local_group": "S4 x S2",
            "curve_points_a_equal_1": curve_points,
            "exact_point_stabilizer_orders": point_stabilizers,
            "types": ["S3 x S2", "S2^3", "S3 x S2"],
        },
        "star_other_three_face_types": other_faces,
        "L4_to_L3_curve_point": s5point,
        "L4_to_L3_exact_point_stabilizer_order": 24,
        "remaining_geometric_hypotheses": [
            "The full arithmetic parent and its fibre products equal the completed-label tube incidence.",
            "Parent, pair, and braid-flag covers and comparisons exist on the entire sources.",
            "Mixed enhancement arrows connect the required actual components, with full return equivariance.",
        ],
    }
    output = HERE / "completed_label_finite_audit.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
