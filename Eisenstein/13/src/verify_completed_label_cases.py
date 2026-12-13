#!/usr/bin/env python3
"""Exhaust the possible graphs of three completed reflection labels.

Any three transpositions move at most six letters. This finite calculation
checks case completeness and exact facet stabilizers; it does not construct
the required arithmetic-to-completed-source comparison.
"""

from collections import Counter
from itertools import combinations, permutations, product
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent


def graph_type(labels):
    edges = set(labels)
    if len(edges) == 1:
        return "one_label"
    if len(edges) == 2:
        aa, bb = list(edges)
        return "two_labels_braid" if set(aa) & set(bb) else "two_labels_orthogonal"
    vertices = set().union(*(set(edge) for edge in edges))
    unseen, components = set(vertices), []
    while unseen:
        block, todo = set(), [next(iter(unseen))]
        while todo:
            vertex = todo.pop()
            if vertex in block:
                continue
            block.add(vertex)
            todo.extend(v for edge in edges if vertex in edge for v in edge)
        unseen -= block
        components.append(block)
    sizes = sorted(map(len, components))
    if sizes == [2, 2, 2]:
        return "orthogonal_triple"
    if sizes == [2, 3]:
        return "mixed_S2_S3"
    if sizes == [3]:
        return "dependent_S3"
    assert sizes == [4]
    degrees = sorted(sum(v in edge for edge in edges) for v in vertices)
    if degrees == [1, 1, 1, 3]:
        return "S4_star"
    assert degrees == [1, 1, 2, 2]
    return "S4_chain"


def point_stabilizer_order(coords):
    return sum(tuple(coords[k] for k in pp) == coords for pp in permutations(range(len(coords))))


def main():
    counts, representatives = Counter(), {}
    edges = list(combinations(range(1, 7), 2))
    for labels in product(edges, repeat=3):
        kind = graph_type(labels)
        counts[kind] += 1
        representatives.setdefault(kind, labels)
    assert sum(counts.values()) == 15**3
    assert len(counts) == 8

    # A nonzero parameter a is scaled to 1; all coordinates are exact.
    facet_data = []
    for face, coords, expected in [
        ("s,t,l", (1, 1, 1, -3), 12),
        ("s,u,l", (1, 1, -1, -1), 8),
        ("t,u,l", (-3, 1, 1, 1), 12),
    ]:
        order = 2 * point_stabilizer_order(coords)  # external w=0, C2 fixes it
        assert order == expected
        assert sum(coords) == 0
        facet_data.append(
            {
                "face": face,
                "coordinates_at_a_1": list(coords) + [0],
                "exact_point_stabilizer_order": order,
            }
        )
    assert point_stabilizer_order((1, 1, 1, 1, -4)) == 24
    star_quad = [(1, 2), (1, 3), (1, 4), (2, 3)]
    star_faces = [graph_type(tuple(star_quad[k] for k in ids)) for ids in combinations(range(4), 3)]
    assert sorted(star_faces) == sorted(["S4_star", "S4_chain", "S4_chain", "dependent_S3"])

    result = {
        "status": "passed",
        "ordered_triples": 15**3,
        "scope": "universal three-transposition case list and same-chart facet curves",
        "case_counts": dict(sorted(counts.items())),
        "representatives": representatives,
        "S4_times_S2_facets": facet_data,
        "S5_to_S4_curve": {"coordinates_at_a_1": [1, 1, 1, 1, -4], "stabilizer_order": 24},
        "star_four_faces": star_faces,
        "unproved_by_this_script": "identification of the actual arithmetic completed source with these tuple charts",
    }
    (HERE / "completed_label_cases.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        "PASS: 3375 ordered triples, 8 exhaustive types, three exact S4 x S2 facets, and S5 specialization."
    )


if __name__ == "__main__":
    main()
