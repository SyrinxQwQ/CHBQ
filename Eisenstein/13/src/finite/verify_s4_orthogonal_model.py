#!/usr/bin/env python3
"""Exact 528-point orthogonal model for the Y144 S4-tangent subgroup.

This verifies generation in the standard ten-dimensional F2 orthogonal
group. The binding to the named BiMM subgroup uses the published Y441
identification, separately from any geometric source map.
"""

import json
from pathlib import Path
import sys
import time
import numpy as np
from sympy.combinatorics import Permutation, PermutationGroup

HERE = Path(__file__).resolve().parent


def main():
    start = time.monotonic()
    names = ["a", "b1", "b2", "c2", "d2", "e2", "b3", "c3", "d3", "e3"]
    index = {name: i for i, name in enumerate(names)}
    edge_names = [
        ("a", "b1"),
        ("a", "b2"),
        ("b2", "c2"),
        ("c2", "d2"),
        ("d2", "e2"),
        ("a", "b3"),
        ("b3", "c3"),
        ("c3", "d3"),
        ("d3", "e3"),
    ]
    edges = [(index[a], index[b]) for a, b in edge_names]
    adjacency = [0] * 10
    for a, b in edges:
        adjacency[a] ^= 1 << b
        adjacency[b] ^= 1 << a

    def quadratic(x):
        return (x.bit_count() + sum(((x >> a) & 1) * ((x >> b) & 1) for a, b in edges)) % 2

    def bilinear(x, y):
        return sum(((y >> i) & 1) * (x & adjacency[i]).bit_count() for i in range(10)) % 2

    points = [x for x in range(1, 1 << 10) if quadratic(x)]
    assert len(points) == 528
    pindex = {x: i for i, x in enumerate(points)}
    generators = {
        name: Permutation([pindex[x ^ ((1 << j) if bilinear(x, 1 << j) else 0)] for x in points])
        for name, j in index.items()
    }
    full = PermutationGroup([generators[name] for name in names])
    full.schreier_sims()
    full_order = int(full.order())
    assert full_order == 50030759116800
    print("Full O10^-(2) order:", full_order, flush=True)
    assert len(full.orbit(0)) == 528

    def word(word_names):
        p = Permutation(list(range(len(points))))
        for name in word_names:
            p = p * generators[name]
        return p

    f2word = ["a", "b2", "c2", "d2", "b3", "c3", "b1"] * 9
    f2 = word(f2word)
    assert int(f2.order()) == 2
    moved = next(i for i in range(528) if f2(i) != i)
    normal = points[moved] ^ points[f2(moved)]
    assert quadratic(normal) == 1
    assert all(
        points[f2(k)] == x ^ (normal if bilinear(x, normal) else 0) for k, x in enumerate(points)
    )
    parent_names = [name for name in names if name != "e2"]
    parent = PermutationGroup([generators[name] for name in parent_names])
    parent.schreier_sims()
    parent_order = int(parent.order())
    assert parent_order == 94755225600
    assert full_order // parent_order == 528
    assert all(f2 * g == g * f2 for g in parent.generators)
    assert f2 in parent
    print("C_P(f2)=2 x Sp8(2) order:", parent_order, flush=True)

    # Bind this natural module to the inherited *faithful* Y442 model.
    # Its quotient by the explicitly detected normal C3 acts on 306936
    # Fischer transpositions. The Y441 subgroup has a 528-point orbit.
    # A synchronized BFS checks every generator edge of its conjugacy
    # with the natural nonsingular-vector action (5280 edges in total).
    work = HERE.parents[1]
    inherited = work / "eleven_b/group/reused/y442_triple_blocks.npz"
    old = np.load(inherited)
    q = old["quotient_generators"]
    transported_names = ["a", "b2", "c2", "d2", "e2", "b3", "c3", "d3", "e3", "b1"]
    f3word = ["a", "b3", "c3", "d3", "b2", "c2", "b1"] * 9
    f3 = word(f3word)
    moved3 = next(i for i in range(528) if f3(i) != i)
    normal3 = points[moved3] ^ points[f3(moved3)]
    assert all(
        points[f3(k)] == x ^ (normal3 if bilinear(x, normal3) else 0) for k, x in enumerate(points)
    )
    q_to_natural = {0: pindex[normal3]}
    orbit = [0]
    for x in orbit:
        for column, name in enumerate(transported_names):
            y = int(q[column, x])
            ny = int(generators[name](q_to_natural[x]))
            if y in q_to_natural:
                assert q_to_natural[y] == ny
            else:
                q_to_natural[y] = ny
                orbit.append(y)
    assert len(orbit) == 528 and len(set(q_to_natural.values())) == 528
    sys.path.insert(0, str(work / "mmgroup_runtime"))
    from mmgroup.bimm import P3_BiMM

    assert P3_BiMM(",".join(f3word)) == P3_BiMM("f3")
    print("Inherited Fischer quotient binding: 5280 labelled edges verified", flush=True)

    # Natural-module basis is determined by the actual ten Y144 roots.
    # q is nondegenerate; count of q=1 vectors identifies the minus type.
    bilinear_radical = [
        x for x in range(1 << 10) if all(bilinear(x, 1 << j) == 0 for j in range(10))
    ]
    assert bilinear_radical == [0]
    report = {
        "verified": True,
        "scope": "Exact natural orthogonal representation and orders; no geometric source assertion.",
        "field": 2,
        "dimension": 10,
        "type": "minus",
        "basis_labels": names,
        "quadratic_linear_coefficients": [1] * 10,
        "quadratic_cross_terms": [list(e) for e in edges],
        "nonisotropic_vector_count": 528,
        "radical_dimension": 0,
        "full_group_order": full_order,
        "full_generating_graph": "Y144",
        "parent_generators": parent_names,
        "parent_order": parent_order,
        "parent_structure": "C2 x Sp8(2)",
        "parent_index": 528,
        "Sp8_order": parent_order // 2,
        "f2_word": f2word,
        "f2_transvection_vector_integer": normal,
        "f2_transvection_vector_bits": [(normal >> i) & 1 for i in range(10)],
        "f2_permutation": [int(f2(i)) for i in range(528)],
        "nonisotropic_vectors": points,
        "generator_permutations": {
            name: [int(g(i)) for i in range(528)] for name, g in generators.items()
        },
        "inherited_fischer_binding": {
            "input": str(inherited.relative_to(work)),
            "inherited_generator_transport": transported_names,
            "inherited_base_point": 0,
            "natural_base_vector": normal3,
            "natural_base_vector_word": f3word,
            "orbit_size": 528,
            "checked_labelled_edges": 5280,
            "orbit_point_to_natural_index": [[x, q_to_natural[x]] for x in orbit],
            "physical_f3_word_verified_in_BiMM": True,
        },
        "schreier_sims_full_base": [int(i) for i in full.base],
        "schreier_sims_full_basic_orbit_lengths": [len(o) for o in full.basic_orbits],
        "schreier_sims_parent_base": [int(i) for i in parent.base],
        "schreier_sims_parent_basic_orbit_lengths": [len(o) for o in parent.basic_orbits],
        "elapsed_seconds": round(time.monotonic() - start, 3),
    }
    output = HERE / "s4_orthogonal_certificate.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print("Certificate:", output)
    print("Seconds:", report["elapsed_seconds"])


if __name__ == "__main__":
    main()
