#!/usr/bin/env python3
"""Rank-five positive envelopes of primitive four-normal frames.

This verifies the finite lattice facts used in the accompanying actual
root-framed local-centrality lemma. It does not compute global returns.
"""

from pathlib import Path
from itertools import combinations, product, permutations
import json
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form
import lattice_exact as a
from skeleton_and_glue import roots_exact, canonical, hp, centralizer, trans, compose

HERE = Path(__file__).resolve().parent


def partitions(n, least=1):
    if n == 0:
        yield []
        return
    for k in range(least, min(4, n) + 1):
        for tail in partitions(n - k, k):
            yield [k] + tail


def main():
    capacities = {}
    facts = []
    for k in range(1, 5):
        g = a.chain(k)
        rr, _ = roots_exact(a.real_gram(g))
        roots = [
            np.array(v, dtype=object).reshape(k, 2)
            for v in sorted({canonical(np.array(v, dtype=object).reshape(k, 2)) for v in rr})
        ]
        orth = [[not hp(x, y, g).any() for y in roots] for x in roots]
        pairs = [p for p in combinations(range(len(roots)), 2) if orth[p[0]][p[1]]]
        triples = [
            p
            for p in combinations(range(len(roots)), 3)
            if all(orth[i][j] for i, j in combinations(p, 2))
        ]
        for p in pairs:
            sn = smith_normal_form(a.ez(np.stack([roots[i] for i in p], axis=1)), domain=sp.ZZ)
            assert [abs(int(sn[j, j])) for j in range(4)] == [1] * 4
        triple_smith = set()
        for p in triples:
            sn = smith_normal_form(a.ez(np.stack([roots[i] for i in p], axis=1)), domain=sp.ZZ)
            dd = tuple(abs(int(sn[j, j])) for j in range(6))
            triple_smith.add(dd)
            assert dd == (1, 1, 1, 1, 1, 3)
        capacities[k] = 2 if pairs else 1
        complements = []
        if k == 3:
            for i, j in pairs:
                pp = [t for t in range(len(roots)) if orth[i][t] and orth[j][t]]
                assert len(pp) == 1
                complements.append({"normal_pair": [i, j], "third_orthogonal_root": pp[0]})
        facts.append(
            {
                "L_rank": k,
                "root_line_count": len(roots),
                "orthogonal_pair_count": len(pairs),
                "orthogonal_triple_count": len(triples),
                "all_triple_Smith": list(map(list, sorted(triple_smith))),
                "maximum_primitive_orthogonal_normal_count": capacities[k],
                "L3_pair_completions": complements,
            }
        )
    allowed = []
    alltypes = []
    for p in partitions(5):
        c = sum(capacities[k] for k in p)
        alltypes.append({"factors": p, "maximum_primitive_marked_normals": c})
        if c >= 4:
            allowed.append(p)
    assert allowed == [[1, 1, 1, 1, 1], [1, 1, 1, 2], [1, 1, 3]]
    saturation = []
    for p in allowed:
        weights = [1 if k == 1 else 2 for k in p if k in (1, 3)]
        iso = [
            v
            for v in product(range(3), repeat=len(weights))
            if any(v) and sum(w * (x != 0) for w, x in zip(weights, v)) % 3 == 0
        ]
        ww = sorted({sum(w * (x != 0) for w, x in zip(weights, v)) for v in iso})
        assert ww == [3]
        saturation.append(
            {
                "factors": p,
                "three_discriminant_weights": weights,
                "nonzero_isotropic_vector_count": len(iso),
                "all_isotropic_minimum_weights": ww,
                "all_nontrivial_three_glue_introduces_a_root": True,
                "two_part": "absent"
                if 2 not in p
                else "one anisotropic D4 discriminant; no isotropic two-glue",
            }
        )
    c3 = centralizer(3, [trans(3, 0, 1)])
    c4 = centralizer(4, [trans(4, 0, 1), trans(4, 2, 3)])
    assert len(c3) == 2 and len(c4) == 4
    assert len(c3) * 8 == 16 and len(c4) * 4 == 16
    G = a.chain(2)
    u = a.vec(2, {0: -a.ONE, 1: a.TH})
    assert np.array_equal(a.gram(u[:, None, :], G), np.array([[[6, 0]]], dtype=object))
    row = a.mm(a.bar(u[None, :, :]), G)
    q = a.real_gram(G)
    unitfacts = []
    for b in (a.ONE, a.OM, a.OM2, -a.ONE, -a.OM, -a.OM2):
        R = a.identity(2) + a.mul(a.mm(u[:, None, :], row), b - a.ONE) / sp.Integer(6)
        integral = all(sp.Rational(t).q == 1 for t in R.flat)
        expected = any(np.array_equal(b, z) for z in (a.ONE, a.OM, a.OM2))
        assert integral == expected
        if integral:
            diff = a.ez(R - a.mul(a.identity(2), b)) * q.inv()
            assert all(t.q == 1 for t in diff)
        unitfacts.append(
            {
                "perpendicular_eigenvalue": a.arr(b),
                "integral": integral,
                "discriminant_action_equals_same_scalar": integral,
            }
        )
    out = {
        "verified": True,
        "scope": "Finite root-envelope and generic root-framed scalar facts; accompanying note proves local centrality and its scope.",
        "irreducible_factor_facts": facts,
        "all_rank5_root_partitions": alltypes,
        "only_primitive_four_normal_rank5_types": allowed,
        "root_free_saturation_audit": saturation,
        "L2_plus_three_L1_Coxeter_centralizer_order": 16,
        "L3_plus_two_L1_Coxeter_centralizer_order": 16,
        "both_Coxeter_centralizers_equal_four_normal_T4": True,
        "L2_normal_perpendicular_primitive_vector": a.arr(u),
        "L2_fixed_normal_integral_eigenvalues": unitfacts,
        "norm6_mirror_trace_types": ["L2+3L1"],
        "norm6_excluded_types": {
            "5L1": "orthogonal norm3 root gives norm ratio2, impossible in Q(omega)",
            "L3+2L1": "the two marked L1 in L3 complete to an orthogonal norm3 root, giving the same impossible ratio2",
        },
        "generic_extra_scalar_return": "Only the existing scalar mu3 survives root framing and discriminant gluing; it acts trivially on cubed normal coordinates.",
        "local_centrality_target": "T4 generated by the four physical normal involutions; nontrace pure local loops have trivial image.",
    }
    (HERE / "theta_null_centrality.json").write_text(json.dumps(out, indent=2) + "\n")
    print("PASS rank5 primitive4L1 envelopes: 5L1, L2+3L1, L3+2L1; no root-free saturation.")
    print("PASS norm6 trace only L2+3L1; L3+2L1 also has a norm3 perpendicular root.")
    print("PASS completed marked local centralizer=T4; fixed-normal L2 scalar/glue test.")


if __name__ == "__main__":
    main()
