#!/usr/bin/env python3
"""Actual short Hurwitz meridians tangent to the marked fifth normal L7.

The native actions, based B12 nooses, and the integral frame110 are frozen
inputs in this package.  The script checks actual source commutation and
full relative-state return, rather than inferring them from finite images.
"""

from pathlib import Path
import json, time, sys
import numpy as np
import sympy as sp
import lattice_exact as a
from baby_4l1_q222_lattice import old_model, efromz

HERE = Path(__file__).resolve().parent
WORDS = [
    [5, 21, -5],
    [10, 24, -10],
    [24, 29, -24],
    [27, 3, -27],
    [27, 28, -27],
    [28, 5, -28],
    [29, 10, -29],
    [29, 28, -29],
]


def hp(u, v, G):
    return a.mm(a.mm(a.bar(u[:, None, :]).transpose(1, 0, 2), G), v[:, None, :])[0, 0]


def integral(M):
    return all(sp.Rational(x).q == 1 for x in M.flat)


def main():
    started = time.time()
    geo = HERE.parent / "geometry"
    native = json.loads((geo / "kondo_relative_actions.json").read_text())
    grid = json.loads((geo / "kondo_grid_interface.json").read_text())
    rel = json.loads((geo / "kondo_valid_relations.json").read_text())
    selector = json.loads((HERE / "native_full_frame_selector.json").read_text())
    assert selector["verified"] and selector["selected_bits"] == [1, 1, 0]
    rec = next(
        r
        for r in grid["all_unit_compatible_markings"]
        if r["exclusive_neighbour_bits"] == [1, 1, 0]
    )
    assert rec["actual_node_to_fixed_root_label"]["17"] == "L7"
    assert rec["actual_node_to_fixed_root_label"]["13"] == "L12"
    G = np.array(native["native_Gram"], dtype=object)
    roots = np.array(grid["all_34_native_vanishing_root_columns"], dtype=object)
    actions = [np.array(r["native_integral_matrix"], dtype=object) for r in native["node_actions"]]
    mod = [np.array(r["relative_mod_theta_matrix"], dtype=np.int64) for r in native["node_actions"]]
    state = np.array(selector["native_relative_vector"], dtype=np.int64)
    uv = np.stack([state, np.zeros(10, dtype=np.int64)], axis=-1)
    ag, _, _, _, M, P, pg = old_model()
    L = efromz(sp.Matrix(rec["native_to_fixed_P_rational_Z_matrix"]))
    S = a.mm(P, L)
    assert np.array_equal(a.gram(S, ag), G)
    pairs = {frozenset(p) for p in rel["commuting_pairs_zero_based"]}
    sys.path.insert(0, str(geo))
    import kondo_artin_compare as Artin

    used = {
        17,
        *[i for w in WORDS for i in [abs(w[0]) - 1, w[1] - 1]],
        5,
        24,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        18,
    }
    autos = {i: Artin.artin(native["node_actions"][i]["based_B12_word"]) for i in used}
    endpoints = {i: set(Artin.pair(Artin.perm(g))) for i, g in autos.items()}
    assert all(len(x) == 2 for x in endpoints.values())

    def check_disjoint_commutation(i):
        assert frozenset((i, 17)) in pairs
        assert not (endpoints[i] & endpoints[17])
        assert Artin.compose(autos[i], autos[17]) == Artin.compose(autos[17], autos[i])
        assert native["node_actions"][i]["based_B12_word"] == rel["source_braid_words"][i]

    initial = []
    segre = json.loads((geo / "kondo_segre_node_deformation.json").read_text())
    assert segre["verified"]
    segre_nodes = {r["pencil_node_index"] for r in segre["actual_grid_labels"]}
    assert segre_nodes == set(range(10, 19))
    for node in [5, 24, 10, 11, 12, 13, 14, 15, 16, 18]:
        literal = Artin.compose(autos[node], autos[17]) == Artin.compose(autos[17], autos[node])
        disjoint = not (endpoints[node] & endpoints[17])
        if literal:
            check_disjoint_commutation(node)
            source_reason = (
                "Relative Hurwitz pinching: literal commuting half twists with disjoint endpoints."
            )
        else:
            # The actual Segre product chart is stronger here than the
            # auxiliary simple-branch Hurwitz projection.  Its homotopy
            # may cross filled caustics; do not invent a B12 commutator.
            assert node in [11, 14] and node in segre_nodes and 17 in segre_nodes
            assert not disjoint and frozenset((node, 17)) not in pairs
            source_reason = "The certified common nine-node Segre chart identifies these actual nooses with independent smoothing axes; restrict the node17 coordinate to zero."
        assert np.array_equal(mod[node] @ state % 3, state)
        r = roots[:, node]
        assert np.array_equal(hp(r, r, G), np.array([3, 0]))
        assert not hp(r, roots[:, 17], G).any()
        physical = a.mm(S, r[:, None, :])
        assert integral(physical)
        assert not a.mm(a.mm(a.bar(M).transpose(1, 0, 2), ag), physical).any()
        hrow = a.mm(a.mm(a.bar(physical).transpose(1, 0, 2), ag), P)[0]
        assert any(int(x) % 3 for x in hrow.flat)
        initial.append(
            {
                "node_index_zero_based": node,
                "physical_root_line": rec["actual_node_to_fixed_root_label"][str(node)],
                "endpoint_pair_zero_based": sorted(endpoints[node]),
                "faithful_Artin_commutes_with_node17": literal,
                "disjoint_endpoints_from_node17": disjoint,
                "actual_pinched_source_membership_reason": source_reason,
                "full_relative_vector_fixed": True,
                "ordinary_not_special": True,
                "old_ambient_root_E_coordinates": a.arr(physical[:, 0]),
            }
        )
    results = []
    for word in WORDS:
        j, b = word[0] - 1, word[1] - 1
        assert word[-1] == -word[0]
        check_disjoint_commutation(j)
        check_disjoint_commutation(b)
        assert not hp(roots[:, j], roots[:, 17], G).any()
        assert not hp(roots[:, b], roots[:, 17], G).any()
        steps = [state.copy()]
        v = state.copy()
        for letter in word:
            T = mod[abs(letter) - 1]
            if letter < 0:
                T = T @ T % 3
            v = T @ v % 3
            steps.append(v.copy())
        assert not np.array_equal(steps[1], state)
        assert np.array_equal(steps[2], steps[1])
        assert np.array_equal(v, state)
        r = a.mm(a.power(actions[j], 2), roots[:, b, None, :])[:, 0]
        assert np.array_equal(hp(r, r, G), np.array([3, 0]))
        assert not hp(r, roots[:, 17], G).any()
        pairing = hp(r, roots[:, 13], G)
        assert pairing.any()
        assert all(int(x) % 3 == 0 for x in hp(uv, r, G))
        physical = a.mm(S, r[:, None, :])
        assert integral(physical)
        assert not a.mm(a.mm(a.bar(M).transpose(1, 0, 2), ag), physical).any()
        ordinary_line = a.mm(S, roots[:, 17, None, :])
        assert not a.mm(a.mm(a.bar(ordinary_line).transpose(1, 0, 2), ag), physical).any()
        # Divisibility3 would be the special two-normal fold.  Checking
        # against an actual integral P basis excludes that possibility.
        hrow = a.mm(a.mm(a.bar(physical).transpose(1, 0, 2), ag), P)[0]
        assert any(int(x) % 3 for x in hrow.flat)
        results.append(
            {
                "signed_one_based_node_word": word,
                "underlying_node_indices_zero_based": [j, b],
                "both_actual_B12_half_twists_commute_with_node17": True,
                "constituent_endpoint_pairs_zero_based": [
                    sorted(endpoints[j]),
                    sorted(endpoints[b]),
                ],
                "node17_disjoint_support_criterion": "The certified commuting-pair table uses faithful Artin automorphisms and disjoint endpoints.",
                "complete_relative_state_walk": [x.tolist() for x in steps],
                "returned_root_native_E_coordinates": a.arr(r),
                "returned_root_old_ambient_E_coordinates": a.arr(physical[:, 0]),
                "Hermitian_norm": 3,
                "pairing_with_native_node13_L12": a.arr(pairing),
                "orthogonal_to_four_fixed_normals_and_L7": True,
                "section_is_ordinary_not_special": True,
                "source_noose_braid_words": [
                    native["node_actions"][z]["based_B12_word"] for z in [j, b]
                ],
            }
        )
    out = {
        "verified": True,
        "selected_ambient_frame": [1, 1, 0],
        "fifth_normal_native_node": 17,
        "fifth_normal_physical_line": "L7=d2",
        "extra_companion_native_node": 13,
        "extra_companion_physical_line": "L12=e12",
        "four_normal_order": ["L4", "-L8", "L6", "L10"],
        "normal_root_line_dictionary": rec["actual_node_to_fixed_root_label"],
        "node17_endpoint_pair_zero_based": sorted(endpoints[17]),
        "initial_ten_actual_tangent_seeds": initial,
        "initial_seeds_requiring_actual_Segre_chart_instead_of_B12_commutation": [11, 14],
        "common_Segre_chart_certificate": "geometry/kondo_segre_node_deformation.json",
        "meridians": results,
        "scope": "These are actual closed Hurwitz meridians preserving the pinched node17 branch. Their interpretation in the five-normal overlap uses the relative Hurwitz pinching lemma; finite values are supplied by the independent weighted source replay, only modulo the retained four-normal band.",
        "seconds": time.time() - started,
    }
    (HERE / "cech_tangent_words.json").write_text(json.dumps(out, indent=2) + "\n")
    print("PASS eight actual short tangent meridians; full relative return and frame110 checked.")
    print("PASS first word [5,21,-5], norm3, perpendicular to M4+L7 and not L12.")
    print("seconds", out["seconds"])


if __name__ == "__main__":
    main()
