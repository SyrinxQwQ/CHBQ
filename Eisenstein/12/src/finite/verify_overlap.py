#!/usr/bin/env python3
"""Exact finite certificates for twelve-ball overlap rigidity.

The group-theoretic upper bounds use the named published or inherited
theorems in finite_bounds.json. No geometric source factorization
or Cech descent is inferred merely from these computations.
"""

import argparse
import importlib.metadata
import itertools
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=HERE.parents[1] / "mmgroup_runtime")
    bundled_inputs = HERE / "inputs"
    parser.add_argument(
        "--inherited-root",
        type=Path,
        default=(bundled_inputs if (bundled_inputs / "group").is_dir() else HERE.parents[1] / "p7"),
    )
    args = parser.parse_args()
    sys.path.insert(0, str(args.runtime))
    import numpy as np
    from mmgroup import MM, Cocode
    from mmgroup.bimm import BiMM, P3_BiMM, AutP3, AutP3_BiMM

    start = time.perf_counter()
    identity = BiMM(1)
    checks = []

    def need(label, predicate):
        checks.append({"label": label, "passed": bool(predicate)})
        if not predicate:
            raise AssertionError(label)

    nodes = {f"{kind}{i}": P3_BiMM(f"{kind}{i}") for kind in ["P", "L"] for i in range(13)}
    y333 = ["a"] + [f"{letter}{i}" for i in (1, 2, 3) for letter in "bcd"]
    generators = {name: P3_BiMM(name) for name in y333 + ["e1", "e2"]}
    normal_words = {1: "a,b1,c1,d1,b2,c2,b3", 2: "a,b2,c2,d2,b3,c3,b1", 3: "a,b3,c3,d3,b1,c1,b2"}
    normal = {i: P3_BiMM(word) ** 9 for i, word in normal_words.items()}
    for i in normal:
        need(f"n{i}=f{i}", normal[i] == P3_BiMM(f"f{i}"))
        need(
            f"n{i} central in Y333",
            all(normal[i] * generators[x] == generators[x] * normal[i] for x in y333),
        )
    nu = normal[3]
    even_center = [normal[1] * normal[3], normal[2] * normal[3], normal[1] * normal[2]]
    standard_2a = MM("d", Cocode([2, 3]))
    center_certificates = []
    for index, element in enumerate(even_center):
        m, _, parity = element.decompose()
        cls, h = m.conjugate_involution()
        need(f"E nonzero {index} is 2A", parity == 0 and cls == 1 and m**h == standard_2a)
        center_certificates.append(
            {"center_index": index, "class": "2A", "word": str(m), "conjugator": str(h)}
        )

    # All six automorphisms of the three Y333 arms, including their action
    # on the three nonzero elements of Z(Y333').
    arm_data = {}
    arm_elements = {}
    gl2_actions = set()
    for sigma in itertools.permutations((1, 2, 3)):
        mapping = {"a": "a"}
        for letter in "ce":
            mapping.update({f"{letter}{i}": f"{letter}{sigma[i - 1]}" for i in (1, 2, 3)})
        p = AutP3(mapping)
        g = AutP3_BiMM(p)
        arm_elements[sigma] = g
        for name in y333:
            target = "a" if name == "a" else name[0] + str(sigma[int(name[-1]) - 1])
            need(f"arm {sigma} generator {name}", generators[name] ** g == generators[target])
        for i in normal:
            need(f"arm {sigma} center {i}", normal[i] ** g == normal[sigma[i - 1]])
        permutation = []
        for value in even_center:
            image = value**g
            matches = [j for j, candidate in enumerate(even_center) if image == candidate]
            need(f"arm {sigma} E image unique", len(matches) == 1)
            permutation.append(matches[0])
        gl2_actions.add(tuple(permutation))
        left, right, parity = g.decompose()
        need(f"arm {sigma} diagonal even", parity == 0 and left == right)
        arm_data[str(sigma)] = {
            "permutation": list(sigma),
            "order": int(g.order()),
            "E_nonzero_permutation": permutation,
            "left_word": str(left),
            "right_word": str(right),
            "point_permutation": list(map(int, p.point_map())),
        }
    need("all six GL2(2) actions occur", len(gl2_actions) == 6)
    for sigma, tau in itertools.product(arm_elements, repeat=2):
        product = tuple(tau[sigma[i] - 1] for i in range(3))
        need(
            f"S3 exact composition {sigma},{tau}",
            arm_elements[sigma] * arm_elements[tau] == arm_elements[product],
        )

    # The center of C2 x D has four odd elements. The four central shears
    # and the six arm actions realize the affine S4 action; fixing the
    # three independent physical odd normals removes all of this action.
    center_masks = [1, 2, 4, 7]
    affine_actions = set()
    for sigma in itertools.permutations((1, 2, 3)):
        for shift in (0, 3, 5, 6):
            images = []
            for mask in center_masks:
                image = sum(1 << (sigma[i] - 1) for i in range(3) if mask >> i & 1)
                image ^= shift
                images.append(center_masks.index(image))
            affine_actions.add(tuple(images))
    need("full center action has order 24", len(affine_actions) == 24)
    need(
        "fixing three physical normals kills all outer center actions",
        [p for p in affine_actions if p[:3] == (0, 1, 2)] == [(0, 1, 2, 3)],
    )

    # Bind the old saved finite values literally to the current model.
    old = args.inherited_root / "group"

    def load_input(filename):
        path = old / filename
        return json.loads(path.read_text())

    old_nodes = load_input("mmgroup_thirteen_lines_model.json")["nodes"]
    for label, data in old_nodes.items():
        element = BiMM(
            MM("a", np.array(data["m1"], dtype=np.uint32)),
            MM("a", np.array(data["m2"], dtype=np.uint32)),
            data["swap"],
        )
        need(f"old P3 node {label} identical", element == nodes[label])
    old_baby = load_input("mmgroup_baby_model.json")
    for label, data in zip(old_baby["original_generator_names"], old_baby["original_generators"]):
        element = BiMM(
            MM("a", np.array(data["m1"]["atoms_uint32"], dtype=np.uint32)),
            MM("a", np.array(data["m2"]["atoms_uint32"], dtype=np.uint32)),
            data["swap"],
        )
        need(f"old Baby generator {label} identical", element == generators[label])

    # Orthogonal flags: primitive geometry is a separate lattice issue.
    flag_labels = ["L10", "L6", "L4", "L8", "L7", "L5"]
    flags = [nodes[x] for x in flag_labels]
    for a, b in itertools.combinations(flags, 2):
        need("six line involutions commute", a * b == b * a)
    subset_rows = []
    for mask in range(64):
        value = identity
        for i, v in enumerate(flags):
            if mask >> i & 1:
                value = value * v
        need(f"flag subset {mask}", (value == identity) == (mask == 0))
        subset_rows.append(
            {"mask": mask, "identity": value == identity, "parity": int(value.decompose()[2])}
        )

    # Mixed triple: q/r reduction of a whole-P centralizer to the inherited
    # 27-dimensional mixed bound, then elimination of the extra q bit.
    p_names = ["a", "b1", "c1", "b2", "c2", "d2", "b3", "c3", "d3"]
    p_generators = [generators[x] for x in p_names]
    q, rr = generators["d2"], generators["c2"]
    j, k = normal[1], generators["e1"]
    need("q r order three", (q * rr).order() == 3)
    need("W order six", (j * k).order() == 3)
    for label, value in zip(p_names, p_generators):
        need(f"P generator {label} commutes W", value * j == j * value and value * k == k * value)
    p_input = load_input("parent_fourteen_inputs.json")
    calibration = load_input("parent_six_inertia.json")
    mixed = load_input("mixed_bounds.json")
    orthogonal = load_input("commutant_27.json")
    need("inherited mixed certificate is verified", mixed["verified"])
    need("inherited orthogonal certificate is verified", orthogonal["verified"])
    need("inherited full center calibration is verified", calibration["all_passed"])
    need(
        "inherited mixed tangent bound is the required S3 bound",
        mixed["bounds"][0]["name"] == "tangent"
        and mixed["bounds"][0]["projective_centralizer_bound"] == "<d2,c2>=S3"
        and mixed["full_parent_bounds"][0] == "Z(H_f1) times S3",
    )
    need(
        "inherited full pair centralizer recorded",
        orthogonal["full_pair_source_centralizer"]["full_group_centralizer"] == "T4=<nu2,nu3,i,j>",
    )
    for entry in calibration["extra_four_calibration"]:
        need(
            f"inherited {entry['target']} center residue zero",
            entry["full_three_normal_residue_mask"] == 0,
        )
    recovered = {}
    for target, root in [("e12", "L12"), ("e13", "L2")]:
        word = p_input["extra_four_recovery_words"][target]
        need(f"{target} uses only whole-P generators", set(word) <= set(p_names))
        value = identity
        for name in word:
            value = value * generators[name]
        need(f"{target} whole-P word equality", value == nodes[root])
        recovered[root] = word

    line_map = mixed["prototype_collineation"]["line_permutation"]
    point_map = mixed["prototype_collineation"]["point_permutation"]
    u = AutP3_BiMM(AutP3("l", line_map))
    need("mixed collineation is involutory", u.order() == 2)
    need("mixed collineation sends q to f1", q**u == j)
    need("mixed collineation sends W to d2,c2", j**u == q and k**u == rr)
    need("mixed collineation fixes old normal band", normal[2] ** u == normal[2] and nu**u == nu)
    canonical_tangent = mixed["tangent_root_lines"]
    need(
        "inherited tangent labels have the required complete list",
        canonical_tangent == ["P0", "L0", "P1", "L8", "L3", "P11", "L5", "L9", "L2"],
    )
    tangent_preimages = []
    obvious = {str(P3_BiMM(name)): name for name in p_names}
    for target in canonical_tangent:
        source = target[0] + str((point_map if target[0] == "P" else line_map)[int(target[1:])])
        need(f"mixed tangent transport {source}->{target}", nodes[source] ** u == nodes[target])
        word = recovered.get(source)
        if word is None:
            names_matching = [name for name in p_names if generators[name] == nodes[source]]
            need(f"mixed tangent {source} is a P generator", len(names_matching) == 1)
            word = names_matching
        tangent_preimages.append(
            {"canonical_root": target, "prototype_root": source, "P_word": word}
        )

    W = [identity, j, k, j * k, k * j, j * k * j]
    need("six W elements distinct", len({str(x) for x in W}) == 6)
    candidate_rows = []
    candidates = []
    for bits in range(8):
        central = identity
        for bit, element in enumerate([nu, normal[2], q]):
            if bits >> bit & 1:
                central = central * element
        for wi, w in enumerate(W):
            element = central * w
            commutes_r = element * rr == rr * element
            commutes_p = all(element * value == value * element for value in p_generators)
            need(f"q coefficient eliminated {bits},{wi}", commutes_r == ((bits & 4) == 0))
            need(f"whole-P test equals r test {bits},{wi}", commutes_p == commutes_r)
            candidates.append(element)
            candidate_rows.append({"bits_nu_i_q": bits, "W_index": wi, "centralizes_P": commutes_p})
    need("48 candidates distinct", len({str(x) for x in candidates}) == 48)
    need("24 candidates centralize P", sum(r["centralizes_P"] for r in candidate_rows) == 24)
    after_one = [
        element
        for element, row in zip(candidates, candidate_rows)
        if row["centralizes_P"] and element * j == j * element
    ]
    need("fixing one braid inertia leaves eight choices", len(after_one) == 8)
    after_calibration = [
        element
        for element, row in zip(candidates, candidate_rows)
        if row["centralizes_P"] and element * j == j * element and element * k == k * element
    ]
    need("fixing two braid inertias leaves four central choices", len(after_calibration) == 4)

    # The braid-pair commutant one dimension higher is Y243=C2 x Fi23.
    pi_names = p_names + ["e2"]
    extra = generators["e2"]
    need("Pi image is nonabelian", (generators["a"] * generators["b1"]).order() == 3)
    need(
        "Pi contains its nontrivial abstract central involution",
        set(normal_words[3].split(",")) <= set(pi_names) and nu != identity,
    )
    need("i and e2 braid", (normal[2] * extra).order() == 3)
    for name in pi_names:
        value = generators[name]
        need(f"Pi generator {name} commutes W", value * j == j * value and value * k == k * value)
    pi_centralizer = [
        element
        for element, row in zip(candidates, candidate_rows)
        if row["centralizes_P"] and element * extra == extra * element
    ]
    need("Pi centralizer has 12 elements after inherited upper bound", len(pi_centralizer) == 12)
    pi_calibrated = [
        element
        for element in pi_centralizer
        if element * j == j * element and element * k == k * element
    ]
    need("Pi with braid inertias has two central choices", len(pi_calibrated) == 2)

    braid_classes = []
    for label, value in [("j=f1", j), ("k=e1", k)]:
        m, _, parity = (nu * value).decompose()
        cls, conjugator = m.conjugate_involution()
        need(
            f"nu times braid inertia {label} is 2A",
            parity == 0 and cls == 1 and m**conjugator == standard_2a,
        )
        braid_classes.append(
            {"label": label, "Monster_class": "2A", "word": str(m), "conjugator": str(conjugator)}
        )
    # These orders are published ATLAS inputs. Together with Ivanov 3.8(ii),
    # the 23 factor forces the order-three product class to be 3A, since
    # a 3C pair centralizer is Th and cannot contain the faithful Pi'=Fi23.
    fi23_order = 4089470473293004800
    th_order = 90745943887872000
    need(
        "23 distinguishes Fi23 from Thompson pair centralizer",
        fi23_order % 23 == 0 and th_order % 23 != 0,
    )

    report = {
        "all_passed": True,
        "scope": "finite marked models and inherited-bound transport only; no geometric factorization asserted",
        "mmgroup_version": importlib.metadata.version("mmgroup"),
        "normal_words": normal_words,
        "normal_words_equal_P3_f1_f2_f3": True,
        "Y333_generators": y333,
        "Y333_even_center_2A_certificates": center_certificates,
        "six_arm_automorphisms": arm_data,
        "full_GL2_2_center_action": True,
        "full_H3_outer_center_action_order": len(affine_actions),
        "three_physical_center_axes_pointwise_stabilizer_is_trivial": True,
        "old_P3_model_26_values_and_Baby_11_values_identical": True,
        "six_normal_flag": {"labels": flag_labels, "subset_products": subset_rows},
        "mixed_P_generators": p_names,
        "mixed_W": ["f1", "e1"],
        "mixed_q_r": ["d2", "c2"],
        "mixed_tangent_membership_certificates": tangent_preimages,
        "mixed_48_candidate_elimination": candidate_rows,
        "mixed_P_centralizer_order_using_inherited_upper_bound": 24,
        "mixed_one_inertia_centralizer_order": 8,
        "mixed_calibrated_centralizer_order": 4,
        "braid_pair_Pi_generators": pi_names,
        "braid_pair_Pi_centralizer_order_using_proved_P_upper_bound": 12,
        "braid_pair_Pi_calibrated_centralizer_order": 2,
        "braid_pair_2A_inertia_certificates": braid_classes,
        "braid_pair_product_class_from_Ivanov_pair_centralizers": {
            "class": "3A",
            "Fi23_order": fi23_order,
            "Th_order": th_order,
            "reason": "Faithful Pi prime = Fi23 centralizes both 2A inertias; the alternative 3C pair centralizer Th has no factor 23.",
        },
        "checks": checks,
        "elapsed_seconds": time.perf_counter() - start,
    }
    (HERE / "overlap_rigidity_certificate.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "all_passed": True,
                "checks": len(checks),
                "seconds": report["elapsed_seconds"],
                "mixed_upper_candidates": 48,
                "mixed_centralizer": 24,
                "center_action_order": len(affine_actions),
            }
        )
    )


if __name__ == "__main__":
    main()
