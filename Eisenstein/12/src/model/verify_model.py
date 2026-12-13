#!/usr/bin/env python3
"""Exact finite-model checks for the proposed Eisenstein 12-ball route.

This verifies a marked Y443 model in the Bimonster and its Monster
projection. It does NOT assert a monodromy map from the geometric ball
quotient. See the accompanying report for the precise mathematical scope.
"""

import argparse
import importlib.metadata
import itertools
import json
import platform
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runtime", type=Path, help="Optional directory containing an installed mmgroup"
    )
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("validation.json"))
    args = parser.parse_args()
    if args.runtime:
        sys.path.insert(0, str(args.runtime.resolve()))

    from mmgroup import MM, Cocode
    from mmgroup.bimm import BiMM, P3_BiMM, AutP3, AutP3_BiMM

    started = time.perf_counter()
    identity = BiMM(1)
    mm_identity = MM(1)
    checks = []

    def require(name, condition):
        value = bool(condition)
        checks.append({"name": name, "passed": value})
        if not value:
            raise AssertionError(name)

    def mm_record(element):
        word = str(element)
        require("Monster word round trip", MM(word) == element)
        return {"word": word, "mmdata": [int(x) for x in element.mmdata]}

    def bimm_record(element):
        left, right, epsilon = element.decompose()
        return {"left": mm_record(left), "right": mm_record(right), "parity": int(epsilon)}

    names = ["a", "b1", "c1", "d1", "e1", "b2", "c2", "d2", "e2", "b3", "c3", "d3"]
    arms = [["a", "b1", "c1", "d1", "e1"], ["a", "b2", "c2", "d2", "e2"], ["a", "b3", "c3", "d3"]]
    edges = {frozenset(pair) for arm in arms for pair in zip(arm, arm[1:])}
    generators = {name: P3_BiMM(name) for name in names}
    generator_orders = {}
    for name, element in generators.items():
        generator_orders[name] = int(element.order())
        require(f"{name} has order 2", generator_orders[name] == 2)
        require(f"{name} is odd", element.decompose()[2] == 1)

    pair_relations = []
    for x, y in itertools.combinations(names, 2):
        expected = 3 if frozenset((x, y)) in edges else 2
        actual = int((generators[x] * generators[y]).order())
        require(f"product order {x},{y}", actual == expected)
        pair_relations.append({"x": x, "y": y, "expected": expected, "actual": actual})

    spider_word = "a,b1,c1,a,b2,c2,a,b3,c3"
    spider = P3_BiMM(spider_word)
    spider_order = int(spider.order())
    require("spider base has order 10", spider_order == 10)
    require("spider relation", spider**10 == identity)
    print("Y443: all 12 involutions, 66 pair relations and spider passed", flush=True)

    # Seven-letter E7 Coxeter words, each raised to the ninth power.
    normal_words = {1: "a,b1,c1,d1,b2,c2,b3", 2: "a,b2,c2,d2,b3,c3,b1", 3: "a,b3,c3,d3,b1,c1,b2"}
    normals = {i: P3_BiMM(word) ** 9 for i, word in normal_words.items()}
    normal_data = {}
    for i, element in normals.items():
        noncommuting = [
            name for name in names if element * generators[name] != generators[name] * element
        ]
        expected_noncommuting = [f"e{i}"] if i in (1, 2) else []
        require(f"n{i} has order 2", element.order() == 2)
        require(f"n{i} is odd", element.decompose()[2] == 1)
        require(f"n{i} marked centralizer pattern", noncommuting == expected_noncommuting)
        normal_data[str(i)] = {
            "base_word": normal_words[i],
            "exponent": 9,
            "order": 2,
            "parity": 1,
            "noncommuting_generators": noncommuting,
        }

    for i, j in itertools.combinations(normals, 2):
        require(f"n{i}, n{j} commute", normals[i] * normals[j] == normals[j] * normals[i])
    normal_subsets = []
    for length in range(1, 4):
        for subset in itertools.combinations(normals, length):
            element = identity
            for i in subset:
                element = element * normals[i]
            order = int(element.order())
            require(f"normal subset {subset} survives", order == 2)
            normal_subsets.append({"subset": list(subset), "order": order})

    # nu is the central odd involution of this finite Y443 model.
    nu = normals[3]
    r, r_inverse, epsilon = nu.decompose()
    require("nu has form (r,r^-1) alpha", epsilon == 1 and r * r_inverse == mm_identity)

    def split_full(element):
        """C_Bimonster(nu) -> C2 x Monster, retaining the normal C2."""
        require("split argument centralizes nu", element * nu == nu * element)
        parity = int(element.decompose()[2])
        # BiMM.__pow__(0) reaches an unimplemented neutral() path in 1.0.8.
        # Construct the identity explicitly instead of using exponent zero.
        parity_part = nu if parity else identity
        even = parity_part * element
        left, right, even_parity = even.decompose()
        require("split removes parity", even_parity == 0)
        require("twisted diagonal condition", right == r_inverse * left * r)
        reconstructed = parity_part * BiMM(left, r_inverse * left * r, 0)
        require("full split reconstruction", reconstructed == element)
        return parity, left

    projected = {}
    generator_model = {}
    for name, element in generators.items():
        parity, monster = split_full(element)
        projected[name] = monster
        generator_model[name] = {
            "full_parity": parity,
            "monster": mm_record(monster),
            "bimonster": bimm_record(element),
        }

    # The normal product n3*n_i is the even center of the respective parent.
    centers = {"z1": nu * normals[1], "z2": nu * normals[2], "z1z2": normals[1] * normals[2]}
    standard_2a = MM("d", Cocode([2, 3]))
    center_data = {}
    center_monster = {}
    for label, element in centers.items():
        parity, monster = split_full(element)
        require(f"{label} is even and nontrivial", parity == 0 and monster != mm_identity)
        class_code, conjugator = monster.conjugate_involution()
        require(f"{label} class 2A", class_code == 1)
        require(f"{label} exact conjugator certificate", monster**conjugator == standard_2a)
        center_monster[label] = monster
        center_data[label] = {
            "class": "2A",
            "class_code": int(class_code),
            "order": int(monster.order()),
            "monster": mm_record(monster),
            "conjugator_to_standard_2A": mm_record(conjugator),
        }
    require(
        "center product agrees",
        center_monster["z1"] * center_monster["z2"] == center_monster["z1z2"],
    )
    for i in (1, 2):
        center = center_monster[f"z{i}"]
        noncommuting = [
            name for name in names if center * projected[name] != projected[name] * center
        ]
        require(f"Monster parent {i} centralizer pattern", noncommuting == [f"e{i}"])
    print("Normal C2^3 survives; z1, z2, z1*z2 are certified Monster 2A", flush=True)

    # A concrete collineation of P^2(F3) exchanges the first two arms.
    p = AutP3({"a": "a", "c1": "c2", "c2": "c1", "c3": "c3", "e1": "e2", "e2": "e1", "e3": "e3"})
    swap = AutP3_BiMM(p)
    require("projective swap order 2", p.order() == 2)
    require("Bimonster swap order 2", swap.order() == 2)
    swap_left, swap_right, swap_parity = swap.decompose()
    require("swap is even diagonal", swap_parity == 0 and swap_left == swap_right)
    require("swap fixes nu", nu**swap == nu)
    require("swap sends n1 to n2", normals[1] ** swap == normals[2])
    require("swap sends n2 to n1", normals[2] ** swap == normals[1])
    swap_table = {}
    for name in names:
        target = name[:-1] + {"1": "2", "2": "1", "3": "3"}[name[-1]] if name != "a" else "a"
        require(f"Bimonster swap {name}", generators[name] ** swap == generators[target])
        require(f"Monster swap {name}", projected[name] ** swap_left == projected[target])
        swap_table[name] = target
    require("Monster swap order 2", swap_left.order() == 2)
    require("Monster center swap", center_monster["z1"] ** swap_left == center_monster["z2"])
    print("Explicit order-2 swap passed for every generator and both parent centers", flush=True)

    result = {
        "status": "all_checks_passed",
        "scope": "finite Y443 model; no geometric monodromy or descent asserted",
        "geometric_12_ball_identification_proved_by_this_script": False,
        "finite_identification_input": "Ivanov, Y-groups via Transitive Extension, section 3.9",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "mmgroup": importlib.metadata.version("mmgroup"),
            "numpy": importlib.metadata.version("numpy"),
            "regex": importlib.metadata.version("regex"),
        },
        "names": names,
        "generator_orders": generator_orders,
        "pair_relations": pair_relations,
        "presentation_relator_count": 12 + 66 + 1,
        "spider": {"base_word": spider_word, "order": spider_order, "exponent": 10},
        "normal_words": normal_data,
        "normal_subset_checks": normal_subsets,
        "generator_model": generator_model,
        "center_model": center_data,
        "swap": {
            "point_permutation": [int(x) for x in p.point_map()],
            "label_permutation": swap_table,
            "monster": mm_record(swap_left),
            "order": 2,
        },
        "checks": checks,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "checks": len(checks),
                "elapsed_seconds": result["elapsed_seconds"],
                "swap_word": result["swap"]["monster"]["word"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
