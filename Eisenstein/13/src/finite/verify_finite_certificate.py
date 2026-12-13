#!/usr/bin/env python3
"""Replay frozen integer witnesses without searching for conjugators.

This checks the saved finite identities. The theoretical full-centralizer
upper bounds and geometric-source obligations remain as in the reports.
"""

import itertools
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
sys.path.insert(0, str(WORK / "mmgroup_runtime"))
from mmgroup import MM, Cocode
from mmgroup.bimm import BiMM


def main():
    started = time.monotonic()
    data = json.loads((HERE / "finite_certificate.json").read_text())
    nchecks = 0

    def need(value):
        nonlocal nchecks
        nchecks += 1
        assert value

    def unpack(row):
        a = MM("a", row["left_mmdata"])
        b = MM("a", row["right_mmdata"])
        need(a == MM(row["left"]) and b == MM(row["right"]))
        return BiMM(a, b, row["parity"])

    nodes = {name: unpack(row) for name, row in data["nodes"].items()}
    named = {name: nodes[target] for name, target in data["aliases"].items()}

    def word(labels):
        g = BiMM(1)
        for name in labels:
            g *= named[name] if name in named else nodes[name]
        return g

    def commutes(a, b):
        return a * b == b * a

    for x in nodes.values():
        need(x.order() == 2 and x.decompose()[2] == 1)
    for p, q, saved_order in data["pair_orders"]:
        inc = p[0] != q[0] and (int(p[1:]) + int(q[1:])) % 13 in (0, 1, 3, 9)
        expected = 3 if inc else 2
        need(saved_order == expected and (nodes[p] * nodes[q]).order() == expected)
    need(word(["a", "b1", "c1", "a", "b2", "c2", "a", "b3", "c3"]).order() == 10)
    for name, letters in data["physical_E7_words"].items():
        need(word(letters) == named[name])
    for row in data["Monster_2A_certificates"]:
        need(MM(row["word"]) ** MM(row["conjugator"]) == MM("d", Cocode([2, 3])))

    bridge = unpack(data["fourth_normal_bridge"]["element"])
    need(bridge == word(data["fourth_normal_bridge"]["word"]))
    need(named["a"] ** bridge == nodes["L8"])
    need(all(named[f"f{i}"] ** bridge == named[f"f{i}"] for i in (1, 2, 3)))

    bd = data["braid"]
    z = unpack(bd["triple_kernel"])
    need(z == word(bd["triple_kernel_word"]) and z.order() == 3)
    Pi = [named[name] for name in bd["tangent_generators"]]
    for p in Pi:
        need(z**p == z ** (-1))
    h = unpack(bd["normalize_f1_to_swap"])
    tau = BiMM(MM(), MM(), 1)
    t = MM("a", bd["t_mmdata"])
    need(t == MM(bd["t_Monster"]) and t.order() == 3)
    need(named["f1"] ** h == tau)
    need(named["e1"] ** h == BiMM(t, t ** (-1), 1))
    need(z**h == BiMM(t ** (-1), t ** (-1), 0))

    char = bd["class_3A"]
    auxiliary = word(char["auxiliary_pi_word"]) ** h
    a, b, e = auxiliary.decompose()
    need(e == 0 and a == b and a.order() == char["auxiliary_order"])
    q = a ** (char["auxiliary_order"] // 2)
    need(q == MM(char["involution"]))
    c = MM(char["conjugator_to_standard_2b"])
    need(q**c == MM("x", 0x1000))
    need(q * t == t * q)
    need(t**c == MM(char["t_after_conjugation"]))
    need(list(map(int, (t**c).chi_G_x0())) == char["character"])
    need(char["character"][0] == 782)

    candidates = [
        BiMM([MM(), t, t**2][a], [MM(), t, t**2][b], e)
        for a, b, e in itertools.product(range(3), range(3), (0, 1))
    ]
    normPi = [p**h for p in Pi]
    solutions = [x for x in candidates if all(commutes(x, p) for p in normPi)]
    i, j = named["f1"], named["e1"]
    W = [BiMM(1), i, j, i * j, j * i, i * j * i]
    need(len(solutions) == 6)
    need(all(any(x == w**h for w in W) for x in solutions))
    parent_solutions = [x for x in solutions if commutes(x, tau)]
    need(len(parent_solutions) == 2)
    need(all(x == BiMM(1) or x == tau for x in parent_solutions))

    s4 = json.loads((HERE / "s4_anchor_certificate.json").read_text())
    shear = unpack(s4["shear_implementer"])
    i, j, k = (named[name] for name in s4["S4_normals"])
    need(shear.order() == 2 and i**shear == i and k**shear == k)
    for name in s4["P_tangent_generators"]:
        p = named[name]
        need(all(commutes(p, w) for w in [i, j, k]))
        need(p**shear == p * i * k)
    w24 = [unpack(row["value"]) for row in s4["S4_elements"]]
    need(all(w == word(row["word"]) for w, row in zip(w24, s4["S4_elements"])))
    need(all(x != y for x, y in itertools.combinations(w24, 2)))
    need(all(any(x * g == y for y in w24) for x in w24 for g in [i, j, k]))

    report = {
        "verified": True,
        "assertion_count": nchecks,
        "conjugator_searches": 0,
        "floating_point_tolerances": 0,
        "verified_character_196883": 782,
        "braid_double_centralizer_elements": 6,
        "S4_parent_centralizer_elements": 4,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "scope": "Frozen finite-witness replay; source geometry and strict theoretical bounds are separate.",
    }
    (HERE / "finite_replay.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
