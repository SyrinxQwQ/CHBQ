#!/usr/bin/env python3
"""Exact finite checks for the Allcock thirteen-ball descent interfaces.

This does not identify any geometric fundamental group. Published finite
Y-group identification and the inherited strict bounds are explicit inputs
to the accompanying proof, not conclusions inferred from a finite image.
"""

import argparse
import importlib.metadata
import itertools
import json
from pathlib import Path
import random
import sys
import time

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=WORK / "mmgroup_runtime")
    parser.add_argument("--output", type=Path, default=HERE / "finite_certificate.json")
    args = parser.parse_args()
    sys.path.insert(0, str(args.runtime))
    from mmgroup import MM, Cocode
    from mmgroup.bimm import BiMM, P3_BiMM, AutP3, AutP3_BiMM
    from mmgroup.bimm.inc_p3 import P3_node

    start = time.monotonic()
    one = BiMM(1)
    checks = []

    def need(label, value):
        ok = bool(value)
        checks.append({"label": label, "passed": ok})
        if not ok:
            raise AssertionError(label)

    def word(names):
        g = BiMM(1)
        for name in names:
            g *= P3_BiMM(name)
        return g

    def commutes(x, y):
        return x * y == y * x

    def pack(g):
        x, y, parity = g.decompose()
        return {
            "left": str(x),
            "right": str(y),
            "parity": int(parity),
            "left_mmdata": [int(v) for v in x.mmdata],
            "right_mmdata": [int(v) for v in y.mmdata],
        }

    node_names = [f"{kind}{i}" for kind in "PL" for i in range(13)]
    nodes = {name: P3_BiMM(name) for name in node_names}
    y_names = ["a"] + [f"{letter}{i}" for i in (1, 2, 3) for letter in "bcde"]
    g = {name: P3_BiMM(name) for name in y_names}
    aliases = {name: P3_node(name).name() for name in y_names + ["f1", "f2", "f3"]}

    def incident(p, q):
        if p[0] == q[0]:
            return False
        return (int(p[1:]) + int(q[1:])) % 13 in (0, 1, 3, 9)

    for name, x in nodes.items():
        need(f"{name}: odd involution", x.order() == 2 and x.decompose()[2] == 1)
    pair_orders = []
    for p, q in itertools.combinations(node_names, 2):
        expected = 3 if incident(p, q) else 2
        actual = (nodes[p] * nodes[q]).order()
        need(f"Inc(P3) pair {p},{q}", actual == expected)
        pair_orders.append([p, q, actual])
    spider = word(["a", "b1", "c1", "a", "b2", "c2", "a", "b3", "c3"])
    need("spider has exact order 10", spider.order() == 10)
    need("Y444 has a noncommuting pair", not commutes(g["a"], g["b1"]))

    e7_words = {
        1: ["a", "b1", "c1", "d1", "b2", "c2", "b3"],
        2: ["a", "b2", "c2", "d2", "b3", "c3", "b1"],
        3: ["a", "b3", "c3", "d3", "b1", "c1", "b2"],
    }
    f = {i: word(e7_words[i]) ** 9 for i in (1, 2, 3)}
    for i in f:
        need(f"E7 word f{i}", f[i] == P3_BiMM(f"f{i}"))
        for name in y_names:
            need(f"f{i} commutation with {name}", commutes(f[i], g[name]) == (name != f"e{i}"))

    # Orthogonal triples and quadruples: distinct independent involutions.
    frames = {
        "triple": [f[1], f[2], f[3]],
        "four_geometric": [f[1], f[2], f[3], g["a"]],
        "four_inherited": [f[1], f[2], f[3], nodes["L8"]],
    }
    frame_data = {}
    for name, frame in frames.items():
        need(
            f"{name}: pairwise commuting",
            all(commutes(x, y) for x, y in itertools.combinations(frame, 2)),
        )
        values = []
        for bits in range(1, 1 << len(frame)):
            value = BiMM(1)
            for k, x in enumerate(frame):
                if bits >> k & 1:
                    value *= x
            need(f"{name}: nonzero center mask {bits}", value.order() == 2)
            values.append({"mask": bits, "order": 2, "parity": int(value.decompose()[2])})
        frame_data[name] = values

    involution_class = []
    standard_2a = MM("d", Cocode([2, 3]))
    for i, j in ((1, 2), (1, 3), (2, 3)):
        x, _, parity = (f[i] * f[j]).decompose()
        cls, h = x.conjugate_involution()
        need(f"f{i} f{j} projects to Monster 2A", parity == 0 and cls == 1 and x**h == standard_2a)
        involution_class.append(
            {"pair": [i, j], "class": "2A", "word": str(x), "conjugator": str(h)}
        )

    # Every arm permutation is an explicit inner operation in BiMM.
    arm_data = []
    for perm in itertools.permutations((1, 2, 3)):
        mapping = {"a": "a"}
        for letter in "ce":
            mapping.update({f"{letter}{i}": f"{letter}{perm[i - 1]}" for i in (1, 2, 3)})
        aut = AutP3(mapping)
        h = AutP3_BiMM(aut)
        for name in y_names:
            target = "a" if name == "a" else name[0] + str(perm[int(name[-1]) - 1])
            need(f"arm {perm} on {name}", g[name] ** h == g[target])
        for i in (1, 2, 3):
            need(f"arm {perm} on f{i}", f[i] ** h == f[perm[i - 1]])
        arm_data.append({"permutation": list(perm), "element": pack(h)})

    # Match the fourth geometric normal a to the inherited fourth normal L8
    # by a word in the common centralizer of f1,f2,f3.
    common_nodes = [p for p in node_names if all(commutes(nodes[p], f[i]) for i in (1, 2, 3))]
    source, target = aliases["a"], "L8"
    queue, paths = [source], {source: [source]}
    for p in queue:
        for q in common_nodes:
            if q not in paths and incident(p, q):
                paths[q] = paths[p] + [q]
                queue.append(q)
    need("fourth-normal path exists", target in paths)
    path = paths[target]
    bridge_word = []
    for p, q in zip(path, path[1:]):
        # For involutions p,q with (pq)^3=1, p^(qp)=q.
        bridge_word += [q, p]
    bridge = word(bridge_word)
    need("fourth-normal bridge a to L8", g["a"] ** bridge == nodes["L8"])
    for i in (1, 2, 3):
        need(f"fourth-normal bridge fixes f{i}", f[i] ** bridge == f[i])

    # Complete braid centralizer Pi=Y244, inside the parent C(f1).
    # The inherited Y442 labelling is transported by old arms 1,2,3 -> 2,3,1.
    pi_names = ["a", "b2", "c2", "d2", "e2", "b3", "c3", "d3", "e3", "b1", "c1"]
    old_labels = ["a", "b1", "c1", "d1", "e1", "b2", "c2", "d2", "e2", "b3", "c3"]
    pi_label_map = dict(zip(old_labels, pi_names))
    braid = [f[1], g["e1"]]
    need("braid W has product order 3", (braid[0] * braid[1]).order() == 3)
    for name in pi_names:
        for k, x in enumerate(braid):
            need(f"Pi generator {name} centralizes W[{k}]", commutes(g[name], x))
    need("Pi nonabelian image", not commutes(g["a"], g["b2"]))

    inherited_z_path = WORK / "eleven_b/group/reused/triple_kernel_certificate.json"
    inherited_z = json.loads(inherited_z_path.read_text())
    z_names = [pi_names[i - 1] for i in inherited_z["z_word_one_based"]]
    z = word(z_names)
    need("transported triple kernel has exact order 3", z.order() == 3)
    for name in pi_names:
        need(f"odd Pi generator {name} inverts triple kernel", z ** g[name] == z ** (-1))

    # Normalize f1 to the literal swap. This gives a readable exact
    # coordinate proof of all the braid centralizer equations.
    r, r_inv, parity = f[1].decompose()
    need("f1 odd involution coordinate relation", parity == 1 and r * r_inv == MM())
    normalize = BiMM(MM(), r_inv)
    swap = BiMM(MM(), MM(), 1)
    need("normalization sends f1 to swap", f[1] ** normalize == swap)
    j_norm = g["e1"] ** normalize
    t, t_inv, ep = j_norm.decompose()
    need("second braid generator is (t,t^-1)swap", ep == 1 and t * t_inv == MM() and t.order() == 3)
    z_norm = z**normalize
    z1, z2, zp = z_norm.decompose()
    need("triple kernel is diagonal", zp == 0 and z1 == z2)
    need("triple kernel equals diag t or inverse", z1 == t or z1 == t ** (-1))
    pi_coords = []
    for name in pi_names:
        x, y, ep = (g[name] ** normalize).decompose()
        need(f"{name}: diagonal odd coordinate", ep == 1 and x == y)
        need(f"{name}: projected inverter of t", t**x == t ** (-1))
        pi_coords.append({"name": name, "monster_projection": str(x), "parity": int(ep)})

    # Character 782 is an additional class certificate. Find a commuting
    # 2B involution in the even Pi part and give its exact conjugator to
    # standard 2B, so replay verification has no probabilistic conclusion.
    rng = random.Random(20261210)
    char_certificate = None
    tried = []
    for trial in range(40):
        names = [rng.choice(pi_names) for _ in range(24)]
        v_norm = word(names) ** normalize
        v, v2, ep = v_norm.decompose()
        need(f"character search {trial}: even diagonal", ep == 0 and v == v2)
        order = v.order()
        tried.append(order)
        if order % 2:
            continue
        q = v ** (order // 2)
        cls, h = q.conjugate_involution()
        if cls != 2:
            continue
        standard_2b = MM("x", 0x1000)
        need("commuting involution has certified class 2B", q**h == standard_2b)
        need("2B auxiliary centralizes t", q * t == t * q)
        t_std = t**h
        chi = tuple(int(x) for x in t_std.chi_G_x0())
        need("Monster t has degree-196883 character 782", chi[0] == 782)
        char_certificate = {
            "class": "3A",
            "order": 3,
            "character": list(chi),
            "trial": trial,
            "auxiliary_pi_word": names,
            "auxiliary_order": order,
            "involution": str(q),
            "conjugator_to_standard_2b": str(h),
            "t_after_conjugation": str(t_std),
        }
        break
    need("3A character certificate obtained", char_certificate is not None)

    # Double centralizer Pi: the theoretical upper bound is the wreath
    # group (C3 x C3):2, of order 18. Exhaust it exactly, then impose Pi.
    pows = [MM(), t, t**2]
    centralizer18 = [BiMM(pows[a], pows[b], e) for e in (0, 1) for a in range(3) for b in range(3)]
    pi_norm = [g[name] ** normalize for name in pi_names]
    double_solutions = [v for v in centralizer18 if all(commutes(v, x) for x in pi_norm)]
    w_elements = [
        BiMM(1),
        braid[0],
        braid[1],
        braid[0] * braid[1],
        braid[1] * braid[0],
        braid[0] * braid[1] * braid[0],
    ]
    w_norm = [v**normalize for v in w_elements]
    need("Pi double centralizer upper bound leaves six elements", len(double_solutions) == 6)
    need(
        "Pi double centralizer is exactly physical W",
        all(any(v == w for w in w_norm) for v in double_solutions),
    )
    parent_solutions = [v for v in double_solutions if commutes(v, swap)]
    need("parent centralizer Pi has two elements", len(parent_solutions) == 2)
    need("parent centralizer Pi equals <f1>", all(v == one or v == swap for v in parent_solutions))

    # Mixed isolated f2 plus W: transport the old 12-ball Pi prototype
    # by the arm switch (2,3), so the inherited strict bound applies.
    mixed_names = ["a", "b1", "c1", "b2", "c2", "d2", "b3", "c3", "d3", "e3"]
    for name in mixed_names:
        for label, x in [("f2", f[2]), ("f1", f[1]), ("e1", g["e1"])]:
            need(f"mixed source {name} commutes with {label}", commutes(g[name], x))
    old_pi_names = ["a", "b1", "c1", "b2", "c2", "d2", "e2", "b3", "c3", "d3"]
    arm23 = AutP3_BiMM(
        AutP3({"a": "a", "c1": "c1", "c2": "c3", "c3": "c2", "e1": "e1", "e2": "e3", "e3": "e2"})
    )
    transformed_old = [g[name] ** arm23 for name in old_pi_names]
    need(
        "mixed source is transported old twelve-ball Pi",
        all(any(x == g[name] for name in mixed_names) for x in transformed_old),
    )
    need("mixed old parent f3 maps to f2", f[3] ** arm23 == f[2])
    mixed12 = w_elements + [f[2] * w for w in w_elements]
    need(
        "mixed strict upper-bound candidates all centralize tangent source",
        all(all(commutes(v, g[name]) for name in mixed_names) for v in mixed12),
    )
    mixed_fixed_braid = [v for v in mixed12 if all(commutes(v, w) for w in braid)]
    need(
        "mixed calibration leaves isolated C2",
        len(mixed_fixed_braid) == 2 and all(v == one or v == f[2] for v in mixed_fixed_braid),
    )

    # Record exact orders as integers. Identification is theoretical.
    monster = 808017424794512875886459904961710757005754368000000000
    baby = 4154781481226426191177580544000000
    fi24prime = 1255205709190661721292800
    fi23 = 4089470473293004800
    twisted_e6 = 76532479683774853939200
    order_data = {
        "Monster": monster,
        "Bimonster": 2 * monster * monster,
        "parent_C2xM": 2 * monster,
        "orthogonal_pair_C2x2B": 4 * baby,
        "orthogonal_triple_C2x4_2E6": 8 * twisted_e6,
        "braid_even_3Fi24prime": 3 * fi24prime,
        "braid_full_3Fi24prime_colon2": 6 * fi24prime,
        "mixed_C2xFi23": 2 * fi23,
        "normalizer_S3x3Fi24": 36 * fi24prime,
    }
    report = {
        "verified": True,
        "scope": "Exact finite identities and replayable witnesses only; finite upper bounds and geometric sources are proved separately.",
        "runtime_version": importlib.metadata.version("mmgroup"),
        "node_count": 26,
        "incidence_edges": sum(row[2] == 3 for row in pair_orders),
        "pair_relation_count": len(pair_orders),
        "Y444_generators": y_names,
        "aliases": aliases,
        "nodes": {name: pack(value) for name, value in nodes.items()},
        "pair_orders": pair_orders,
        "spider_exact_order": 10,
        "physical_E7_words": {f"f{i}": e7_words[i] * 9 for i in f},
        "orthogonal_frame_certificates": frame_data,
        "Monster_2A_certificates": involution_class,
        "arm_permutations": arm_data,
        "fourth_normal_bridge": {"path": path, "word": bridge_word, "element": pack(bridge)},
        "braid": {
            "normal_labels": ["f1", "e1"],
            "tangent_generators": pi_names,
            "inherited_Y442_label_map": pi_label_map,
            "triple_kernel_word": z_names,
            "triple_kernel": pack(z),
            "normalize_f1_to_swap": pack(normalize),
            "t_Monster": str(t),
            "t_mmdata": [int(v) for v in t.mmdata],
            "triple_kernel_projection_is_t": z1 == t,
            "coordinates": pi_coords,
            "class_3A": char_certificate,
            "double_centralizer_upper_bound": 18,
            "double_centralizer_order": 6,
            "double_centralizer_exactly_W": True,
            "parent_centralizer_Pi_order": 2,
        },
        "mixed": {
            "normal_labels": ["f2", "f1", "e1"],
            "tangent_generators": mixed_names,
            "inherited_transport_arm23": pack(arm23),
            "centralizer_upper_bound_and_exact_order": 12,
            "after_both_braid_inertias": 2,
        },
        "group_orders": order_data,
        "check_count": len(checks),
        "checks": checks,
        "elapsed_seconds": round(time.monotonic() - start, 3),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: report[key]
                for key in [
                    "verified",
                    "runtime_version",
                    "node_count",
                    "incidence_edges",
                    "pair_relation_count",
                    "check_count",
                    "elapsed_seconds",
                ]
            },
            indent=2,
        )
    )
    print("Certificate:", args.output)


if __name__ == "__main__":
    main()
