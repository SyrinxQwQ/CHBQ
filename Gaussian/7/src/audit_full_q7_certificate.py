"""Check coverage and the matrix identities of the computed seven-ball proof."""

import argparse
import json
from pathlib import Path

import numpy as np

from f4_hsquare_intertwiner import word_value
from f4_module import EYE, power, rank
from generic_chart_braids import action_group, errors, evaluate
from verify_chart_candidate import reduced_matrices


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    args = p.parse_args()
    d = args.data
    typed = json.loads((d / "generic_projection.json").read_text())
    assert {(x["kind"], x["power"], x["degree"]) for x in typed} == {
        ("d", 2, 18),
        ("d", 3, 8),
        ("f", 2, 17),
        ("f", 3, 12),
        ("mixed", 1, 70),
        ("mixed", 2, 7),
    }
    segments = json.loads((d / "generic_chart_braids.json").read_text())
    roots = json.loads((d / "cert_generic_roots.json").read_text())
    assert len(segments) == len(roots) == 132
    certified = {}
    for k in (0, 33, 66, 99, 131):
        for row in json.loads((d / f"cert_generic_{k}.json").read_text()):
            index = row["index"]
            if index in certified:
                assert certified[index]["braid"] == row["braid"]
            certified[index] = row
    assert sorted(certified) == list(range(132)), sorted(set(range(132)) - certified.keys())
    gens = action_group(d)
    for i, step in enumerate(segments):
        assert step["index"] == i
        p, q = map(lambda a: complex(*a), (step["path"][2], step["path"][22]))
        assert roots[i]["radius"] < abs(p - q) / 4
        assert not errors(certified[i]["braid"], gens), i
    deg = json.loads((d / "generic_degree_drop_radial.json").read_text())
    for i, word in enumerate(deg["based"], 1):
        assert all(np.array_equal(a, b) for a, b in zip(evaluate(word, gens), gens[i]))
    braids = json.loads((d / "braids.json").read_text())
    counts = {"f": 0, "d": 0, "filled": 0}
    for j, t in enumerate(braids["types"], 1):
        perm, mats = gens[j]
        for k, m in enumerate(mats):
            if k != perm[k]:
                assert t == "d" and np.array_equal(m @ mats[perm[k]] % 3, EYE)
                counts["filled"] += 1
            else:
                n = m - EYE
                assert rank(n) == 6 and not np.any(n @ n % 3)
                counts[t] += 1
    assert counts == {"f": 60, "d": 15, "filled": 60}

    (fill,) = json.loads((d / "move_Z16_H_f1.json").read_text())
    assert fill["allows_filling"] and fill["dimension"] == 1
    (node,) = [r for r in fill["powers"] if r[1] == 3]
    E = np.asarray(fill["transitions"][node[0]])
    assert np.array_equal(power(E, 2), EYE) and rank(E - EYE) == 12
    local = json.loads((d / "d4_mark_orbits.json").read_text())
    assert [(local[str(i)]["size"], local[str(i)]["S3_orbit_size"]) for i in range(3)] == [
        (105, 1),
        (630, 3),
        (336, 6),
    ]

    data = json.loads((d / "recognized_F4_candidate.json").read_text())
    mat = reduced_matrices(*(np.asarray(data["matrices"][str(i)]) for i in range(3, 9)))
    order = 3**24 * (3**2 - 1) * (3**6 - 1) * (3**8 - 1) * (3**12 - 1)
    for p in (41, 73):
        g = power(word_value(data["prime_order_witnesses"][str(p)], mat), order // p)
        assert not np.array_equal(g, EYE) and np.array_equal(power(g, p), EYE)
    print("Certified 132 projection events and the coefficient-degree drop.", flush=True)
    print("Retained f and d loops, missing mirror fillings:", counts, flush=True)
    print("Local D4 centre survives as an involution; mark orbits 105, 630, 336.", flush=True)
    print("Both prime-order witnesses verified: 41, 73.", flush=True)


if __name__ == "__main__":
    main()
