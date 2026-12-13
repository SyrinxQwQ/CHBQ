#!/usr/bin/env python3
"""Exact ATLAS A,B straight-line programs for all fourteen root involutions."""

from pathlib import Path
from collections import Counter
import json, time
import numpy as np
import e6_finite_model as m

ROOT = Path(__file__).parent
TAGS = ["a", "b1", "c1", "d1", "b2", "c2", "d2", "b3", "c3", "d3", "s", "e12", "e13", "e23"]


def inv(w):
    return [-i for i in reversed(w)]


def value(w, table):
    out = m.I.copy()
    for i in w:
        out = m.mm(out, table[i])
    return out


def main():
    pack = np.load(ROOT / "y333_in_atlas27.npz")
    A = pack["A"]
    B = pack["B"]
    base = {1: A, -1: A, 2: B, -2: m.power(B, 2)}
    align = json.loads((ROOT / "atlas_alignment.json").read_text())
    X = np.array(align["intertwiner"], dtype=np.uint8)
    Xi = m.inverse(X)
    target = np.array(
        [m.mm(m.mm(X, g), Xi) for g in np.load(ROOT / "k4_fourteen_generators.npz")["tuples"][0]]
    )
    if align["atlas_Frobenius"]:
        target = m.BAR[target]
    assert np.array_equal(target[:10], pack["generators"])
    rng = np.random.default_rng(20261211)
    stats = Counter()
    start = time.monotonic()
    for attempt in range(1000):
        w = [int([1, 2, -2][i]) for i in rng.integers(0, 3, size=14)]
        g = value(w, base)
        order = m.exact_order(g)
        stats[order] += 1
        if order % 2:
            continue
        r = m.power(g, order // 2)
        if m.rank(r ^ m.I) == 6:
            root_word = w
            root_power = order // 2
            break
    else:
        raise RuntimeError("root seed not found")
    assert np.array_equal(m.mm(r, r), m.I)
    print(
        "Root seed found after",
        attempt + 1,
        "words; powering an element of order",
        order,
        flush=True,
    )
    gw = []
    gens = []
    inverses = []
    for i in range(10):
        w = [int([1, 2, -2][k]) for k in rng.integers(0, 3, size=12)]
        gw.append(w)
        gens.append(value(w, base))
        inverses.append(value(inv(w), base))
    left = {r.tobytes(): []}
    queue = [(r, [])]
    for mat, path in queue:
        for i, (g, gi) in enumerate(zip(gens, inverses)):
            image = m.mm(m.mm(g, mat), gi)
            key = image.tobytes()
            if key in left:
                continue
            p = [i + 1] + path
            left[key] = p
            queue.append((image, p))
            if len(left) >= 12000:
                break
        if len(left) >= 12000:
            break
    print(
        "Stored root orbit half:",
        len(left),
        "seconds",
        round(time.monotonic() - start, 3),
        flush=True,
    )
    slps = []
    gg = {i + 1: g for i, g in enumerate(gens)}
    gg.update({-i - 1: g for i, g in enumerate(inverses)})
    for tag, goal in zip(TAGS, target):
        right = {goal.tobytes(): []}
        front = [(goal, [])]
        conjugator = None
        for mat, path in front:
            key = mat.tobytes()
            if key in left:
                conjugator = inv(path) + left[key]
                break
            for i, (g, gi) in enumerate(zip(gens, inverses)):
                image = m.mm(m.mm(g, mat), gi)
                key = image.tobytes()
                if key in right:
                    continue
                p = [i + 1] + path
                right[key] = p
                front.append((image, p))
            assert len(right) < 120000
        assert conjugator is not None
        C = value(conjugator, gg)
        assert np.array_equal(m.mm(m.mm(C, r), m.inverse(C)), goal)
        slps.append({"tag": tag, "conjugator": conjugator, "right_states": len(right)})
        print(tag, "conjugator generators", len(conjugator), "right states", len(right), flush=True)
    result = {
        "base_generators": "literal ATLAS 3.2E6(2) 27dim A,B",
        "root_seed_word": root_word,
        "root_seed_power": root_power,
        "root_seed_element_order": order,
        "conjugating_generator_words": gw,
        "root_conjugators": slps,
        "interpretation": "Each signed integer in a conjugator indexes one of conjugating_generator_words; target=C*(root_seed_word(A,B)^root_seed_power)*C^-1.",
        "seconds": time.monotonic() - start,
        "seed_order_counts": dict(stats),
        "scope": "Exact equality in the 27dim ATLAS triple cover. These SLPs can be evaluated independently in another ATLAS cover.",
    }
    (ROOT / "atlas_fourteen_slp.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        "All fourteen exact ATLAS root SLPs saved; seconds",
        round(time.monotonic() - start, 3),
        flush=True,
    )


if __name__ == "__main__":
    main()
