#!/usr/bin/env python3
"""Evaluate the exact root SLPs in ATLAS's faithful 4.2E6(2) module.

This proves finite central survival for the displayed Coxeter representation;
it does not assert that all global geometric relations hold.
"""

from pathlib import Path
from itertools import combinations
import json, time
import numpy as np
import binary_matrix_arithmetic as m

ROOT = Path(__file__).parent
TAGS = ["a", "b1", "c1", "d1", "b2", "c2", "d2", "b3", "c3", "d3", "s", "e12", "e13", "e23"]
EDGES = [
    ("a", "b1"),
    ("b1", "c1"),
    ("c1", "d1"),
    ("a", "b2"),
    ("b2", "c2"),
    ("c2", "d2"),
    ("a", "b3"),
    ("b3", "c3"),
    ("c3", "d3"),
    ("a", "s"),
    ("c1", "e12"),
    ("c2", "e12"),
    ("c1", "e13"),
    ("c3", "e13"),
    ("c2", "e23"),
    ("c3", "e23"),
]
TREE = [x for x in EDGES if x not in [("c2", "e12"), ("c3", "e13"), ("c3", "e23")]]
SPIDER = ["a", "b1", "c1", "a", "b2", "c2", "a", "b3", "c3"]


def main():
    started = time.monotonic()
    A, B = m.read_atlas("4TE62G1-f2r1706B0")
    I = m.eye(1706)
    assert np.array_equal(m.power(A, 2), I) and np.array_equal(m.power(B, 3), I)
    base = {1: A, -1: A, 2: B, -2: m.power(B, 2)}
    slp = json.loads((ROOT / "atlas_fourteen_slp.json").read_text())
    seed = m.power(m.word(slp["root_seed_word"], base), slp["root_seed_power"])
    assert np.array_equal(m.power(seed, 2), I)
    print("Lifted root seed is an involution; rank(g-I)=", m.rank(seed ^ I), flush=True)
    gs = {i + 1: m.word(w, base) for i, w in enumerate(slp["conjugating_generator_words"])}
    gs.update({-i: m.inv(g) for i, g in list(gs.items())})
    raw = {}
    for rec in slp["root_conjugators"]:
        c = m.word(rec["conjugator"], gs)
        ci = m.word([-i for i in reversed(rec["conjugator"])], gs)
        assert np.array_equal(m.mm(c, ci), I)
        g = m.mm(m.mm(c, seed), ci)
        assert np.array_equal(m.power(g, 2), I)
        raw[rec["tag"]] = g
    print("All fourteen root SLPs evaluated in dimension1706.", flush=True)
    phase = {}
    for a, b in EDGES:
        z = m.power(m.mm(raw[a], raw[b]), 3)
        assert np.array_equal(m.power(z, 2), I)
        assert np.array_equal(m.mm(z, A), m.mm(A, z)) and np.array_equal(m.mm(z, B), m.mm(B, z))
        phase[frozenset([a, b])] = z
    signs = {"a": I}
    pending = list(TREE)
    while pending:
        for a, b in list(pending):
            if a in signs:
                signs[b] = m.mm(signs[a], phase[frozenset([a, b])])
                pending.remove((a, b))
            elif b in signs:
                signs[a] = m.mm(signs[b], phase[frozenset([a, b])])
                pending.remove((a, b))
        assert len(signs) + len(pending) == 14
    table = {t: m.mm(signs[t], raw[t]) for t in TAGS}
    edge_set = {frozenset(x) for x in EDGES}
    failures = []
    for a, b in combinations(TAGS, 2):
        exponent = 3 if frozenset([a, b]) in edge_set else 2
        v = m.power(m.mm(table[a], table[b]), exponent)
        if not np.array_equal(v, I):
            failures.append({"pair": [a, b], "exponent": exponent, "rank_minus_I": m.rank(v ^ I)})
    print("All91 Coxeter pair tests; failures:", failures, flush=True)
    sp = m.power(m.word(SPIDER, table), 10)
    print("Spider tenth power rank minus I:", m.rank(sp ^ I), flush=True)
    assert np.array_equal(sp, I)
    centres = []
    cwords = []
    for i, j, k in [(1, 2, 3), (2, 1, 3), (3, 1, 2)]:
        w = ["a", f"b{i}", f"c{i}", f"d{i}", f"b{j}", f"c{j}", f"b{k}"]
        z = m.power(m.word(w, table), 9)
        assert np.array_equal(m.power(z, 2), I)
        assert np.array_equal(m.mm(z, A), m.mm(A, z)) and np.array_equal(m.mm(z, B), m.mm(B, z))
        centres.append(z)
        cwords.append(w)
    diagonal = m.mm(m.mm(centres[0], centres[1]), centres[2])
    table = {t: m.mm(diagonal, g) for t, g in table.items()}
    centres2 = [m.power(m.word(w, table), 9) for w in cwords]
    assert all(np.array_equal(z, m.mm(diagonal, y)) for z, y in zip(centres2, centres))
    centres = centres2
    assert np.array_equal(m.mm(m.mm(centres[0], centres[1]), centres[2]), I)
    assert len({g.tobytes() for g in [I, *centres]}) == 4
    centre_ranks = [m.rank(z ^ I) for z in centres]
    print("Canonical central words f123,f213,f312 ranks minus I:", centre_ranks, flush=True)
    print(
        "They are three distinct nonidentity central involutions and their product is I.",
        flush=True,
    )
    print("Thus the Y333 subgroup contains the complete C2^2 centre of 4.2E6(2).", flush=True)
    # More exact finite relations from the 6/8 cycle translations.
    cycle_data = json.loads((ROOT / "cycle_translation_certificate.json").read_text())["results"]
    cycle_outputs = []
    for rec in cycle_data:
        if rec["candidate"] != 0:
            continue
        cyc = rec["cycle"]
        tr = rec["projective"]["initial_translation_word"]
        v = m.word(tr, table)
        p = rec["projective"]["translation_exponent"]
        vp = m.power(v, p)
        centre_class = next((i for i, z in enumerate([I, *centres]) if np.array_equal(vp, z)), None)
        assert centre_class is not None
        order = p if centre_class == 0 else 2 * p
        prod = m.word(cyc, table)
        po = 5 if len(cyc) == 6 else 7
        pp = m.power(prod, po)
        prod_centre = next((i for i, z in enumerate([I, *centres]) if np.array_equal(pp, z)), None)
        assert prod_centre is not None
        cycle_outputs.append(
            {
                "cycle": cyc,
                "translation_order": order,
                "translation_p_power_centre": centre_class,
                "cycle_product_order": po if prod_centre == 0 else 2 * po,
                "product_base_power_centre": prod_centre,
            }
        )
    print(
        "Lifted cycle data:",
        [
            (len(x["cycle"]), x["translation_order"], x["cycle_product_order"])
            for x in cycle_outputs
        ],
        flush=True,
    )
    np.savez_compressed(
        ROOT / "fourteen_in_4E6_1706.npz",
        generators=np.array([table[t] for t in TAGS]),
        centres=np.array(centres),
        dimension=np.array([1706]),
    )
    result = {
        "dimension": 1706,
        "tags": TAGS,
        "pair_failures": failures,
        "spider_relation": True,
        "central_word_base_words": cwords,
        "central_word_power": 9,
        "central_ranks_minus_I": centre_ranks,
        "centre_order": 4,
        "diagonal_product_killed_by_common_central_shift": True,
        "cycle_data": cycle_outputs,
        "seconds": time.monotonic() - started,
        "scope": "Exact finite 4.2E6(2) representation and central survival. No global geometric descent is asserted.",
    }
    (ROOT / "fourteen_cover_certificate.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        "Saved all matrices and certificate; seconds",
        round(time.monotonic() - started, 3),
        flush=True,
    )
    assert not failures


if __name__ == "__main__":
    main()
