#!/usr/bin/env python3
"""Recheck saved ATLAS words by exact evaluation; no search is repeated."""

from pathlib import Path
import json
import numpy as np
import e6_finite_model as m
from atlas_alignment import read27
from atlas_root_words import value, inv

ROOT = Path(__file__).parent
TAGS = ["a", "b1", "c1", "d1", "b2", "c2", "d2", "b3", "c3", "d3", "s", "e12", "e13", "e23"]


def main():
    A, B = read27(1), read27(2)
    base = {1: A, -1: A, 2: B, -2: m.power(B, 2)}
    ys = np.load(ROOT / "k4_fourteen_generators.npz")["tuples"][0]
    alignment = json.loads((ROOT / "atlas_alignment.json").read_text())
    X = np.array(alignment["intertwiner"], dtype=np.uint8)
    Xi = m.inverse(X)
    target = np.array([m.mm(m.mm(X, g), Xi) for g in ys])
    if alignment["atlas_Frobenius"]:
        target = m.BAR[target]
    table = dict(zip(TAGS, target))
    assert np.array_equal(value(alignment["A_word"], table), A)
    assert np.array_equal(value(alignment["B_word"], table), B)
    slp = json.loads((ROOT / "atlas_fourteen_slp.json").read_text())
    r = m.power(value(slp["root_seed_word"], base), slp["root_seed_power"])
    assert m.rank(r ^ m.I) == 6 and np.array_equal(m.power(r, 2), m.I)
    gens = {i + 1: value(w, base) for i, w in enumerate(slp["conjugating_generator_words"])}
    gens.update({-i: m.inverse(g) for i, g in list(gens.items())})
    for rec in slp["root_conjugators"]:
        c = value(rec["conjugator"], gens)
        ci = value(inv(rec["conjugator"]), gens)
        assert np.array_equal(m.mm(c, ci), m.I)
        assert np.array_equal(m.mm(m.mm(c, r), ci), table[rec["tag"]])
    print("Verified ATLAS normalization words and all 14 root programs.")


if __name__ == "__main__":
    main()
