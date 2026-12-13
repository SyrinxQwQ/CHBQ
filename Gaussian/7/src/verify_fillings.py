"""Replay original relators, all missing-mirror fillings and every D4 transport square."""

import argparse
import json
from pathlib import Path
import numpy as np
from braid_monodromy import evaluate_permutation
from f4_hsquare_intertwiner import word_value, invariant_form, intertwiner
from f4_module import EYE, power, rank
from f4_root_tuples import modular_inverse
from marked_presentation import matching_pairs, change_matching, schreier
from verify_chart_candidate import reduced_matrices
from f4_filling_extension import network
from weierstrass_filling import based_artin


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    d = args.data
    raw = json.loads((d / "recognized_F4_candidate.json").read_text())
    table = reduced_matrices(*(np.asarray(raw["matrices"][str(i)]) for i in range(3, 9)))
    generators = [table[i] for i in range(3, 9)]
    endomorphisms = intertwiner(generators, generators)
    assert len(endomorphisms) == 1
    assert np.array_equal(endomorphisms[0], EYE) or np.array_equal(endomorphisms[0], 2 * EYE)
    marked = json.loads((d / "marked.json").read_text())
    short = json.loads((d / "short.json").read_text())
    for w in short["relators"]:
        assert np.array_equal(word_value(w, table), EYE)
    for g, r, sub in reversed(marked["substitutions"]):
        table[g] = word_value(sub, table)
        table[-g] = word_value([-x for x in reversed(sub)], table)
    for w in marked["relators"]:
        assert np.array_equal(word_value(w, table), EYE)
    braids = json.loads((d / "braids.json").read_text())
    lab = sorted(matching_pairs(tuple(range(6))))
    acts = [[lab.index(change_matching(m, q)) for m in lab] for q in braids["six"]]
    groups = {"original_braids": braids["relators"]}
    for name in ("weierstrass", "degree_f"):
        groups[name] = json.loads((d / f"{name}.json").read_text())["relators"]
    checked = {}
    for name, rels in groups.items():
        assert all(evaluate_permutation(w, braids["six"]) == list(range(6)) for w in rels)
        lifted = schreier(acts, rels)[1]
        for w in lifted:
            assert np.array_equal(word_value(w, table), EYE), (name, w)
        checked[name] = len(lifted)
    new = json.loads((d / "f1.json").read_text())
    maps = based_artin(new["braid"], new["slot"], 10)
    emap = [lab.index(change_matching(m, new["six"])) for m in lab]
    _, _, names = schreier(acts, [])
    edge, ev = network(table, acts, names)
    (fill,) = json.loads((d / "move_Z16_H_f1.json").read_text())
    transitions = [np.asarray(x) for x in fill["transitions"]]
    form, centre = invariant_form()
    squares = 0
    for j in range(15):
        assert np.array_equal(transitions[j] @ centre % 3, centre)
        assert np.array_equal(transitions[j].T @ form @ transitions[j] % 3, form)
        for x, a in enumerate(acts, 1):
            y = a[j]
            y0, v = ev(emap[j], maps[x - 1])
            assert y0 == emap[y]
            assert np.array_equal(edge(j, x) @ transitions[y] % 3, transitions[j] @ v % 3), (j, x)
            squares += 1
    perm = new["six"]
    vanishing = tuple((i, perm[i]) for i in range(6) if i < perm[i])
    powers = []
    for j in range(15):
        inter = len(set(lab[j]) & set(vanishing))
        n = {0: 4, 1: 3, 3: 2}[inter]
        value = EYE
        at = j
        for _ in range(n):
            value = value @ transitions[at] % 3
            at = emap[at]
        assert at == j and np.array_equal(value, EYE)
        row = [j, inter, n, 0, rank(transitions[j] - EYE)]
        powers.append(row)
        if inter == 3:
            assert rank(transitions[j] - EYE) == 12 and not np.array_equal(transitions[j], EYE)
    assert powers == fill["powers"] and fill["allows_filling"]
    report = {
        "short_relators": len(short["relators"]),
        "marked_relators": len(marked["relators"]),
        "matrix_centralizer_dimension": len(endomorphisms),
        "lifted_relators": checked,
        "D4_transport_squares": squares,
        "D4_marking_powers": powers,
        "all_checked_relations_hold": True,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
