"""Evaluate a surviving tuple on additional full-chart and filling words."""

import argparse
import json
from pathlib import Path

import numpy as np

from braid_monodromy import evaluate_permutation
from f4_hsquare_intertwiner import word_value
from f4_module import EYE, power, rank
from f4_node_axes import Lie_basis
from f4_root_tuples import span_coordinates
from marked_presentation import change_matching, matching_pairs, schreier


def reduced_matrices(A, B, C, Z, D, H):
    table = {i: g for i, g in zip(range(3, 9), (A, B, C, Z, D, H))}
    orders = {3: 3, 4: 3, 5: 3, 6: 2, 7: 3, 8: 6}
    table.update({-j: power(u, orders[j] - 1) for j, u in table.copy().items()})
    return table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("squares", type=Path)
    p.add_argument("solutions", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    data = args.data
    braids = json.loads((data / "braids.json").read_text())
    marked = json.loads((data / "marked.json").read_text())
    orbits = np.load(data / "Z_orbits.npz")["tuples"].astype(np.int64)
    squares = np.load(args.squares)
    sols = np.load(args.solutions)
    lab = sorted(matching_pairs(tuple(range(6))))
    actions = [[lab.index(change_matching(m, p)) for m in lab] for p in braids["six"]]
    groups = {"omitted_braids": [r for r in braids["relators"] if len(r) > 180]}
    for name in ("weierstrass", "degree_f"):
        groups[name] = json.loads((data / f"{name}.json").read_text())["relators"]
    for name in groups:
        assert all(
            evaluate_permutation(w, braids["six"]) == list(range(6)) for w in groups[name]
        ), name
        groups[name] = sorted(schreier(actions, groups[name])[1], key=lambda w: (len(w), w))
    geom = json.loads((data / "mixed_contacts.json").read_text())
    out = []
    lie = Lie_basis()
    coords = span_coordinates(lie)
    for i, H in zip(sols["indices"], sols["H"].astype(np.int64)):
        orb = int(squares["indices"][i])
        table = reduced_matrices(*orbits[orb], H)
        same_lie = True
        for v in lie:
            try:
                coords(H @ v @ table[-8] % 3)
            except AssertionError:
                same_lie = False
                break
        fixed = 26 - rank(np.vstack([table[g] - EYE for g in range(3, 9)]))
        contacts = []
        for m in geom:
            for pair in m["lifts"]:
                commutable = not np.any(
                    (
                        word_value(pair["d"], table) @ word_value(pair["f"], table)
                        - word_value(pair["f"], table) @ word_value(pair["d"], table)
                    )
                    % 3
                )
                if commutable:
                    contacts.append([m["line"], pair["marking"]])
        # Original generators are filled in back-to-front. Inverse words
        # are evaluated independently so no guess about their order is used.
        for g, r, sub in reversed(marked["substitutions"]):
            table[g] = word_value(sub, table)
            table[-g] = word_value([-x for x in reversed(sub)], table)
        checked = {}
        for name, rels in groups.items():
            failures = []
            for w in rels:
                mat = word_value(w, table)
                if np.any(mat - EYE):
                    failures.append({"word": w, "rank_minus_identity": rank(mat - EYE)})
            checked[name] = {"tested": len(rels), "failures": len(failures), "first": failures[:1]}
        print(
            "Survivor",
            i,
            "Z orbit",
            orb,
            "fixed space",
            fixed,
            "preserves Lie algebra",
            same_lie,
            "commuting mixed contacts",
            contacts,
            flush=True,
        )
        for name, block in checked.items():
            print(name, block["tested"], block["failures"], flush=True)
        out.append(
            {
                "square_index": int(i),
                "Z_orbit": orb,
                "fixed_dimension": fixed,
                "preserves_Lie_algebra": same_lie,
                "commuting_contacts": contacts,
                "extensions": checked,
            }
        )
    args.output.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
