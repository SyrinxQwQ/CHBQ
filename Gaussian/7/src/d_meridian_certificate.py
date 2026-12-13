"""Identify retained d-meridians and test the exact 162-element retraction."""

import argparse
from itertools import product
import json
from pathlib import Path

from marked_presentation import change_matching, matching_pairs, schreier, reduce_word
from shorten_presentation import canonical


def main():
    p = argparse.ArgumentParser()
    p.add_argument("braids", type=Path)
    p.add_argument("marked", type=Path)
    p.add_argument("short", type=Path)
    p.add_argument("output", type=Path)
    opt = p.parse_args()
    braids = json.loads(opt.braids.read_text())
    data = json.loads(opt.marked.read_text())
    short = json.loads(opt.short.read_text())
    labels = sorted(matching_pairs(tuple(range(6))))
    actions = [[labels.index(change_matching(m, p)) for m in labels] for p in braids["six"]]
    _, _, names = schreier(actions, [])
    numbers = {(i, j): g for g, (i, j, w) in names.items()}
    orders = {3: 3, 4: 3, 5: 3, 6: 2, 7: 3, 8: 6}
    longword = (-8, 6, -8, 6, 8, 6)
    expected = canonical(longword, orders)
    report = []
    for j, kind in enumerate(braids["types"], 1):
        if kind != "d":
            continue
        for i in range(len(labels)):
            if actions[j - 1][i] != i:
                continue
            g0 = numbers[i, j]
            w = (g0,)
            for g, r, sub in data["substitutions"]:
                back = tuple(-x for x in reversed(sub))
                w = reduce_word(
                    v for x in w for v in (sub if x == g else back if x == -g else (x,))
                )
            assert canonical(w, orders) == expected, (i, j, w, expected)
            report.append({"marking": i, "meridian": j, "Schreier_generator": g0, "word": w})
    assert len(report) == 15
    points = list(product(range(3), repeat=3))
    unit = list(range(27))
    Z = [points.index((y, x, z)) for x, y, z in points]
    H = [points.index((x, z, (y + 1) % 3)) for x, y, z in points]
    inv = [H.index(i) for i in unit]
    permutations = {6: Z, -6: Z, 8: H, -8: inv}
    for word in short["relators"]:
        action = unit
        for g in word:
            action = [permutations.get(g, unit)[x] for x in action]
        assert action == unit
    print(
        "Retained d-meridians", len(report), "relations tested", len(short["relators"]), flush=True
    )
    opt.output.write_text(
        json.dumps(
            {
                "d_meridians": report,
                "retraction": {"Z": Z, "H": H},
                "relations_tested": len(short["relators"]),
            }
        )
    )


if __name__ == "__main__":
    main()
