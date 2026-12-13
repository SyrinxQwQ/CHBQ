#!/usr/bin/env python3
"""Enumerate actual orthogonal root flags in L3/L4 and their integral index."""

from collections import Counter
from itertools import combinations
from pathlib import Path
import json
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form
from local_completion import chain, real_gram, roots, root_line, herm, ZERO, mul, OMEGA

HERE = Path(__file__).resolve().parent


def columns(vector):
    ev = list(zip(vector[::2], vector[1::2]))
    omega = [x for z in ev for x in mul(z, OMEGA)]
    return sp.Matrix.hstack(sp.Matrix(vector), sp.Matrix(omega))


def main():
    results = []
    for rank in [3, 4]:
        gram = chain(rank)
        rr, _ = roots(real_gram(gram))
        lines = sorted({root_line(v) for v in rr})
        ev = [list(zip(v[::2], v[1::2])) for v in lines]
        perp = {
            (i, j)
            for i, j in combinations(range(len(lines)), 2)
            if herm(ev[i], gram, ev[j]) == ZERO
        }
        data = []
        for size in range(2, rank + 1):
            found = []
            for ids in combinations(range(len(lines)), size):
                if not all(pair in perp for pair in combinations(ids, 2)):
                    continue
                matrix = sp.Matrix.hstack(*(columns(lines[i]) for i in ids))
                normal = smith_normal_form(matrix, domain=sp.ZZ)
                diagonal = [abs(int(normal[i, i])) for i in range(2 * size)]
                assert all(diagonal)
                index = sp.prod(diagonal)
                expected = {2: 1, 3: 3, 4: 9}[size]
                assert index == expected
                found.append({"line_ids": ids, "smith_diagonal": diagonal, "index": int(index)})
            expected_counts = {3: {2: 12, 3: 4}, 4: {2: 240, 3: 160, 4: 40}}[rank]
            assert len(found) == expected_counts[size]
            data.append(
                {
                    "size": size,
                    "count": len(found),
                    "index_counts": dict(Counter(x["index"] for x in found)),
                    "flags": found,
                }
            )
        results.append({"factor": f"L{rank}", "root_lines": lines, "flags": data})
    output = {
        "status": "passed",
        "scope": "actual finite local integral flags",
        "results": results,
        "consequence": "Every orthogonal three-root frame inside L4 has strict L3 hull; no primitive one occurs.",
    }
    (HERE / "local_flags.json").write_text(json.dumps(output, indent=2) + "\n")
    print(
        json.dumps(
            [
                {k: v for k, v in item.items() if k != "root_lines" and k != "flags"}
                | {
                    "flags": [
                        {"size": d["size"], "count": d["count"], "index_counts": d["index_counts"]}
                        for d in item["flags"]
                    ]
                }
                for item in results
            ]
        )
    )


if __name__ == "__main__":
    main()
