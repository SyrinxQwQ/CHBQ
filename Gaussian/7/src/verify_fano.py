"""Check every Fano pair, octagon recovery and the marked D4 centre."""

import argparse
import json
from itertools import combinations
from pathlib import Path
import numpy as np
from fano_model import (
    marked,
    vertices,
    neighbors,
    edges,
    octagon,
    word,
    inverse_word,
    multiply,
    power,
    IDENTITY,
    exact_order,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for v in vertices:
        assert exact_order(marked[v], 3)
    count = 0
    for a, b in combinations(vertices, 2):
        if b in neighbors[a]:
            assert np.array_equal(word([a, b, a]), word([b, a, b]))
            assert exact_order(word([a, b]), 6)
        else:
            assert np.array_equal(word([a, b]), word([b, a]))
        count += 1
    transport = 0
    for a, b in sorted(edges):
        cycle = octagon(a, b)
        for j in range(8):
            chain = cycle[j + 1 :] + cycle[:j]
            assert np.array_equal(
                multiply(word(chain), marked[chain[-1]], inverse_word(chain)), marked[cycle[j]]
            )
            transport += 1
    c = power(word(["a1", "b1"]), 3)
    assert np.array_equal(power(c, 2), IDENTITY) and not np.array_equal(c, IDENTITY)
    i, j = map(int, np.argwhere(c != IDENTITY)[0])
    report = {
        "dimension": 78,
        "field": 3,
        "generators": 14,
        "pair_relations": count,
        "octagon_recoveries": transport,
        "local_centre_word": "(a1 b1)^3",
        "local_centre_order": 2,
        "nonidentity_entry_one_based": [i + 1, j + 1],
        "entry": int(c[i, j]),
        "identity_entry": int(IDENTITY[i, j]),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
