#!/usr/bin/env python3
"""Construct L(omega_4) inside the third exterior power of the 27-module.

All divided-power root operators are used. In particular this does not
confuse invariance under the Lie algebra with invariance under root groups.
The symmetric dot form is contravariant, since opposite minuscule root
operators are transposes. Its radical on a cyclic highest-weight module
gives the simple highest-weight quotient.
"""

from pathlib import Path
from itertools import combinations
from collections import Counter
import json, time
import numpy as np
import e6_finite_model as m

ROOT = Path(__file__).parent


def action(v, columns):
    out = 0
    while v:
        bit = v & -v
        j = bit.bit_length() - 1
        out ^= columns[j]
        v ^= bit
    return out


def main():
    start = time.monotonic()
    triples = list(combinations(range(27), 3))
    index = {t: i for i, t in enumerate(triples)}
    weights = np.array(m.WEIGHTS, dtype=np.int64)
    target = np.array([0, 0, 1, 0, 0, 0])
    highest = [
        j for j, t in enumerate(triples) if np.array_equal(weights[list(t)].sum(axis=0), target)
    ]
    assert len(highest) == 1
    ops = []
    labels = []
    for sign in [1, -1]:
        for i, r in enumerate(m.SIMPLE):
            N = m.root_operator(r if sign == 1 else m.neg(r))
            mapping = {j: int(np.flatnonzero(N[:, j])[0]) for j in range(27) if np.any(N[:, j])}
            parts = [[0] * 2925 for _ in range(3)]
            for j, t in enumerate(triples):
                for k in range(1, 4):
                    for selected in combinations(range(3), k):
                        if any(t[p] not in mapping for p in selected):
                            continue
                        out = list(t)
                        for p in selected:
                            out[p] = mapping[t[p]]
                        if len(set(out)) < 3:
                            continue
                        q = index[tuple(sorted(out))]
                        parts[k - 1][j] ^= 1 << q
            for k, columns in enumerate(parts, 1):
                if any(columns):
                    ops.append(columns)
                    labels.append((sign, i, k))
    # The highest vector is annihilated by every positive divided power.
    for label, op in zip(labels, ops):
        if label[0] == 1:
            assert op[highest[0]] == 0
    basis = []
    pivots = {}

    def add(v):
        while v:
            p = v.bit_length() - 1
            if p in pivots:
                v ^= pivots[p]
            else:
                pivots[p] = v
                basis.append(v)
                return True
        return False

    add(1 << highest[0])
    cursor = 0
    while cursor < len(basis):
        v = basis[cursor]
        for op in ops:
            add(action(v, op))
        cursor += 1
        if cursor % 250 == 0:
            print(
                "Exterior highest-weight closure:",
                cursor,
                "processed,",
                len(basis),
                "dimension",
                flush=True,
            )
    dim = len(basis)
    print("Cyclic highest-weight submodule dimension", dim, "operators", len(ops), flush=True)
    gram = []
    for v in basis:
        row = 0
        for j, w in enumerate(basis):
            if (v & w).bit_count() & 1:
                row |= 1 << j
        gram.append(row)
    gp = {}
    for row in gram:
        while row:
            j = row.bit_length() - 1
            if j in gp:
                row ^= gp[j]
            else:
                gp[j] = row
                break
    simple_dimension = len(gp)
    print(
        "Contravariant form rank",
        simple_dimension,
        "radical dimension",
        dim - simple_dimension,
        flush=True,
    )
    assert simple_dimension == 1702
    # Formal characters of Lambda^3: reduce each integral weight to its dominant orbit representative.
    dominant = Counter()
    for t in triples:
        w = weights[list(t)].sum(axis=0)
        while np.any(w < 0):
            i = int(np.flatnonzero(w < 0)[0])
            w = w - w[i] * m.FORM[:, i]
        dominant[tuple(map(int, w))] += 1
    print("Exterior formal-character dominant orbit totals", dict(dominant), flush=True)
    result = {
        "exterior_dimension": 2925,
        "highest_weight_our_numbering": target.tolist(),
        "highest_weight_Bourbaki_numbering": [0, 0, 0, 1, 0, 0],
        "highest_basis_triple": list(triples[highest[0]]),
        "divided_power_operators": len(ops),
        "highest_cyclic_submodule_dimension": dim,
        "contravariant_rank": simple_dimension,
        "radical_dimension": dim - simple_dimension,
        "dominant_orbit_totals": [
            {"weight": list(w), "total": n} for w, n in sorted(dominant.items())
        ],
        "seconds": time.monotonic() - start,
        "scope": "An exact construction of the algebraic simple highest-weight1702 module from Lambda^3(27). An identification with the ATLAS1702 quotient and a geometric lift to the exceptional Schur cover are separate statements.",
    }
    (ROOT / "exterior_1702_certificate.json").write_text(json.dumps(result, indent=2) + "\n")
    width = (2925 + 7) // 8
    packed = np.array([np.frombuffer(v.to_bytes(width, "little"), dtype=np.uint8) for v in basis])
    np.savez_compressed(
        ROOT / "exterior_1702_data.npz",
        highest_submodule_basis=packed,
        gram_rows=np.array(
            [np.frombuffer(v.to_bytes((dim + 7) // 8, "little"), dtype=np.uint8) for v in gram]
        ),
    )
    print(
        "Saved exterior1702 construction; seconds", round(time.monotonic() - start, 3), flush=True
    )


if __name__ == "__main__":
    main()
