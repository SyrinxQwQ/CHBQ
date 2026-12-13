#!/usr/bin/env python3
"""Actual local arithmetic transports between all L2 flags at a nu-L4 point.

The three generators are ambient integral triflections fixing the nu
vector. All ordered root pairs with Hermitian product -theta are reached,
so this records marked transports, including their unit phases.
"""

from collections import deque
from itertools import product
from pathlib import Path
import json
import sys
import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "inputs"))
import eleven_a_lattice_exact as ar
from exact_geometry_helpers import hp


def apply(matrix, vector):
    return ar.mul(matrix, vector[None, :, :]).sum(axis=1)


def key(value):
    return tuple(map(int, value.flat))


UNITS = [ar.ONE, ar.OM, ar.OM2, -ar.ONE, -ar.OM, -ar.OM2]


def line_key(vector):
    return min(key(ar.mul(vector, unit)) for unit in UNITS)


def span_key(r, s):
    # Bilinear exterior product; primitive marked L2 bases differ only
    # by an Eisenstein unit on their determinant line.
    cross = np.stack([ar.mul(r[j], s[k]) - ar.mul(r[k], s[j]) for j, k in [(1, 2), (2, 0), (0, 1)]])
    assert cross.any()
    return line_key(cross)


def main():
    gram3, gram4 = ar.chain(3), ar.chain(4)
    axes3, axes4 = ar.identity(3), ar.identity(4)
    nu4 = ar.vec(4, {0: ar.ONE, 1: -ar.TH, 2: [-2, 0], 3: ar.TH})
    assert np.array_equal(hp(nu4, nu4, gram4), [3, 0])
    assert all(not hp(nu4, axes4[:, j], gram4).any() for j in range(3))
    generators3, generators4 = [], []
    for j in range(3):
        for n, gram, axes, target in [
            (3, gram3, axes3, generators3),
            (4, gram4, axes4, generators4),
        ]:
            root = axes[:, j]
            row = ar.mul(ar.bar(root[:, None, :]), gram).sum(axis=0)
            refl = ar.identity(n) + ar.mul(
                ar.mul(root[:, None, :], row[None, :, :]), np.array([-1, 1], dtype=object)
            ) / sp.Integer(3)
            assert all(sp.Rational(x).q == 1 for x in refl.flat)
            assert np.array_equal(ar.gram(refl, gram), gram)
            target.append(refl)
        assert np.array_equal(apply(generators4[-1], nu4), nu4)

    identity = ar.identity(3)
    queue = deque([(identity, ())])
    elements = {key(identity): (identity, ())}
    while queue:
        matrix, word = queue.popleft()
        for j, generator in enumerate(generators3, 1):
            new = ar.mm(matrix, generator)
            newkey = key(new)
            if newkey not in elements:
                entry = (new, word + (j,))
                elements[newkey] = entry
                queue.append(entry)
    assert len(elements) == 648

    roots = {
        key(apply(matrix, axes3[:, 0])): apply(matrix, axes3[:, 0])
        for matrix, _ in elements.values()
    }
    assert len(roots) == 72
    assert len({line_key(root) for root in roots.values()}) == 12
    # Independent exhaustive root list. If x^T Q x=2, Cauchy--Schwarz
    # gives |x_j|^2 <= 2(Q^-1)_jj, so this finite box is rigorous.
    real_gram = ar.real_gram(gram3)
    bounds = [int(sp.floor(sp.sqrt(2 * x))) for x in real_gram.inv().diagonal()]
    points = np.array(
        list(product(*(range(-bound, bound + 1) for bound in bounds))), dtype=np.int64
    )
    lengths = np.einsum("bi,ij,bj->b", points, np.array(real_gram.tolist(), dtype=np.int64), points)
    short_vectors = {tuple(map(int, point)) for point in points[lengths == 2]}
    assert short_vectors == set(roots)

    ordered_flags = {
        (key(r), key(s))
        for r in roots.values()
        for s in roots.values()
        if np.array_equal(hp(r, s, gram3), -ar.TH)
    }
    transports = {}
    spans = {}
    for matrix, word in elements.values():
        r, s = apply(matrix, axes3[:, 0]), apply(matrix, axes3[:, 1])
        pair = (key(r), key(s))
        assert pair not in transports
        # Replay the same word in the full L4, not just its L3 Gram block.
        ambient = ar.identity(4)
        for j in word:
            ambient = ar.mm(ambient, generators4[j - 1])
        assert np.array_equal(apply(ambient, nu4), nu4)
        assert np.array_equal(apply(ambient, axes4[:, 0])[:3], r)
        assert np.array_equal(apply(ambient, axes4[:, 1])[:3], s)
        assert not apply(ambient, axes4[:, 0])[3:].any()
        assert not apply(ambient, axes4[:, 1])[3:].any()
        transports[pair] = {
            "r": list(pair[0]),
            "s": list(pair[1]),
            "local_triflection_word": list(word),
        }
        spans.setdefault(span_key(r, s), []).append(pair)

    assert set(transports) == ordered_flags
    assert len(ordered_flags) == 648
    assert len(spans) == 9
    assert {len(flags) for flags in spans.values()} == {72}

    records = {
        "verified": True,
        "scope": "All actual local marked L2 transports; no inference of comparison equality from finite images.",
        "L4_fixed_nu": ar.arr(nu4),
        "L3_basis_in_L4": ["r1", "r2", "r3"],
        "local_generators_fix_nu_vector": True,
        "local_group_order": len(elements),
        "root_vectors": len(roots),
        "root_lines": 12,
        "independent_exhaustive_root_box": bounds,
        "root_box_points": len(points),
        "root_orbit_equals_complete_norm_three_list": True,
        "ordered_phase_normalized_L2_flags": len(ordered_flags),
        "single_transitive_orbit_of_marked_flags": True,
        "distinct_L2_spans": len(spans),
        "flags_per_span": 72,
        "every_word_replayed_in_full_integral_L4": True,
        "external_orthogonal_complement_action": "identity",
        "word_convention": "Left-to-right matrix product of the standard R1,R2,R3 triflections.",
        "transporters": list(transports.values()),
    }
    (HERE / "l4_braid_arrows.json").write_text(json.dumps(records, indent=2) + "\n")
    print(
        "PASS: all 648 phase-marked L2 flags, all nine L2 spans, actual local words fixing nu in L4."
    )


if __name__ == "__main__":
    main()
