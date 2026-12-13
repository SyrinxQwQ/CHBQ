#!/usr/bin/env python3
"""Complete local arithmetic flag orbits, retaining the braid-word marking.

The same arithmetic transporter can have different Coxeter values:
sigma_i^3 has trivial arithmetic endpoint and Coxeter value s_i.
We explicitly retain the chosen word and its S_(n+1) value, so this
certificate cannot be mistaken for a matrix-only proof of descent.
"""

from pathlib import Path
from collections import deque
from fractions import Fraction
from itertools import permutations
import json
import numpy as np
import sympy as sp
from verify_embeddings import ar, apply
from verify_l2_normalizer import reflection, key
from exact_geometry_helpers import hp
from eleven_a_e1_pair_access import enumerate_exact

HERE = Path(__file__).resolve().parent
UNITS = [ar.ONE, ar.OM, ar.OM2, -ar.ONE, -ar.OM, -ar.OM2]


def linekey(vector):
    return min(key(ar.mul(vector, unit)) for unit in UNITS)


def compose(p, q):
    return tuple(p[q[i]] for i in range(len(p)))


def simple_permutation(n, i):
    p = list(range(n + 1))
    p[i - 1], p[i] = p[i], p[i - 1]
    return tuple(p)


def word_permutation(n, word):
    out = tuple(range(n + 1))
    for i in word:
        out = compose(out, simple_permutation(n, abs(i)))
    return out


def replay(gens, word):
    out = ar.identity(len(gens))
    for i in word:
        out = ar.mm(out, gens[i - 1] if i > 0 else ar.power(gens[-i - 1], 2))
    return out


def root_data(n):
    gram = ar.chain(n)
    q = ar.real_gram(gram)
    low, diagonal = q.LDLdecomposition(hermitian=False)
    upper = low.T
    bounds = [int(sp.floor(sp.sqrt(2 * x))) for x in q.inv().diagonal()]
    vectors, nodes = enumerate_exact(
        [[Fraction(x) for x in row] for row in upper.tolist()],
        [Fraction(diagonal[i, i]) for i in range(2 * n)],
        bounds,
        [[int(x) for x in row] for row in q.tolist()],
        Fraction(2),
        2,
    )
    roots = [np.array(v, dtype=object).reshape(n, 2) for v in sorted(vectors)]
    assert len(roots) == {3: 72, 4: 240}[n]
    lookup = {key(r): i for i, r in enumerate(roots)}
    axes = ar.identity(n)
    gens = [reflection(axes[:, j], gram) for j in range(n)]
    root_actions = [[lookup[key(apply(gen, root))] for root in roots] for gen in gens]
    products = [[tuple(map(int, hp(r, s, gram))) for s in roots] for r in roots]
    flags = {
        (i, j) for i in range(len(roots)) for j in range(len(roots)) if products[i][j] == (-1, -2)
    }
    initial = (lookup[key(axes[:, 0])], lookup[key(axes[:, 1])])
    queue = deque([initial])
    transports = {initial: ()}
    while queue:
        pair = queue.popleft()
        for i, action in enumerate(root_actions, 1):
            new = tuple(action[j] for j in pair)
            if new not in transports:
                transports[new] = (i,) + transports[pair]
                queue.append(new)
    assert set(transports) == flags
    assert len(flags) == {3: 648, 4: 6480}[n]
    records = []
    for (i, j), word in transports.items():
        mat = replay(gens, word)
        assert np.array_equal(apply(mat, axes[:, 0]), roots[i])
        assert np.array_equal(apply(mat, axes[:, 1]), roots[j])
        records.append(
            {
                "root_indices": [i, j],
                "word": list(word),
                "chosen_Coxeter_permutation": list(word_permutation(n, word)),
            }
        )
    return locals()


def main():
    out = {
        "verified": True,
        "scope": "All marked local L2 arithmetic flags and strict L3 line frames; chosen actual braid words retain their Coxeter correction. Equality of preselected overlap maps is a separate whole-source naturality statement.",
        "word_convention": "A signed list is the left-to-right product of simple local braid generators; arithmetic R_i has order3, completed s_i has order2.",
    }
    d3 = root_data(3)
    g3, roots3, products3, gens3 = [d3[s] for s in ["gram", "roots", "products", "gens"]]
    full3 = set()
    for i, j in d3["flags"]:
        for k in range(len(roots3)):
            if products3[i][k] == (0, 0) and products3[j][k] == (-1, -2):
                mat = np.stack([roots3[i], roots3[j], roots3[k]], axis=1)
                assert np.array_equal(ar.gram(mat, g3), g3)
                full3.add(key(mat))
    assert len(full3) == 1296
    queue = deque([ar.identity(3)])
    rg3 = {key(ar.identity(3)): ar.identity(3)}
    while queue:
        mat = queue.popleft()
        for gen in gens3:
            new = ar.mm(mat, gen)
            nk = key(new)
            if nk not in rg3:
                rg3[nk] = new
                queue.append(new)
    assert len(rg3) == 648
    assert set(rg3).isdisjoint({key(-mat) for mat in rg3.values()})
    assert full3 == set(rg3) | {key(-mat) for mat in rg3.values()}
    lines3 = sorted({linekey(r) for r in roots3})
    line_index = {r: i for i, r in enumerate(lines3)}
    linevecs = [np.array(r, dtype=object).reshape(3, 2) for r in lines3]
    strict_frames = {
        (i, j, k)
        for i, j, k in permutations(range(len(lines3)), 3)
        if all(not hp(linevecs[x], linevecs[y], g3).any() for x, y in [(i, j), (i, k), (j, k)])
    }
    assert len(strict_frames) == 24
    nu = ar.vec(3, {0: ar.ONE, 1: -ar.TH, 2: [-1, 0]})
    prototype = [nu, ar.identity(3)[:, 0], ar.identity(3)[:, 2]]
    assert np.array_equal(ar.gram(np.stack(prototype, axis=1), g3), 3 * ar.identity(3))
    assert abs(ar.ez(np.stack(prototype, axis=1)).det()) == 3
    start = tuple(line_index[linekey(v)] for v in prototype)
    line_actions = [[line_index[linekey(apply(gen, r))] for r in linevecs] for gen in gens3]
    queue = deque([start])
    framewords = {start: ()}
    while queue:
        frame = queue.popleft()
        for i, action in enumerate(line_actions, 1):
            new = tuple(action[j] for j in frame)
            if new not in framewords:
                framewords[new] = (i,) + framewords[frame]
                queue.append(new)
    assert set(framewords) == strict_frames
    strict_records = []
    for frame, word in framewords.items():
        mat = replay(gens3, word)
        images = [apply(mat, v) for v in prototype]
        assert tuple(line_index[linekey(v)] for v in images) == frame
        strict_records.append(
            {
                "line_indices": list(frame),
                "word": list(word),
                "literal_vector_images": [ar.arr(v) for v in images],
                "chosen_Coxeter_permutation": list(word_permutation(3, word)),
            }
        )
    out["L3"] = {
        "root_vectors": 72,
        "root_lines": 12,
        "enumeration_nodes": d3["nodes"],
        "coordinate_bounds": d3["bounds"],
        "all_roots": [ar.arr(r) for r in roots3],
        "all_line_representatives": [ar.arr(r) for r in linevecs],
        "full_unitary_order": 1296,
        "root_group_order": 648,
        "U_L3_equals_plus_minus_root_group": True,
        "ordered_phase_L2_flags": 648,
        "flag_transporters": d3["records"],
        "strict_ordered_orthogonal_line_frames": 24,
        "strict_unordered_orthogonal_line_frames": 4,
        "strict_frame_index_in_L3": 3,
        "strict_frame_transporters": strict_records,
    }
    print(
        "PASS L3: all72 roots,648 phase-marked L2 flags,24 ordered strict three-line frames; U=±G25.",
        flush=True,
    )
    d4 = root_data(4)
    g4, roots4, products4, gens4 = [d4[s] for s in ["gram", "roots", "products", "gens"]]
    axes4 = ar.identity(4)
    perp = [r for r in roots4 if all(not hp(axes4[:, j], r, g4).any() for j in [0, 1])]
    assert len(perp) == 24
    x = perp[0]
    y = next(r for r in perp if np.array_equal(hp(x, r, g4), -ar.TH))
    complement = np.stack([x, y], axis=1)
    assert np.array_equal(ar.gram(complement, g4), ar.chain(2))
    assert abs(ar.ez(np.concatenate([axes4[:, :2], complement], axis=1)).det()) == 4
    root_transport = {}
    for (i, j), word in d4["transports"].items():
        root_transport.setdefault(key(roots4[i]), word)
    stgens, stwords = [], []
    for r in [x, y]:
        h = root_transport[key(r)]
        word = h + (1,) + tuple(-j for j in h[::-1])
        mat = replay(gens4, word)
        assert np.array_equal(mat, reflection(r, g4))
        assert all(np.array_equal(apply(mat, axes4[:, j]), axes4[:, j]) for j in [0, 1])
        stgens.append(mat)
        stwords.append(word)
    queue = deque([ar.identity(4)])
    stabilizer = {key(ar.identity(4))}
    while queue:
        mat = queue.popleft()
        for gen in stgens:
            new = ar.mm(mat, gen)
            nk = key(new)
            if nk not in stabilizer:
                stabilizer.add(nk)
                queue.append(new)
    assert len(stabilizer) == 24
    out["L4"] = {
        "root_vectors": 240,
        "root_lines": 40,
        "enumeration_nodes": d4["nodes"],
        "coordinate_bounds": d4["bounds"],
        "all_roots": [ar.arr(r) for r in roots4],
        "ordered_phase_L2_flags": 6480,
        "flag_transporters": d4["records"],
        "single_orbit_under_simple_local_braids": True,
        "pointwise_L2_stabilizer_generators": [list(w) for w in stwords],
        "pointwise_L2_stabilizer_order": 24,
        "L2_plus_perp_L2_real_index": 4,
        "root_group_order_by_orbit_stabilizer": 155520,
        "full_U_L4_order": 155520,
        "full_U_L4_proof": "The marked L2 orbit has6480 elements. Its pointwise stabilizer embeds into the discriminant kernel G4 of the complementary L2, so has order at most24. Actual root words realize all24. Hence U(L4)=G32 of order155520.",
    }
    ambiguities = []
    for n in [3, 4]:
        for i in range(1, n + 1):
            gens = d3["gens"] if n == 3 else d4["gens"]
            assert np.array_equal(replay(gens, (i, i, i)), ar.identity(n))
            assert word_permutation(n, (i, i, i)) == simple_permutation(n, i)
            ambiguities.append(
                {
                    "rank": n,
                    "word": [i, i, i],
                    "arithmetic_endpoint": "identity",
                    "completed_permutation": list(simple_permutation(n, i)),
                }
            )
    out["same_arithmetic_endpoint_does_not_determine_completed_value"] = ambiguities
    (HERE / "local_marked_orbits.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        "PASS L4: all240 roots,6480 phase-marked L2 flags, pointwise stabilizer24; U(L4)=G32 of order155520.",
        flush=True,
    )
    print(
        "RETAINED: every chosen braid word and Coxeter correction; arithmetic endpoint alone does not determine it.",
        flush=True,
    )


if __name__ == "__main__":
    main()
