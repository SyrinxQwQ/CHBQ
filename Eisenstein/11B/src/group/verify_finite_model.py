"""Independent exact replay of the saved Y442 action and normal C3.

This checks a representation on every point. The finite presentation theorem
is the cited Conway--Pritchard/Ivanov theorem, not inferred from these checks.
"""

from pathlib import Path
import json
import time
import numpy as np

P = Path(__file__).resolve().parent
start = time.monotonic()
source = P / "reused/y442_generators.npz"
data = np.load(source)
g = data["generators"]
assert g.shape == (11, 920808)
n = g.shape[1]
identity = np.arange(n, dtype=g.dtype)


def word(indices):
    result = identity.copy()
    for index in indices:
        result = g[index - 1][result]
    return result


edges = {(1, 2), (2, 3), (3, 4), (4, 5), (1, 6), (6, 7), (7, 8), (8, 9), (1, 10), (10, 11)}
for x in g:
    assert np.array_equal(np.sort(x), identity)
    assert np.array_equal(x[x], identity)
for i in range(1, 12):
    for j in range(i + 1, 12):
        assert np.array_equal(word([i, j] * (3 if (i, j) in edges else 2)), identity)
assert np.array_equal(word([1, 2, 3, 1, 6, 7, 1, 10, 11] * 10), identity)

tword = [1, 6, 7, 8, 2, 3, 10] * 9
uword = [1, 2, 3, 4, 6, 7, 10] * 9
t, u = word(tword), word(uword)
assert np.array_equal(t[t], identity) and np.array_equal(u[u], identity)
assert not np.array_equal(t, identity) and not np.array_equal(u, identity)
assert np.array_equal(t[u], u[t])
for index in [1, 2, 3, 4, 5, 6, 7, 8, 10, 11]:
    assert np.array_equal(t[g[index - 1]], g[index - 1][t])
assert np.array_equal(t, data["f213"])
assert np.array_equal(u, data["f123"])

w = json.loads((P / "reused/antipode_word.json").read_text())
zword = tword + w[::-1] + tword + w
z = word(zword)
z2 = z[z]
assert np.all(z != identity)
assert np.array_equal(z[z2], identity)
assert all(np.array_equal(x[z[x]], z2) for x in g)
blocks = np.load(P / "reused/y442_triple_blocks.npz")
assert np.array_equal(z, blocks["z"])
block = blocks["block"]
representatives = blocks["representatives"]
q = blocks["quotient_generators"]
assert len(representatives) == 306936
assert np.array_equal(block[z], block)
for x, y in zip(g, q):
    assert np.array_equal(block[x], y[block])

report = {
    "verified": True,
    "degree": n,
    "generator_count": 11,
    "relator_count": 67,
    "checked_relator_cells": 67 * n,
    "two_E7_words_are_nonidentity_commuting_involutions": True,
    "z_length_unreduced": len(zword),
    "z_order": 3,
    "z_fixed_points": 0,
    "z_cycles_of_length_three": 306936,
    "all_generators_invert_z": True,
    "quotient_degree": len(representatives),
    "seconds": round(time.monotonic() - start, 3),
    "scope": "Exact representation verification; geometric descent is a separate proof.",
}
(P / "finite_model_replay.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
