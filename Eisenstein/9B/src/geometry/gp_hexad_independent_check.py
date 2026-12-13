#!/usr/bin/env python3
"""Independent exact check of the new GP hexad's relative homology data.

Reconstructs T from the ambient N basis and uses rational 22x22 matrices,
without importing the search script or its finite-field routines.
"""

import json
from pathlib import Path
import sympy as s

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V5 = ROOT / "ten_c"
src = HERE.parent / "lattice/long_hexad_orthogonal_b1_GP.json"
d = json.loads(src.read_text())
inc = json.loads((V5 / "roots/incidence_slice.json").read_text())


def add(x, y):
    return (x[0] + y[0], x[1] + y[1])


def mul(x, y):
    return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0] - x[1] * y[1])


def bar(x):
    return (x[0] - x[1], -x[1])


def sm(v, z):
    return [mul(x, z) for x in v]


def hp(v, w):
    z = (0, 0)
    for j, (x, y) in enumerate(zip(v, w)):
        q = mul(bar(x), y)
        z = add(z, (-q[0], -q[1]) if j == 0 else q)
    return z


def zin(columns):
    z = s.zeros(22, 2 * len(columns))
    for j, v in enumerate(columns):
        for i, (a, b) in enumerate(v):
            z[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = s.Matrix([[a, -b], [b, a - b]])
    return z


def rank3(mat):
    a = [[int(x) % 3 for x in row] for row in mat]
    r = 0
    piv = []
    for j in range(len(a[0])):
        p = next((i for i in range(r, len(a)) if a[i][j]), None)
        if p is None:
            continue
        a[r], a[p] = a[p], a[r]
        q = pow(a[r][j], -1, 3)
        a[r] = [(q * x) % 3 for x in a[r]]
        for i in range(len(a)):
            if i != r:
                q = a[i][j]
                a[i] = [(x - q * y) % 3 for x, y in zip(a[i], a[r])]
        piv.append(j)
        r += 1
        if r == len(a):
            break
    return r, a, piv


active = d["active_ambient_indices"]
Ncols = [[tuple(inc["N_to_Allcock_columns"][j][i]) for i in active] for j in range(11)]
A = [(1, 0), (-1, -2), (-2, 0)] * 3 + [(0, 0)] * 2
g = [(0, 0)] * 11
for v, c in zip(Ncols, A):
    g = [add(x, y) for x, y in zip(g, sm(v, c))]
g = sm(g, (-s.Rational(1, 3), -s.Rational(2, 3)))
assert all(s.denom(x) == 1 for v in g for x in v)
Tcols = [g] + Ncols[1:]
TZ = zin(Tcols)
NZ = zin(Ncols)
assert abs(TZ.det() / NZ.det()) == s.Rational(1, 3)
Tinv = TZ.inv()
gram = [[hp(v, w) for w in Tcols] for v in Tcols]
J = []
for row in gram:
    out = []
    for z in row:
        q = mul(z, (-s.Rational(1, 3), -s.Rational(2, 3)))
        assert all(s.denom(x) == 1 for x in q)
        out.append(int(sum(q)) % 3)
    J.append(out)
rank, R, piv = rank3(J)
assert rank == 10
f = next(i for i in range(11) if i not in piv)
rad = [0] * 11
rad[f] = 1
for i, j in enumerate(piv):
    rad[j] = -R[i][f] % 3
assert all(sum(J[i][j] * rad[j] for j in range(11)) % 3 == 0 for i in range(11))
nodes = [[tuple(v) for v in r] for r in d["six_orthogonal_roots"]]
B = [tuple(v) for v in d["long_vector_before"]]
assert [tuple(sum(r[j][k] for r in nodes) for k in range(2)) for j in range(11)] == sm(B, (1, 2))
assert [[hp(v, w) for w in nodes] for v in nodes] == [
    [(3 if i == j else 0, 0) for j in range(6)] for i in range(6)
]
classes = []
for v in nodes:
    z = Tinv * s.Matrix([a for x in v for a in x])
    assert all(x.q == 1 for x in z)
    classes.append([int(z[2 * j] + z[2 * j + 1]) % 3 for j in range(11)])
C = [list(row) for row in zip(*classes)]
rC, RC, pC = rank3(C)
rCR = rank3([row + [rad[i]] for i, row in enumerate(C)])[0]
assert (rC, rCR) == (5, 6)
assert all(sum(row) % 3 == 0 for row in C)
assert len(pC) == 5
# A unique all-support relation means that no four-subset can support
# the plane relation whose local coefficients are +/-1.
import itertools

four_ranks = {
    ",".join(map(str, I)): rank3([[row[j] for j in I] for row in C])[0]
    for I in itertools.combinations(range(6), 4)
}
assert all(r == 4 for r in four_ranks.values())
out = {
    "T_over_N_index": 3,
    "rank_of_J": rank,
    "radical": rad,
    "six_relative_classes": classes,
    "relative_span_rank": rC,
    "relative_span_plus_radical_rank": rCR,
    "H3_span_rank": rCR - 1,
    "unique_relation": [1] * 6,
    "four_subset_ranks": four_ranks,
    "six_orthogonal_roots_and_sum_independently_checked": True,
    "GP_reason": "rank5 plus a unique full-support relation excludes a four-node plane relation; the only remaining six-node type is general position.",
    "PASS": True,
}
(HERE / "gp_hexad_independent_check.json").write_text(json.dumps(out, indent=2) + "\n")
print(
    json.dumps(
        {"H3_rank": 5, "unique_relation": [1] * 6, "four_subset_ranks": [4] * 15, "PASS": True}
    )
)
