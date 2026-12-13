"""Appendix B. Tangent ranks of the nodal determinantal chart over Q."""

from pathlib import Path
import json
import sympy as sp

x = sp.symbols("x0:5")
A = [
    sp.Matrix(v)
    for v in json.loads(Path("ten_b/geometry/nodal_determinantal_eight_chart.json").read_bytes())[
        "matrices"
    ]
]
assert all(not B.trace() for B in A)
E = [sp.eye(3)[:, i] * sp.eye(3)[j, :] for i in range(3) for j in range(3) if i != j]
E += [sp.diag(1, -1, 0), sp.diag(0, 1, -1)]
M = sum([y * B for y, B in zip(x[1:], A)], x[0] * sp.eye(3))
f = M.det() - x[0] ** 3
C = M.adjugate()


def vec(g):
    d = sp.Poly(g, *x).as_dict()
    return sp.Matrix([d.get(key, 0) for key in sorted(sp.Poly(sum(x) ** 3, *x).as_dict())])


T = sp.Matrix.hstack(*[vec(y * (C * B).trace()) for y in x[1:] for B in E])
# Stabilizer of [1:0:0:0:0], and then all changes of coordinates with a moving node.
O = sp.Matrix.hstack(*[vec(y * sp.diff(f, z)) for y in x for z in x if y != x[0] or z == x[0]])
G = O.row_join(sp.Matrix.hstack(*[vec(x[0] * sp.diff(f, z)) for z in x[1:]]))
emb = sp.Matrix.hstack(*[B.reshape(9, 1) for B in E])
K = sp.Matrix.hstack(
    *[
        sp.Matrix.vstack(*[emb.gauss_jordan_solve((B * R - R * B).reshape(9, 1))[0] for R in A])
        for B in E
    ]
)
assert not any(T * K)
ranks = [v.to_DM().rank() for v in [K, T, O, T.row_join(O)]]
print("Q ranks: conjugation, parameters, orbit, sum", ranks)
assert ranks == [8, 24, 21, 29]
full = [v.to_DM().rank() for v in [G, T.row_join(G)]]
print("Q ranks with moving node", full)
assert full == [25, 33] and full[1] - full[0] == ranks[3] - ranks[2] == 8
