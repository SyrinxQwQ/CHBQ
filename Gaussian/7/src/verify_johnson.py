"""Exact Johnson quotient, alternating form and Fano marking coordinates."""

import argparse
import json
from pathlib import Path
from itertools import combinations
import numpy as np
from fano_model import neighbors

triples = list(combinations(range(6), 3))
I6 = np.eye(6, dtype=np.int64)
I14 = np.eye(14, dtype=np.int64)
I20 = np.eye(20, dtype=np.int64)
J = np.zeros((6, 6), dtype=np.int64)
for i in range(3):
    J[i, i + 3] = 1
    J[i + 3, i] = -1
basis = [I6[:, i] for i in range(6)]


def determinant3(a):
    """Exact determinant of a three by three integer matrix."""
    return int(
        a[0, 0] * (a[1, 1] * a[2, 2] - a[1, 2] * a[2, 1])
        - a[0, 1] * (a[1, 0] * a[2, 2] - a[1, 2] * a[2, 0])
        + a[0, 2] * (a[1, 0] * a[2, 1] - a[1, 1] * a[2, 0])
    )


def wedge3(vectors):
    a = np.column_stack(vectors)
    return np.array([determinant3(a[list(t), :]) for t in triples], dtype=np.int64) % 3


def exterior3(a):
    return (
        np.array(
            [[determinant3(a[np.ix_(r, c)]) for c in triples] for r in triples], dtype=np.int64
        )
        % 3
    )


def row_reduce3(matrix):
    a = np.array(matrix, dtype=np.int64) % 3
    row = 0
    pivots = []
    for col in range(a.shape[1]):
        candidates = np.flatnonzero(a[row:, col])
        if not len(candidates):
            continue
        pivot = row + int(candidates[0])
        a[[row, pivot]] = a[[pivot, row]]
        a[row] = a[row] * (1 if a[row, col] == 1 else 2) % 3
        for other in range(a.shape[0]):
            if other != row and a[other, col]:
                a[other] = (a[other] - a[other, col] * a[row]) % 3
        pivots.append(col)
        row += 1
        if row == a.shape[0]:
            break
    return a, pivots


def inverse3(matrix):
    size = matrix.shape[0]
    reduced, pivots = row_reduce3(np.column_stack([matrix, np.eye(size, dtype=np.int64)]))
    assert pivots[:size] == list(range(size))
    assert np.array_equal(reduced[:, :size], np.eye(size, dtype=np.int64))
    return reduced[:, size:]


def power3(matrix, exponent):
    result = np.eye(matrix.shape[0], dtype=np.int64)
    while exponent:
        if exponent & 1:
            result = result @ matrix % 3
        matrix = matrix @ matrix % 3
        exponent //= 2
    return result


Omega = (
    np.column_stack(
        [
            sum(
                (wedge3([basis[i], basis[i + 3], basis[k]]) for i in range(3)),
                np.zeros(20, dtype=np.int64),
            )
            for k in range(6)
        ]
    )
    % 3
)
contraction = np.zeros((6, 20), dtype=np.int64)
for j, (a, b, c) in enumerate(triples):
    contraction[:, j] = J[a, b] * basis[c] + J[b, c] * basis[a] + J[c, a] * basis[b]
QL = np.array([[determinant3(J[np.ix_(a, b)]) for b in triples] for a in triples], dtype=np.int64)
# Hain--Reed normalization at genus three:
# q_W = 2 q_(exterior^3 H) - contraction^* q_H.
QW = (2 * QL - contraction.T @ J @ contraction) % 3
assert np.array_equal(contraction @ Omega % 3, 2 * I6)
assert not np.any(QW @ Omega % 3)
assert len(row_reduce3(QW)[1]) == 14

_, pivot_rows = row_reduce3(Omega.T)
free_rows = [i for i in range(20) if i not in pivot_rows]
projection20 = (I20 - Omega @ inverse3(Omega[pivot_rows, :]) @ I20[pivot_rows, :]) % 3
projection = projection20[free_rows, :]
Q14 = QW[np.ix_(free_rows, free_rows)]
assert len(row_reduce3(Q14)[1]) == 14
assert not np.any(projection @ Omega % 3)

# The actual Fano labels on the tetrahedron in the n-normal tube.
coordinates = {
    "a1": (1, 0, 0, 0, 0, 0),  # A12 = e1
    "a2": (0, 1, 0, 0, 0, 0),  # A13 = e2
    "c3": (-1, -1, 0, 0, 0, 0),  # A14 = -e1-e2
    "a3": (0, 0, 1, 0, 0, 0),  # A23 = e3
    "c2": (1, 0, -1, 0, 0, 0),  # A24 = e1-e3
    "c1": (0, 1, 1, 0, 0, 0),  # A34 = e2+e3
    "x1": (0, 0, 0, 1, 0, 0),  # B124 = f1
    "x2": (0, 0, 0, 0, 1, 0),  # B134 = f2
    "x3": (0, 0, 0, 0, 0, 1),  # B234 = f3
    "x": (0, 0, 0, 1, -1, 1),  # B123 = f1-f2+f3
}
T = {}
W = {}
for tag, coordinates6 in coordinates.items():
    v = np.array(coordinates6, dtype=np.int64)
    T[tag] = (I6 + np.outer(v, v @ J)) % 3
    W[tag] = projection @ exterior3(T[tag])[:, free_rows] % 3
    assert np.array_equal(W[tag].T @ Q14 @ W[tag] % 3, Q14)

# Eight tags in a framed octagon have zero W-coordinate after choosing its
# Levi complement. Only a1 and c1 remain unknown (14+14 scalar coordinates).
zero14 = np.zeros((14, 14), dtype=np.int64)
unknown = {tag: np.zeros((14, 28), dtype=np.int64) for tag in coordinates}
unknown["a1"] = np.column_stack([I14, zero14])
unknown["c1"] = np.column_stack([zero14, I14])
relations = []
for a, b in combinations(coordinates, 2):
    va = np.array(coordinates[a], dtype=np.int64)
    vb = np.array(coordinates[b], dtype=np.int64)
    adjacent = int(va @ J @ vb) % 3 != 0
    assert adjacent == (b in neighbors[a])
    A, B = W[a], W[b]
    wa, wb = unknown[a], unknown[b]
    if adjacent:
        assert np.array_equal(T[a] @ T[b] @ T[a] % 3, T[b] @ T[a] @ T[b] % 3)
        equation = (I14 + A @ B - B) @ wa + (A - I14 - B @ A) @ wb
    else:
        assert np.array_equal(T[a] @ T[b] % 3, T[b] @ T[a] % 3)
        equation = (I14 - B) @ wa - (I14 - A) @ wb
    relations.append(equation % 3)
relation_matrix = np.vstack(relations)
assert len(row_reduce3(relation_matrix)[1]) == 27
wa = -projection @ wedge3([basis[0], basis[2], basis[5]]) % 3
wc = projection @ wedge3([basis[1], basis[2], basis[3] - basis[4] + basis[5]]) % 3
assert not np.any(relation_matrix @ np.concatenate([wa, wc]) % 3)

Avol = projection @ wedge3(basis[:3]) % 3
U6 = power3(T["a2"] @ T["x"] @ T["a3"] % 3, 4)
UW = power3(W["a2"] @ W["x"] @ W["a3"] % 3, 4)
assert np.array_equal(U6 @ T["c1"] % 3, I6)
assert np.array_equal((I14 - UW) @ wa % 3, Avol)

stack = np.vstack([W[tag] - I14 for tag in ("a1", "a2", "c3", "a3", "c2", "c1")])
assert len(row_reduce3(stack)[1]) == 13
assert not np.any(stack @ Avol % 3)
parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
args = parser.parse_args()
report = {
    "primitive_alternating_form_rank": 14,
    "contraction_Omega_scalar": 2,
    "Siegel_fixed_space_dimension": 1,
    "Siegel_relations_rank": 13,
    "Fano_marking_equation_rank": 27,
    "marking_unknowns": 28,
    "all_linear_algebra_over_F3": True,
}
args.output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
