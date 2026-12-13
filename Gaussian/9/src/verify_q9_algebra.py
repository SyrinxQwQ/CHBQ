#!/usr/bin/env python3
"""Exact algebraic checks for the Gaussian nine-ball triviality proof.

This verifies finite matrices and integer algebra. The geometric normal-circle
extension and the relation eta=c_A*c_B are proved in the Gaussian nine-ball argument.
"""

from pathlib import Path
from math import gcd
from functools import reduce
from itertools import combinations
import json
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form
from sympy.polys.domains import ZZ

PACKAGE = Path(__file__).resolve().parents[1]
CERTIFICATES = PACKAGE / "results"
CERTIFICATES.mkdir(exist_ok=True)


def power(matrix, exponent):
    value = np.eye(len(matrix), dtype=np.int64)
    while exponent:
        if exponent & 1:
            value = value @ matrix % 3
        matrix = matrix @ matrix % 3
        exponent //= 2
    return value


identity = np.eye(2, dtype=np.int64)
a = np.array([[1, 1], [0, 1]], dtype=np.int64)
b = np.array([[1, 0], [2, 1]], dtype=np.int64)
assert np.array_equal(power(a, 3), identity)
assert np.array_equal(power(b, 3), identity)
assert np.array_equal(a @ b @ a % 3, b @ a @ b % 3)
center = power(a @ b % 3, 3)
assert np.array_equal(center, 2 * identity)
assert np.array_equal(power(center, 2), identity)

# Exhaust the generated matrix group. This is a matrix-group verification;
# the abstract center-square relation is separately proved by group words.
seen = {tuple(identity.flat)}
queue = [identity]
for matrix in queue:
    for generator in (a, b):
        image = matrix @ generator % 3
        key = tuple(image.flat)
        if key not in seen:
            seen.add(key)
            queue.append(image)
assert len(seen) == 24

relations = sp.Matrix([[3, 0], [0, 2], [8, -1]])
diagonal = smith_normal_form(relations, domain=ZZ)
invariants = [abs(int(diagonal[j, j])) for j in range(2)]
minors = [int(relations[list(rows), :].det()) for rows in combinations(range(3), 2)]
assert invariants == [1, 1]
assert minors == [6, -3, -16]
assert reduce(gcd, map(abs, minors)) == 1

from fano_model import marked


identity78 = np.eye(78, dtype=np.int64)
assert np.array_equal(power(marked["a1"], 3), identity78)
assert np.array_equal(power(marked["b1"], 3), identity78)
assert np.array_equal(
    marked["a1"] @ marked["b1"] @ marked["a1"] % 3, marked["b1"] @ marked["a1"] @ marked["b1"] % 3
)
c_a = power(marked["a1"] @ marked["b1"] % 3, 3)
assert not np.array_equal(c_a, identity78)
assert np.array_equal(power(c_a, 2), identity78)
different = np.argwhere(c_a != identity78)
i, j = map(int, different[0])

report = {
    "scope": "Finite and integer checks used by the Q9 proof; not a replacement for its geometric arguments.",
    "field": 3,
    "normal_SL2_3_generated_matrix_group_order": len(seen),
    "local_generators": {"a": a.tolist(), "b": b.tolist()},
    "normal_center_matrix": center.tolist(),
    "normal_center_order": 2,
    "abelianization_relation_matrix": [[int(value) for value in row] for row in relations.tolist()],
    "smith_invariants": invariants,
    "maximal_minors": minors,
    "gcd_maximal_minors": 1,
    "schur_quotient_generator_at_t_2_in_F3": (2 * 2 - 2) % 3,
    "marked_F4_local_D4_center": {
        "word": "(a1 b1)^3",
        "nonidentity": True,
        "order": 2,
        "dimension": 78,
        "one_based_nonidentity_entry": [i + 1, j + 1],
        "matrix_entry": int(c_a[i, j]),
        "identity_entry": int(identity78[i, j]),
    },
}
target = CERTIFICATES / "q9_algebra_certificate.json"
target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, indent=2))
print("All Q9 algebra checks passed.")
