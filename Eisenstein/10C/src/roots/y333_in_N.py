#!/usr/bin/env python3
"""Exact Y333 embedding and rank-eleven root extensions in N=3L3+H.

Python standard library only.  This imports and rechecks the existing exact
Eisenstein certificate, then constructs new roots.  No group identification
or assertion about global orbifold presentations is made.
"""

import contextlib
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
with contextlib.redirect_stdout(io.StringIO()):
    from q10_eisenstein_sections import (
        E,
        ZERO,
        ONE,
        w,
        th,
        G,
        ee,
        A,
        B,
        C,
        e,
        f,
        vadd,
        scale,
        h,
        gramof,
        columns_matrix,
        det,
        divisible,
    )


def encode(z):
    assert z.integral()
    return [int(z.a), int(z.b)]


def encode_vector(x):
    return [encode(z) for z in x]


def root_reflect(r, x):
    assert h(r, r, G) == E(3)
    return vadd(x, scale((w - 1) * h(r, x, G) / 3, r))


normal = vadd(A, B, C, scale(th, vadd(e, scale(w, f))))
center = vadd(e, scale(w * w, f))
names, roots = ["a"], [center]
for i in range(3):
    names += [f"b{i + 1}", f"c{i + 1}", f"d{i + 1}"]
    roots += [scale(-1, vadd(ee[3 * i + 2], f)), ee[3 * i + 1], scale(-1, ee[3 * i])]

assert h(normal, normal, G) == E(9)
assert all(divisible(h(normal, x, G), E(3)) for x in ee)
assert h(normal, f, G) == E(3)  # pairing ideal is exactly 3E
assert all(h(normal, x, G) == ZERO for x in roots)
assert all(h(x, x, G) == E(3) for x in roots)

Y = gramof(roots, G)
expected = [[E(3) if i == j else ZERO for j in range(10)] for i in range(10)]
edges = []
for i in range(3):
    b, c, d = 1 + 3 * i, 2 + 3 * i, 3 + 3 * i
    for j, k in [(0, b), (b, c), (c, d)]:
        expected[j][k], expected[k][j] = -th, th
        edges.append([names[j], names[k]])
assert Y == expected
assert det(Y) == E(-(3**7))
# h(normal,x)=3(-sum x_i3 - omega^2 p + q), hence its kernel is
# generated over E by the displayed ten roots, not only up to finite index.
assert [h(normal, x, G) / 3 for x in ee] == [
    ZERO,
    ZERO,
    E(-1),
    ZERO,
    ZERO,
    E(-1),
    ZERO,
    ZERO,
    E(-1),
    -(w * w),
    ONE,
]

# The old extra cubic root is precisely normal/theta.
extra_cubic = scale(ONE / th, normal)
assert h(extra_cubic, extra_cubic, G) == E(3)
assert not all(x.integral() for x in extra_cubic)

# Add one new leaf at the center.  The eleven finite-diagram roots span
# an index-four sublattice, and this index cannot be ignored.
leaf = vadd(normal, scale(-1, f))
assert h(leaf, leaf, G) == E(3)
assert h(center, leaf, G) == -th
assert all(h(x, leaf, G) == ZERO for x in roots[1:])
assert h(normal, leaf, G) == E(6)
leaf_det = det(columns_matrix(roots + [leaf]))
assert leaf_det.norm() == 4
D = vadd(
    scale(th, center),
    *[
        vadd(scale(2, roots[1 + 3 * i]), scale(-th, roots[2 + 3 * i]), scale(-1, roots[3 + 3 * i]))
        for i in range(3)
    ],
)
assert normal == vadd(D, scale(3, f))
assert leaf == vadd(D, scale(2, f))

# An actual eleven-root E-basis uses rho=a13.  Its two large pairings
# are affine/cusp pairs, so they do not give ordinary three-braid edges.
rho = ee[2]
basis_det = det(columns_matrix(roots + [rho]))
assert basis_det.norm() == 1
rho_pairings = [h(rho, x, G) for x in roots]
assert rho_pairings == [ZERO, E(-3), th, ZERO] + [ZERO] * 6
assert h(rho, leaf, G) == E(-3)
assert h(normal, rho, G) == E(-3)

# Better: one leaf attached to the MIDDLE of an arm is already an E-basis.
# All pairwise constraints remain ordinary braid/commutation constraints.
middle_leaf = vadd(ee[0], scale(-th, ee[1]), scale(-1, ee[2]))
assert h(middle_leaf, middle_leaf, G) == E(3)
assert [h(x, middle_leaf, G) for x in roots] == [ZERO, ZERO, -th] + [ZERO] * 7
assert h(normal, middle_leaf, G) == E(3)
middle_det = det(columns_matrix(roots + [middle_leaf]))
assert middle_det.norm() == 1

# The cusp ray f is visible directly: rho+b1=-f.
assert vadd(rho, roots[1]) == scale(-1, f)
assert h(f, f, G) == ZERO
assert h(f, rho, G) == h(f, roots[1], G) == ZERO

# Every displayed root is ordinary, since an actual lattice pairing is a
# unit times theta.  A norm-three reflection always fixes N^vee/N:
# (omega-1)*theta/3 is an Eisenstein unit.
unit = (w - 1) * th / 3
assert unit.integral() and unit.norm() == 1
for r in roots + [leaf, rho, middle_leaf]:
    assert all(divisible(h(r, x, G), th) for x in ee)
    assert any(not divisible(h(r, x, G), E(3)) for x in ee)
    for x in ee:
        assert all(z.integral() for z in root_reflect(r, x))

out = {
    "convention": "h(x,y)=bar(x)^T G y; theta=1+2omega; H[e,f]=theta",
    "N_basis": ["a11", "a12", "a13", "a21", "a22", "a23", "a31", "a32", "a33", "e", "f"],
    "N_hermitian_gram": [[encode(z) for z in row] for row in G],
    "Y333_labels": names,
    "Y333_edges": edges,
    "Y333_root_columns": [encode_vector(x) for x in roots],
    "Y333_gram": [[encode(z) for z in row] for row in Y],
    "primitive_normal": encode_vector(normal),
    "normal_norm": 9,
    "normal_pairing_ideal": "3E",
    "normal_kernel_coordinates": [encode(h(normal, x, G) / 3) for x in ee],
    "Y333_is_full_normal_kernel": True,
    "extra_leaf": encode_vector(leaf),
    "leaf_lattice_index": int(leaf_det.norm()),
    "leaf_determinant": encode(leaf_det),
    "extra_basis_root_rho": encode_vector(rho),
    "basis_lattice_index": int(basis_det.norm()),
    "basis_determinant": encode(basis_det),
    "middle_leaf_root": encode_vector(middle_leaf),
    "middle_leaf_pairings_from_Y333": [encode(h(x, middle_leaf, G)) for x in roots],
    "middle_leaf_basis_index": int(middle_det.norm()),
    "middle_leaf_basis_determinant": encode(middle_det),
    "rho_pairings_Y333": [encode(x) for x in rho_pairings],
    "rho_pairing_leaf": encode(h(rho, leaf, G)),
    "glue_D": encode_vector(D),
    "glue_identity": "normal=D+3f; leaf=D+2f; rho+b1=-f",
    "root_type": "All twelve displayed norm-three roots are ordinary.",
    "scope": "Exact root and lattice certificate only; no global braid presentation asserted.",
}
path = Path(__file__).with_suffix(".json")
path.write_text(json.dumps(out, indent=2) + "\n")
print("Y333 is the entire primitive orthogonal complement of a norm-9 vector in N.")
print("Normal pairing ideal: 3E; normal/theta is the old extra cubic nodal root.")
print("Eleventh root leaf has only one braid edge, to the Y333 center; lattice index = 4.")
print("Eleventh root rho=a13 instead gives an E-basis of all N; lattice index = 1.")
print("Best finite diagram: t=a11-theta*a12-a13 is a single leaf at c1 and gives an E-basis of N.")
print("Pairings of rho with [a,b1,c1,d1,b2,c2,d2,b3,c3,d3]:", rho_pairings)
print("rho+b1=-f exposes a cusp pair; rho also pairs -3 with the extra leaf.")
print("Every displayed root is ordinary; all root triflections fix D(N) pointwise.")
print("All exact assertions passed; wrote", path)
