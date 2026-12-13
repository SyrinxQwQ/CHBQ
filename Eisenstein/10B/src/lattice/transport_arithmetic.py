#!/usr/bin/env python3
"""Exact Q(sqrt(3), omega) arithmetic for compact transport triangles."""

from pathlib import Path
import sys, json, itertools, math
import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / "ten_c/roots"
sys.path.insert(0, str(ROOT / "nine_b/lattice"))
import lattice_basics as ar

base = json.loads((OLD / "y333_in_N.json").read_text())
inc = json.loads((OLD / "incidence_slice.json").read_text())
G = np.array(base["N_hermitian_gram"], dtype=object)
RE = {t: np.array(v, dtype=object) for t, v in zip(base["Y333_labels"], base["Y333_root_columns"])}
A = np.array(inc["N_to_Allcock_columns"], dtype=object).transpose(1, 0, 2)
T = A[[i for i in range(14) if A[i].any()]]
TZ = ar.e_to_z(T)
aa = TZ.inv() * sp.Matrix([4 if i == 0 else 1 if i % 2 == 0 else 0 for i in range(22)])
bb = TZ.inv() * sp.eye(22)[:, 0]
tau = np.stack(
    [
        np.array(list(aa), dtype=object).reshape(11, 2),
        np.array(list(bb), dtype=object).reshape(11, 2),
    ],
    axis=1,
)
BE = []
for i in range(3):
    b = np.zeros((11, 2), dtype=object)
    b[3 * i] = [2, 0]
    b[3 * i + 1] = [-1, -2]
    b[3 * i + 2] = [-1, 0]
    BE.append(b)
for k in range(2):
    tau[:, k, :] -= ar.mul(BE[2], ar.hp(BE[2], tau[:, k, :], G) / sp.Integer(6))
assert all(not x for k in range(2) for x in ar.hp(BE[2], tau[:, k, :], G))


def project(vectors, v=tau):
    R = np.stack(vectors, axis=1)
    gram = ar.mm(ar.mm(ar.bar(R).transpose(1, 0, 2), G), R)
    zi = ar.e_to_z(gram).inv()
    q = v.copy()
    for k in range(2):
        hs = np.array([ar.hp(r, v[:, k, :], G) for r in vectors], dtype=object)
        co = np.array(list(zi * sp.Matrix(list(hs.flat))), dtype=object).reshape(len(vectors), 2)
        q[:, k, :] -= ar.mul(R, co[None, :, :]).sum(axis=1)
    assert all(not x for r in vectors for k in range(2) for x in ar.hp(r, q[:, k, :], G))
    return q


def clear(v):
    dd = math.lcm(*(int(sp.Rational(x).q) for x in v.flat))
    return np.array([int(dd * x) for x in v.flat], dtype=object).reshape(v.shape)


def hpq(v, w):
    return np.stack(
        [
            ar.hp(v[:, 0, :], w[:, 0, :], G) + 3 * ar.hp(v[:, 1, :], w[:, 1, :], G),
            ar.hp(v[:, 0, :], w[:, 1, :], G) + ar.hp(v[:, 1, :], w[:, 0, :], G),
        ]
    )


def eqmul(x, y):
    return np.stack(
        [ar.mul(x[0], y[0]) + 3 * ar.mul(x[1], y[1]), ar.mul(x[0], y[1]) + ar.mul(x[1], y[0])]
    )


def esign(a):
    x, y = map(int, a)
    if not y:
        return (x > 0) - (x < 0)
    if not x:
        return (y > 0) - (y < 0)
    if x * y > 0:
        return (x > 0) - (x < 0)
    z = x * x - 3 * y * y
    return ((x > 0) - (x < 0)) * ((z > 0) - (z < 0))


def qmul(a, b):
    return (
        int(a[0]) * int(b[0]) + 3 * int(a[1]) * int(b[1]),
        int(a[0]) * int(b[1]) + int(a[1]) * int(b[0]),
    )


def qsub(a, b):
    return (int(a[0]) - int(b[0]), int(a[1]) - int(b[1]))


def cross(a, b):
    return qsub(qmul(a[0], b[1]), qmul(a[1], b[0]))


def dot(a, b):
    z, w = qmul(a[0], b[0]), qmul(a[1], b[1])
    return (z[0] + w[0], z[1] + w[1])


def iszero(v):
    return all(int(z) == 0 for a in v for z in a)


def contains_zero(V):
    if any(iszero(v) for v in V):
        return True
    nums = [cross(V[1], V[2]), cross(V[2], V[0]), cross(V[0], V[1])]
    den = tuple(sum(n[i] for n in nums) for i in range(2))
    sd = esign(den)
    if sd:
        return all(esign(n) in [0, sd] for n in nums)
    return any(
        esign(cross(V[i], V[j])) == 0 and esign(dot(V[i], V[j])) <= 0
        for i, j in itertools.combinations(range(3), 2)
    )


def plane(z):
    a, b, c, d = map(int, z.flat)
    return ((2 * a - b, 2 * c - d), (3 * d, b))


def covectors(U):
    return (
        (U[:, :, 0] - U[:, :, 1]) @ G[:, :, 0] + U[:, :, 1] @ G[:, :, 1],
        U[:, :, 0] @ G[:, :, 1] - U[:, :, 1] @ G[:, :, 0],
    )


def batchpair(Q, v):
    Q0, Q1 = Q
    out = []
    for k in range(2):
        a, b = v[:, k, 0], v[:, k, 1]
        out.append(np.stack([Q0 @ a - Q1 @ b, Q0 @ b + Q1 @ a - Q1 @ b], axis=-1))
    return np.stack(out, axis=1)


def radius(c, v, num, den):
    cc = ar.hp(c, c, G)
    assert cc[1] == 0 and cc[0] < 0
    vv = hpq(v, v)
    cv = np.array([ar.hp(c, v[:, k, :], G) for k in range(2)], dtype=object)
    margin = (num + den) * cc[0] * vv - den * eqmul(cv, ar.bar(cv))
    assert all(x == 0 for x in margin[:, 1])
    result = list(map(int, margin[:, 0]))
    assert esign(result) > 0, result
    return result


def triangle_certificate(vertices, U, c, num, den):
    V = [clear(v) for v in vertices]
    margins = [radius(c, v, num, den) for v in V]
    for a, b in itertools.combinations(V, 2):
        z = hpq(a, b)
        assert not any(z[:, 1]) and esign(z[:, 0]) < 0
    Q = covectors(U)
    values = [batchpair(Q, v) for v in V]
    support = [i for i, z in enumerate(values[-1]) if not z.any()]
    hits = [i for i in range(len(U)) if contains_zero([plane(vals[i]) for vals in values])]
    bad = sorted(set(hits) - set(support))
    return {
        "radius_margin_polynomials": margins,
        "support_indices": support,
        "hit_indices": hits,
        "bad_indices": bad,
    }
