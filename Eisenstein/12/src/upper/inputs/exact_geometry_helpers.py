#!/usr/bin/env python3
"""Exact Q(sqrt(3),omega) geometry helpers inherited from the Fi24 certificate.

All input coordinates are rational in Q(sqrt(3),omega), omega^2+omega+1=0.
The two complex triangles share the fixed negative-phase basepoint
tau9-(1+sqrt(3))*theta*(f1+f2)/600.  Both ordinary norm-three
mirrors and every possible norm-3/2 projected trace are exhausted.
The norm-3/2 traces are tested through their doubled norm-six vectors.

Dependencies: Python 3, NumPy, SymPy and a C++17 compiler.
The generated C++ enumeration has a rational, conservative roundoff bound;
its output is checked with exact integer norms and exact convex-hull tests.
"""

from pathlib import Path
import itertools, json, math, subprocess, time
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_decomp

HERE = Path(__file__).resolve().parent


def mul(a, b):
    return np.stack(
        [
            a[..., 0] * b[..., 0] - a[..., 1] * b[..., 1],
            a[..., 0] * b[..., 1] + a[..., 1] * b[..., 0] - a[..., 1] * b[..., 1],
        ],
        axis=-1,
    )


def bar(a):
    return np.stack([a[..., 0] - a[..., 1], -a[..., 1]], axis=-1)


def hp(a, b, G):
    return mul(mul(bar(a[:, None, :]), G).sum(axis=0), b).sum(axis=0)


def ez(A):
    out = sp.zeros(2 * A.shape[0], 2 * A.shape[1])
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            a, b = A[i, j]
            out[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = sp.Matrix([[a, -b], [b, a - b]])
    return out


def realgram(G):
    n = len(G)
    Q = sp.zeros(2 * n)
    for i in range(n):
        for j in range(n):
            a, b = map(int, G[i, j])
            Q[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = (
                sp.Matrix([[2 * a - b, -a - b], [-a + 2 * b, 2 * a - b]]) / 3
            )
    assert Q == Q.T and all(a.q == 1 for a in Q)
    return Q


def rational(a):
    return np.vectorize(sp.Rational, otypes=[object])(np.array(a, dtype=object))


def clear(v):
    den = math.lcm(*(int(sp.Rational(x).q) for x in v.flat))
    return np.array([int(den * x) for x in v.flat], dtype=object).reshape(v.shape)


def sign(v):
    a, b = map(int, v)
    if not b:
        return (a > 0) - (a < 0)
    if not a:
        return (b > 0) - (b < 0)
    if a * b > 0:
        return (a > 0) - (a < 0)
    q = a * a - 3 * b * b
    return ((a > 0) - (a < 0)) * ((q > 0) - (q < 0))


def smul(v, w):
    return (v[0] * w[0] + 3 * v[1] * w[1], v[0] * w[1] + v[1] * w[0])


def sub(v, w):
    return (v[0] - w[0], v[1] - w[1])


def cross(v, w):
    return sub(smul(v[0], w[1]), smul(v[1], w[0]))


def dot(v, w):
    a, b = smul(v[0], w[0]), smul(v[1], w[1])
    return (a[0] + b[0], a[1] + b[1])


def plane(z):
    a, b, c, d = map(int, z.flat)
    return ((2 * a - b, 2 * c - d), (3 * d, b))


def contains_zero(V):
    if any(all(x == 0 for y in v for x in y) for v in V):
        return True
    nums = [cross(V[1], V[2]), cross(V[2], V[0]), cross(V[0], V[1])]
    den = tuple(sum(v[i] for v in nums) for i in range(2))
    sd = sign(den)
    if sd:
        return all(sign(v) in [0, sd] for v in nums)
    return any(
        sign(cross(V[i], V[j])) == 0 and sign(dot(V[i], V[j])) <= 0
        for i, j in itertools.combinations(range(3), 2)
    )


def qhp(v, w, G):
    return np.stack(
        [
            hp(v[:, 0], w[:, 0], G) + 3 * hp(v[:, 1], w[:, 1], G),
            hp(v[:, 0], w[:, 1], G) + hp(v[:, 1], w[:, 0], G),
        ]
    )


def qmul(x, y):
    return np.stack([mul(x[0], y[0]) + 3 * mul(x[1], y[1]), mul(x[0], y[1]) + mul(x[1], y[0])])


def encmat(a):
    return [[str(z) for z in row] for row in a.tolist()]


def scalar_tests(vals):
    zz = [plane(v) for v in vals]
    cr = [cross(zz[1], zz[2]), cross(zz[2], zz[0]), cross(zz[0], zz[1])]
    return (
        [x for z in zz for x in z]
        + cr
        + [tuple(sum(v[i] for v in cr) for i in range(2))]
        + [dot(zz[i], zz[j]) for i, j in itertools.combinations(range(3), 2)]
    )


def polynomial_coefficients(vzero, vone, vminus):
    co = [
        np.array(vzero, dtype=object),
        (np.array(vone, dtype=object) - np.array(vminus, dtype=object)) / sp.Integer(2),
        (np.array(vone, dtype=object) + np.array(vminus, dtype=object)) / sp.Integer(2)
        - np.array(vzero, dtype=object),
    ]
    den = math.lcm(*(int(sp.Rational(x).q) for v in co for x in v))
    co = [tuple(int(x * den) for x in v) for v in co]
    if not any(any(v) for v in co):
        return None
    gg = math.gcd(*(abs(x) for v in co for x in v))
    return tuple(tuple(x // gg for x in v) for v in co)


def uniform_sign_margin(co, delta):
    first = next(i for i, v in enumerate(co) if any(v))
    sg = sign(co[first])
    margin = np.array(co[first], dtype=object) * sg
    for j in range(first + 1, 3):
        margin -= np.array(co[j], dtype=object) * sign(co[j]) * delta ** (j - first)
    den = math.lcm(*(int(sp.Rational(x).q) for x in margin))
    return sign([int(x * den) for x in margin])
