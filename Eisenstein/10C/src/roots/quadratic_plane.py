"""Eisenstein pairings and real cone tests over Q(sqrt(3))."""

import itertools
import numpy as np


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


def hp(a, b):
    z = mul(bar(a), b)
    return z[1:].sum(axis=0) - z[0]


def norm(a):
    return int(a[0] * a[0] - a[0] * a[1] + a[1] * a[1])


def sign(a):
    x, y = map(int, a)
    if not y:
        return (x > 0) - (x < 0)
    if not x:
        return (y > 0) - (y < 0)
    if x * y > 0:
        return (x > 0) - (x < 0)
    z = x * x - 3 * y * y
    return ((x > 0) - (x < 0)) * ((z > 0) - (z < 0))


def qm(a, b):
    return (
        int(a[0]) * int(b[0]) + 3 * int(a[1]) * int(b[1]),
        int(a[0]) * int(b[1]) + int(a[1]) * int(b[0]),
    )


def sub(a, b):
    return (int(a[0]) - int(b[0]), int(a[1]) - int(b[1]))


def cross(a, b):
    return sub(qm(a[0], b[1]), qm(a[1], b[0]))


def dot(a, b):
    z, w = qm(a[0], b[0]), qm(a[1], b[1])
    return (z[0] + w[0], z[1] + w[1])


def iszero(v):
    return all(int(z) == 0 for a in v for z in a)


def contains_zero(V):
    if any(iszero(v) for v in V):
        return True
    nums = [cross(V[1], V[2]), cross(V[2], V[0]), cross(V[0], V[1])]
    den = tuple(sum(n[i] for n in nums) for i in range(2))
    sd = sign(den)
    if sd:
        return all(sign(n) in [0, sd] for n in nums)
    return any(
        sign(cross(V[i], V[j])) == 0 and sign(dot(V[i], V[j])) <= 0
        for i, j in itertools.combinations(range(3), 2)
    )


def plane(z):
    a, b, c, d = map(int, z.flat)
    return ((2 * a - b, 2 * c - d), (3 * d, b))


def fm(a, b):
    return np.stack([mul(a[0], b[0]) + 3 * mul(a[1], b[1]), mul(a[0], b[1]) + mul(a[1], b[0])])


def fp(v, w):
    return np.stack(
        [
            hp(v[:, 0, :], w[:, 0, :]) + 3 * hp(v[:, 1, :], w[:, 1, :]),
            hp(v[:, 0, :], w[:, 1, :]) + hp(v[:, 1, :], w[:, 0, :]),
        ]
    )
