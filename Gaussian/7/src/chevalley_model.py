"""Integer Chevalley construction for the E6 fold over F3."""

from functools import cache
from itertools import combinations

import numpy as np

FORM = 2 * np.eye(6, dtype=np.int64)
for i, j in [(0, 1), (1, 2), (2, 3), (3, 4), (2, 5)]:
    FORM[i, j] = FORM[j, i] = -1
SIMPLE = [tuple(row) for row in np.eye(6, dtype=np.int64)]
ZERO = (0,) * 6


def plus(x, y):
    return tuple(a + b for a, b in zip(x, y))


def scale(k, x):
    return tuple(k * a for a in x)


def pairing(x, y):
    return int(np.asarray(x) @ FORM @ np.asarray(y))


roots = set(SIMPLE)
while True:
    closed = roots | {plus(r, scale(-pairing(r, a), a)) for r in roots for a in SIMPLE}
    if closed == roots:
        break
    roots = closed
assert len(roots) == 72
ROOT_INDEX = {r: 6 + i for i, r in enumerate(sorted(roots))}
IDENTITY = np.eye(78, dtype=np.int64)
COCYCLE = (np.tril(FORM, -1) + np.eye(6, dtype=np.int64)) % 2
FOLD = (4, 3, 2, 1, 0, 5)
FOLD_SIGN = np.tril((COCYCLE[np.ix_(FOLD, FOLD)] - COCYCLE) % 2, -1)


def fold(root):
    return tuple(root[i] for i in FOLD)


def sign(form, x, y):
    return 1 - 2 * int((np.asarray(x) @ form @ np.asarray(y)) % 2)


@cache
def long_root(root, t):
    """E6 root matrix, also an F4 long root when it is fixed by the fold."""
    ad = np.zeros_like(IDENTITY)
    for i, a in enumerate(SIMPLE):
        ad[ROOT_INDEX[root], i] = -pairing(a, root)
    for b, j in ROOT_INDEX.items():
        s = plus(root, b)
        if s == ZERO:
            ad[:6, j] = scale(-1, root)
        elif s in ROOT_INDEX:
            ad[ROOT_INDEX[s], j] = sign(COCYCLE, root, b)
    assert not np.any((ad @ ad @ ad) % 3)
    return (IDENTITY + t * ad + 2 * t * t * (ad @ ad)) % 3


def multiply(*matrices):
    value = IDENTITY
    for matrix in matrices:
        value = value @ matrix % 3
    return value


def power(matrix, n):
    value = IDENTITY
    while n:
        if n & 1:
            value = value @ matrix % 3
        matrix = matrix @ matrix % 3
        n //= 2
    return value


def equal(a, b):
    return np.array_equal(a, b)


def commutator(a, b):
    """Return a b a^{-1} b^{-1}; both inputs must have exact order three."""
    assert exact_order(a, 3) and exact_order(b, 3)
    return multiply(a, b, power(a, 2), power(b, 2))


def exact_order(matrix, n):
    step = IDENTITY
    for k in range(1, n + 1):
        step = step @ matrix % 3
        if equal(step, IDENTITY):
            return k == n
    return False


fixed = {r for r in roots if r == fold(r)}
paired = {plus(r, fold(r)): r for r in sorted(roots) if r != fold(r)}
assert len(fixed) == len(paired) == 24
assert all(sign(FOLD_SIGN, r, r) == 1 for r in fixed)
assert all(pairing(r, fold(r)) == 0 for r in paired.values())


def short_root(twice_root, t):
    r = paired[twice_root]
    return multiply(long_root(r, t), long_root(fold(r), sign(FOLD_SIGN, r, r) * t))
