"""The faithful 26-dimensional F4(3) module from the E6 diagram involution."""

from functools import cache
from pathlib import Path

import numpy as np


import chevalley_model

ns = vars(chevalley_model)
EYE = np.eye(26, dtype=np.int64)
PIVOTS = []
COLUMNS = []
for i, j in enumerate(ns["FOLD"]):
    if i < j:
        v = np.zeros(78, dtype=np.int64)
        v[i], v[j] = 1, 2
        COLUMNS.append(v)
        PIVOTS.append(i)
for root, i in ns["ROOT_INDEX"].items():
    folded = ns["fold"](root)
    j = ns["ROOT_INDEX"][folded]
    if i < j:
        v = np.zeros(78, dtype=np.int64)
        v[i], v[j] = 1, -ns["sign"](ns["FOLD_SIGN"], root, root) % 3
        COLUMNS.append(v)
        PIVOTS.append(i)
BASIS = np.stack(COLUMNS, axis=1)
assert BASIS.shape == (78, 26)


def restrict(matrix):
    image = matrix @ BASIS % 3
    sub = image[PIVOTS]
    assert np.array_equal(BASIS @ sub % 3, image)
    return sub


@cache
def long(root, t=1):
    return restrict(ns["long_root"](root, t))


@cache
def short(twice_root, t=1):
    return restrict(ns["short_root"](twice_root, t))


def multiply(*matrices):
    result = EYE
    for matrix in matrices:
        result = (result @ matrix) % 3
    return result


def power(matrix, n):
    result = EYE
    while n:
        if n % 2:
            result = (result @ matrix) % 3
        matrix = (matrix @ matrix) % 3
        n //= 2
    return result


def rank(matrix):
    work = matrix.copy() % 3
    n = 0
    for j in range(work.shape[1]):
        idx = np.flatnonzero(work[n:, j])
        if len(idx) == 0:
            continue
        i = n + idx[0]
        work[[n, i]] = work[[i, n]]
        work[n] = work[n] * work[n, j] % 3
        work[n + 1 :] = (work[n + 1 :] - work[n + 1 :, j, None] * work[n]) % 3
        n += 1
        if n == work.shape[0]:
            break
    return n


def check():
    flavors = [(ns["fixed"], long), (ns["paired"], short)]
    for roots, factory in flavors:
        observed = set()
        for root in sorted(roots):
            for t in (1, 2):
                a = factory(root, t)
                assert np.array_equal(power(a, 3), EYE)
                assert not np.array_equal(a, EYE)
                n = (a - EYE) % 3
                observed.add((rank(n), rank(n @ n % 3)))
        print(
            factory.__name__,
            len(roots),
            "root directions, ranks (N,N^2)",
            sorted(observed),
            flush=True,
        )
    # Model data can be sent directly to an integer SAT/algebra calculation.
    print("Faithful anti-invariant module dimension", BASIS.shape[1], flush=True)


if __name__ == "__main__":
    check()
