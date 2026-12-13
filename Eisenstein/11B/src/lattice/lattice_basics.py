#!/usr/bin/env python3
"""Exact lattice, discriminant, and nearest intrinsic mirrors for the Fi22 slice.

The nearest-mirror exhaustion is bound to the already complete T_+ pool from
the v5 archive. All filtering, coordinates and discriminant classes are
recomputed here. This does not claim orbifold meridian generation.
"""

from pathlib import Path
from itertools import product
from collections import Counter
import json
import time
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form

D = Path(__file__).resolve().parent
ROOT = D.parents[1]
V5 = ROOT / "ten_c"
OLD = ROOT / "ten_c"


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


def mm(a, b):
    return mul(a[:, :, None, :], b[None, :, :, :]).sum(axis=1)


def hp(a, b, H):
    return mul(mul(bar(a[:, None, :]), H).sum(axis=0), b).sum(axis=0)


def e_to_z(A):
    rows, cols = A.shape[:2]
    out = sp.zeros(2 * rows, 2 * cols)
    for i in range(rows):
        for j in range(cols):
            a, b = map(int, A[i, j])
            out[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = sp.Matrix([[a, -b], [b, a - b]])
    return out


def real_gram(H):
    n = len(H)
    out = sp.zeros(2 * n)
    for i in range(n):
        for j in range(n):
            a, b = map(int, H[i, j])
            block = sp.Matrix([[2 * a - b, -a - b], [-a + 2 * b, 2 * a - b]]) / 3
            assert all(x.q == 1 for x in block)
            out[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = block
    assert out == out.T and all(out[i, i] % 2 == 0 for i in range(2 * n))
    return out


def chain(n):
    H = np.zeros((n, n, 2), dtype=np.int64)
    for i in range(n):
        H[i, i] = [3, 0]
    for i in range(n - 1):
        H[i, i + 1] = [-1, -2]
        H[i + 1, i] = [1, 2]
    return H


def sqrt3_sign(a, b):
    a, b = int(a), int(b)
    if not b:
        return (a > 0) - (a < 0)
    if not a:
        return (b > 0) - (b < 0)
    if a * b > 0:
        return (a > 0) - (a < 0)
    value = a * a - 3 * b * b
    return ((value > 0) - (value < 0)) * ((a > 0) - (a < 0))


def frac_key(v):
    return tuple(x - sp.floor(x) for x in v)


def source(relative):
    p = V5 / relative
    return p if p.exists() else OLD / relative
