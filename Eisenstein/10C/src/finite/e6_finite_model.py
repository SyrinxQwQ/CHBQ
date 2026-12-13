#!/usr/bin/env python3
"""Exact characteristic-two minuscule E6 and graph-Frobenius fixed data.

The 27 weights are generated as a Weyl orbit of fundamental weight omega_1.
All arithmetic is NumPy integer arithmetic over F4. This module performs no
network requests and changes no existing certificates.
"""

from functools import cache
from itertools import combinations
from pathlib import Path
import json
import numpy as np

MUL = np.array([[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]], dtype=np.uint8)
BAR = np.array([0, 1, 3, 2], dtype=np.uint8)
FORM = 2 * np.eye(6, dtype=np.int64)
for i, j in [(0, 1), (1, 2), (2, 3), (3, 4), (2, 5)]:
    FORM[i, j] = FORM[j, i] = -1
FOLD = (4, 3, 2, 1, 0, 5)
SIMPLE = [tuple(x) for x in np.eye(6, dtype=np.int64)]


def mm(a, b):
    a0, a1 = a & 1, a >> 1
    b0, b1 = b & 1, b >> 1
    c0 = a0 @ b0
    c1 = a1 @ b1
    cs = (a0 ^ a1) @ (b0 ^ b1)
    return ((c0 ^ c1) & 1) | (((cs ^ c0) & 1) << 1)


def power(a, n):
    out = np.eye(len(a), dtype=np.uint8)
    while n:
        if n & 1:
            out = mm(out, a)
        a = mm(a, a)
        n >>= 1
    return out


def inverse(a):
    n = len(a)
    a = np.column_stack([a, np.eye(n, dtype=np.uint8)])
    for j in range(n):
        nz = np.flatnonzero(a[j:, j])
        assert len(nz)
        k = j + int(nz[0])
        a[[j, k]] = a[[k, j]]
        a[j] = MUL[BAR[a[j, j]], a[j]]
        co = a[:, j].copy()
        co[j] = 0
        a ^= MUL[co[:, None], a[j]]
    assert np.array_equal(a[:, :n], np.eye(n, dtype=np.uint8))
    return a[:, n:]


def rank(a):
    a = a.copy()
    n = 0
    for j in range(a.shape[1]):
        nz = np.flatnonzero(a[n:, j])
        if not len(nz):
            continue
        k = n + int(nz[0])
        a[[n, k]] = a[[k, n]]
        a[n] = MUL[BAR[a[n, j]], a[n]]
        a[n + 1 :] ^= MUL[a[n + 1 :, j, None], a[n]]
        n += 1
        if n == len(a):
            break
    return n


def kernel2(a):
    a = a.copy() & 1
    piv = []
    for j in range(a.shape[1]):
        nz = np.flatnonzero(a[len(piv) :, j])
        if not len(nz):
            continue
        k = len(piv) + int(nz[0])
        a[[k, len(piv)]] = a[[len(piv), k]]
        other = np.flatnonzero(a[:, j])
        other = other[other != len(piv)]
        a[other] ^= a[len(piv)]
        piv.append(j)
        if len(piv) == len(a):
            break
    free = [i for i in range(a.shape[1]) if i not in piv]
    ans = np.zeros((a.shape[1], len(free)), dtype=np.uint8)
    ans[free, np.arange(len(free))] = 1
    for k, j in enumerate(piv):
        ans[j] = a[k, free]
    assert not np.any((a @ ans) & 1)
    return ans


def binary_equations(a):
    """Vectors along axis zero become columns over F2."""
    x = a.reshape(len(a), -1).T
    return np.vstack([x & 1, x >> 1])


def pivots2(a):
    a = a.copy() & 1
    piv = []
    for j in range(a.shape[1]):
        nz = np.flatnonzero(a[len(piv) :, j])
        if not len(nz):
            continue
        k = len(piv) + int(nz[0])
        a[[k, len(piv)]] = a[[len(piv), k]]
        other = np.flatnonzero(a[:, j])
        other = other[other != len(piv)]
        a[other] ^= a[len(piv)]
        piv.append(j)
        if len(piv) == len(a):
            break
    return piv


def scalar(a):
    s = int(a[0, 0])
    return s if np.array_equal(a, MUL[s, np.eye(len(a), dtype=np.uint8)]) else None


def exact_order(a, bound=None):
    if bound is None:
        bound = 3 * 76532479683774853939200
    assert np.array_equal(power(a, bound), np.eye(len(a), dtype=np.uint8))
    for p in [2, 3, 5, 7, 11, 13, 17, 19]:
        while bound % p == 0 and np.array_equal(
            power(a, bound // p), np.eye(len(a), dtype=np.uint8)
        ):
            bound //= p
    return bound


roots = set(SIMPLE)
while True:
    more = roots | {
        tuple(np.array(r) - (np.array(r) @ FORM[:, i]) * np.eye(6, dtype=np.int64)[i])
        for r in roots
        for i in range(6)
    }
    if more == roots:
        break
    roots = more
ROOTS = sorted(roots)
assert len(ROOTS) == 72
weights = {(1, 0, 0, 0, 0, 0)}
while True:
    more = weights | {tuple(np.array(w) - w[i] * FORM[:, i]) for w in weights for i in range(6)}
    if more == weights:
        break
    weights = more
WEIGHTS = sorted(weights)
WI = {w: i for i, w in enumerate(WEIGHTS)}
assert len(WEIGHTS) == 27
I = np.eye(27, dtype=np.uint8)


def fold(r):
    return tuple(r[i] for i in FOLD)


def neg(r):
    return tuple(-x for x in r)


@cache
def root_operator(r):
    out = np.zeros((27, 27), dtype=np.uint8)
    alpha = FORM @ r
    for j, w in enumerate(WEIGHTS):
        p = int(np.array(w) @ r)
        assert p in [-1, 0, 1]
        if p == -1:
            out[WI[tuple(np.array(w) + alpha)], j] = 1
    assert not np.any(mm(out, out))
    assert rank(out) == 6
    return out


@cache
def root_element(r, t=1):
    return I ^ MUL[t, root_operator(r)]


@cache
def twisted_root(r, t=1):
    if fold(r) == r:
        assert t in [0, 1]
        return root_element(r, t)
    assert int(np.array(r) @ FORM @ fold(r)) == 0
    return mm(root_element(r, t), root_element(fold(r), int(BAR[t])))


H = np.zeros((27, 27), dtype=np.uint8)
for i, w in enumerate(WEIGHTS):
    H[i, WI[tuple(-w[j] for j in FOLD)]] = 1
assert np.array_equal(H, H.T)
CUBIC = [
    (i, j, k)
    for i, j, k in combinations(range(27), 3)
    if all(WEIGHTS[i][s] + WEIGHTS[j][s] + WEIGHTS[k][s] == 0 for s in range(6))
]
assert len(CUBIC) == 45


def preserves_cubic(g):
    total = np.zeros((27, 27, 27), dtype=np.uint8)
    for i, j, k in CUBIC:
        total ^= MUL[MUL[g[i, :, None, None], g[j, None, :, None]], g[k, None, None, :]]
    goal = set(CUBIC)
    for i in range(27):
        if total[i, i, i]:
            return False
        for j in range(i + 1, 27):
            if total[i, i, j] ^ total[i, j, i] ^ total[j, i, i]:
                return False
            if total[i, j, j] ^ total[j, i, j] ^ total[j, j, i]:
                return False
            for k in range(j + 1, 27):
                v = (
                    total[i, j, k]
                    ^ total[i, k, j]
                    ^ total[j, i, k]
                    ^ total[j, k, i]
                    ^ total[k, i, j]
                    ^ total[k, j, i]
                )
                if v != int((i, j, k) in goal):
                    return False
    return True


def preserves_H(g):
    return np.array_equal(mm(mm(BAR[g].T, H), g), H)


LIE = []
LIE_TAGS = []
for i, j in enumerate(FOLD):
    hi = np.diag([w[i] % 2 for w in WEIGHTS]).astype(np.uint8)
    if i == j:
        LIE.append(hi)
        LIE_TAGS.append(["h", i, 1])
    elif i < j:
        hj = np.diag([w[j] % 2 for w in WEIGHTS]).astype(np.uint8)
        LIE.extend([hi ^ hj, MUL[2, hi] ^ MUL[3, hj]])
        LIE_TAGS.extend([["hpair", i, j, 1], ["hpair", i, j, 2]])
for r in ROOTS:
    s = fold(r)
    if r == s:
        LIE.append(root_operator(r))
        LIE_TAGS.append(["root", r, 1])
    elif r < s:
        x, y = root_operator(r), root_operator(s)
        LIE.extend([x ^ y, MUL[2, x] ^ MUL[3, y]])
        LIE_TAGS.extend([["rootpair", r, s, 1], ["rootpair", r, s, 2]])
LIE = np.array(LIE, dtype=np.uint8)
assert len(LIE) == 78
assert kernel2(binary_equations(LIE)).shape == (78, 0)
LIE_BINARY = binary_equations(LIE)
LIE_PIVOTS = pivots2(LIE_BINARY.T)
LIE_COORDINATES = inverse(LIE_BINARY[LIE_PIVOTS])


def adjoint(g):
    gi = inverse(g)
    image = np.array([mm(mm(g, x), gi) for x in LIE])
    image_binary = binary_equations(image)
    out = (LIE_COORDINATES @ image_binary[LIE_PIVOTS]) & 1
    assert np.array_equal((LIE_BINARY @ out) & 1, image_binary)
    return out


def main():
    gens = []
    tags = []
    for i in [0, 1, 2, 5]:
        r = SIMPLE[i]
        for sgn in [1, -1]:
            rr = tuple(sgn * x for x in r)
            for t in [1] if fold(rr) == rr else [1, 2]:
                g = twisted_root(rr, t)
                assert np.array_equal(mm(g, g), I)
                assert preserves_H(g)
                assert preserves_cubic(g)
                gens.append(g)
                tags.append([rr, t])
    # Chevalley Lie brackets in characteristic two, all 72 root pairs.
    checks = 0
    for r in ROOTS:
        x = root_operator(r)
        for s in ROOTS:
            y = root_operator(s)
            bracket = mm(x, y) ^ mm(y, x)
            sm = tuple(a + b for a, b in zip(r, s))
            if sm in roots:
                expected = root_operator(sm)
            elif sm == (0,) * 6:
                expected = np.diag([int(np.array(w) @ r) % 2 for w in WEIGHTS]).astype(np.uint8)
            else:
                expected = np.zeros_like(I)
            assert np.array_equal(bracket, expected), (r, s)
            checks += 1
    out = Path(__file__).with_suffix(".npz")
    np.savez_compressed(
        out,
        weights=np.array(WEIGHTS),
        roots=np.array(ROOTS),
        H=H,
        cubic=np.array(CUBIC),
        lie=LIE,
        generators=np.array(gens),
    )
    print("27 minuscule weights; 72 root operators of square zero and rank 6.", flush=True)
    print("All", checks, "Chevalley root brackets verified.", flush=True)
    print("Graph-Frobenius fixed Lie space: exact F2 dimension 78.", flush=True)
    print(
        len(gens),
        "twisted fundamental root generators: involutions, Hermitian and cubic invariance verified.",
        flush=True,
    )
    print("Generator ranks:", [rank(g ^ I) for g in gens], flush=True)
    print("Wrote", out, flush=True)
    out.with_suffix(".json").write_text(
        json.dumps(
            {
                "scope": "Explicit finite root model; no geometric quotient assertion",
                "generator_tags": tags,
                "lie_tags": LIE_TAGS,
                "Chevalley_pair_checks": checks,
                "weights": WEIGHTS,
                "cubic_monomials": CUBIC,
            },
            indent=2,
            default=int,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
