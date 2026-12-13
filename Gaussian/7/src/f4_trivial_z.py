"""Resolve the Z=1 branch using the long roots in the two-root centralizer."""

import argparse
from collections import deque
from itertools import product
import json
from pathlib import Path

import numpy as np

from f4_four_root_orbits import key, class_matrices
from f4_module import EYE, long, power, rank
from f4_root_tuples import commute, span_coordinates, symplectic_levi


def term(exp_coordinates, basis, cent, central=0):
    n = (np.einsum("i,ijk->jk", exp_coordinates, basis) + central * cent) % 3
    square = n @ n % 3
    return (EYE + n + 2 * square) % 3, (EYE - n + 2 * square) % 3


def w_orbit(seed, generators):
    states = [seed]
    visited = {key(seed)}
    for v in states:
        for g in generators:
            a = g @ v % 3
            k = key(a)
            if k not in visited:
                visited.add(k)
                states.append(a)
    return states


def independent_columns(a):
    cols = []
    for i in range(a.shape[1]):
        if rank(a[:, cols + [i]]) > len(cols):
            cols.append(i)
    return cols


def roots_commuting_with_B_D(B):
    theta, lam, levi, basis, cent = symplectic_levi()
    basis = np.stack(basis)
    coords = span_coordinates(basis)
    invs = [power(g, 2) for g in levi]
    acts = [np.stack([coords(g @ x @ h % 3) for x in basis], axis=1) for g, h in zip(levi, invs)]
    D = long(theta)
    yield (0, D)
    yield (0, power(D, 2))
    Bi = power(B, 2)
    B_action = np.stack([coords(B @ x @ Bi % 3) for x in basis], axis=1)
    seed = np.eye(14, dtype=np.int64)[0]
    grade_one = w_orbit(seed, acts)
    assert len(grade_one) == 2240
    for x in grade_one:
        if np.array_equal(B_action @ x % 3, x):
            for central in range(3):
                yield (1, term(x, basis, cent, central)[0])

    levi_roots, _ = class_matrices([long(lam[1]), long(lam[1], 2)], levi, invs)
    assert len(levi_roots) == 728
    for g in levi_roots:
        if not commute(B, g):
            continue
        gi = power(g, 2)
        g_action = np.stack([coords(g @ x @ gi % 3) for x in basis], axis=1)
        shift = (g_action - np.eye(14, dtype=np.int64)) % 3
        cols = independent_columns(shift)
        assert len(cols) == 5
        residual = (B_action @ shift[:, cols] - shift[:, cols]) % 3
        for c in product(range(3), repeat=len(cols)):
            if np.any(residual @ c % 3):
                continue
            v = np.zeros(14, dtype=np.int64)
            v[cols] = c
            uu, ui = term(v, basis, cent)
            value = uu @ g @ ui % 3
            assert commute(B, value) and commute(D, value)
            yield (2, value)


def evaluate(word, table):
    g = EYE
    for t in word:
        g = g @ table[t] % 3
    return not np.any(g - EYE)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("orbits", type=Path)
    p.add_argument("presentation", type=Path)
    p.add_argument("output", type=Path)
    opt = p.parse_args()
    data = np.load(opt.orbits)
    rels = json.loads(opt.presentation.read_text())["relators"]
    retained = []
    for i in (0, 1):
        found = [
            t.astype(np.int64)
            for t in data["tuples"][data["orbit"] == i]
            if np.array_equal(t[3], EYE)
        ]
        ((A, B, C, Z, D),) = found
        table = {k: m for k, m in zip((3, 4, 5, 6, 7), (A, B, C, Z, D))}
        table.update({-k: power(m, 2) for k, m in table.copy().items()})
        simplified = sorted(
            set(tuple(x for x in w if abs(x) != 6) for w in rels if 8 in w or -8 in w),
            key=lambda w: (len(w), w),
        )
        counters = [0, 0, 0]
        failures = {}
        for branch, H in roots_commuting_with_B_D(B):
            counters[branch] += 1
            table[8], table[-8] = H, power(H, 2)
            for j, w in enumerate(simplified):
                if not evaluate(w, table):
                    failures[j] = failures.get(j, 0) + 1
                    break
            else:
                retained.append((i, H.copy()))
        print(
            "Z=1 case",
            i,
            "tested by types",
            counters,
            "survivors",
            sum(j == i for j, _ in retained),
            flush=True,
        )
        for j, n in sorted(failures.items()):
            print("  eliminated", n, "with", simplified[j], flush=True)
    np.savez_compressed(
        opt.output,
        orbit=np.array([i for i, _ in retained]),
        H=np.array([m for _, m in retained], dtype=np.uint8),
    )


if __name__ == "__main__":
    main()
