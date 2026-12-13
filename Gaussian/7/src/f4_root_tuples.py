"""Enumerate the first four long-root images via the 14-space of a parabolic."""

import argparse
from collections import Counter, deque
from itertools import combinations
from pathlib import Path
import subprocess

import numpy as np

from f4_module import EYE, long, short, multiply, ns, power, rank


def neg(r):
    return ns["scale"](-1, r)


def symplectic_levi():
    lam = [(0, 0, 0, 0, 0, 1), (0, 1, 2, 1, 0, 1), (1, 1, 2, 1, 1, 1), (1, 2, 2, 2, 1, 1)]
    grade = ns["pairing"]
    theta = lam[0]
    sp_simple_short = [ns["plus"](lam[i], neg(lam[i + 1])) for i in (1, 2)]
    levi = [short(*x) for t in sp_simple_short for x in ((t, 1), (neg(t), 1))]
    levi.extend([long(lam[3]), long(neg(lam[3]))])
    grade1 = [(r, long) for r in sorted(ns["fixed"]) if grade(r, theta) == 1]
    grade1.extend((r, short) for r in sorted(ns["paired"]) if grade(r, theta) == 2)
    assert len(grade1) == 14
    graded_basis = [2 * (factory(r, 1) - factory(r, 2)) % 3 for r, factory in grade1]
    center = (long(theta) - EYE) % 3
    assert rank(np.stack(graded_basis).reshape(14, -1)) == 14
    return theta, lam, levi, graded_basis, center


def modular_inverse(matrix):
    n = len(matrix)
    rows = np.column_stack((matrix, np.eye(n, dtype=np.int64))) % 3
    for i in range(n):
        j = np.flatnonzero(rows[i:, i])[0] + i
        rows[[i, j]] = rows[[j, i]]
        rows[i] = rows[i] * rows[i, i] % 3
        co = rows[:, i].copy()
        co[i] = 0
        rows = (rows - co[:, None] * rows[i]) % 3
    return rows[:, n:]


def span_coordinates(basis):
    B = np.stack(basis).reshape(len(basis), -1).T
    selected = []
    for i, v in enumerate(B):
        if rank(B[selected + [i]]) > len(selected):
            selected.append(i)
        if len(selected) == len(basis):
            break
    inverse = modular_inverse(B[selected])

    def coords(v):
        result = inverse @ v.reshape(-1)[selected] % 3
        assert np.array_equal(B @ result % 3, v.reshape(-1))
        return result

    return coords


def commute(a, b):
    return np.array_equal(a @ b % 3, b @ a % 3)


def braid(a, b):
    return np.array_equal(a @ b @ a % 3, b @ a @ b % 3)


def orbit_of_two_signs(a, levi):
    result = {}
    todo = deque()
    for mat in (a, power(a, 2)):
        result[mat.astype(np.uint8).tobytes()] = mat
        todo.append(mat)
    inverses = [power(g, 2) for g in levi]
    while todo:
        mat = todo.popleft()
        for f, fi in zip(levi, inverses):
            p = f @ mat @ fi % 3
            key = p.astype(np.uint8).tobytes()
            if key not in result:
                result[key] = p
                todo.append(p)
    return list(result.values())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--orbit-bin", type=Path, required=True)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    theta, lam, levi, basis, cent = symplectic_levi()
    d = long(theta)
    chosen = [long(neg(theta), t) for t in (1, 2)]
    (c,) = [x for x in chosen if braid(d, x)]
    assert not commute(d, c)
    coords = span_coordinates(basis)
    matrices = []
    for g in levi:
        assert commute(g, d) and commute(g, c)
        inv = power(g, 2)
        matrices.append(np.stack([coords(g @ x @ inv % 3) for x in basis], axis=1))
    data = "6\n" + "\n".join(" ".join(map(str, M.reshape(-1))) for M in matrices) + "\n"
    output = subprocess.run(
        [str(args.orbit_bin)], input=data, text=True, check=True, capture_output=True
    ).stdout
    orbits = [tuple(map(int, line.split())) for line in output.splitlines()]
    print("Sp6 on W14 orbits", orbits, flush=True)
    assert sum(b for _, b in orbits) == 3**14
    refs = orbit_of_two_signs(long(lam[1]), levi)
    print("Levi long-root elements", len(refs), flush=True)
    assert len(refs) == 728
    surviving = []
    basis = np.stack(basis)
    stats = Counter()
    # U_D is Heisenberg. On the 26-space its logarithms are exactly
    # the matrices in this 15-dimensional positive grading.
    for index, size in orbits:
        w = np.array([index // 3**j % 3 for j in range(14)])
        n0 = np.einsum("i,ijk->jk", w, basis) % 3
        for t in range(3):
            n = (n0 + t * cent) % 3
            quadratic = n @ n % 3
            assert not np.any(quadratic @ n % 3)
            u = (EYE + n + 2 * quadratic) % 3
            ui = (EYE - n + 2 * quadratic) % 3
            assert commute(u, d)
            a = u @ c @ ui % 3
            assert braid(d, a)
            if not commute(d, a @ c @ power(a, 2) % 3):
                continue
            ac_type = (
                commute(a, c),
                braid(a, c),
                next(n for n in range(1, 25) if np.array_equal(power(a @ c % 3, n), EYE)),
            )
            pot = []
            for b in refs:
                if not braid(a, b):
                    continue
                assert not commute(a, b)
                pot.append(b)
            rows = (index, t, size, ac_type, len(pot))
            print("Orbit survivors", rows, flush=True)
            for b in pot:
                surviving.append((a, b, c, d))
                stats[ac_type] += 1
    print("Four-root tuples", len(surviving), stats, flush=True)
    if args.output is not None:
        np.savez_compressed(args.output, tuples=np.array(surviving, dtype=np.uint8))


if __name__ == "__main__":
    main()
