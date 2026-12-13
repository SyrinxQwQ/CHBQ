"""Recover possible three node axes from two square matrices in the Lie algebra."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from f4_hsquare_intertwiner import kernel, use_native_kernel
from f4_module import EYE, long, ns, rank, short
from f4_root_tuples import neg, symplectic_levi


def Lie_basis():
    root_vectors = []
    for roots, factory in ((ns["fixed"], long), (ns["paired"], short)):
        for r in sorted(roots):
            root_vectors.append(2 * (factory(r, 1) - factory(r, 2)) % 3)
    _, lam, _, _, _ = symplectic_levi()
    for r in lam:
        n = long(r) - EYE
        m = long(neg(r)) - EYE
        root_vectors.append((n @ m - m @ n) % 3)
    basis = np.array(root_vectors)
    assert basis.shape == (52, 26, 26) and rank(basis.reshape(52, 676)) == 52
    return basis


def log(g):
    n = (g - EYE) % 3
    return (n + n @ n) % 3


def is_root_log(n):
    return not np.any(n @ n % 3) and rank(n) == 6


def node_axes(T, Z, basis, max_dimension):
    U, V = log(T), log(Z @ T @ Z % 3)
    equations = [
        basis @ U - U @ basis,
        basis @ V - V @ basis,
        basis @ Z - Z @ basis,
        U @ basis,
        V @ basis,
    ]
    targets = np.concatenate(
        (np.zeros(3 * 676, dtype=np.int64), (2 * U @ U).ravel(), (2 * V @ V).ravel())
    )
    system = np.column_stack(
        (np.concatenate(equations, axis=1).reshape(len(basis), -1).T, -targets)
    )
    frame = kernel(system)
    valid = np.flatnonzero(frame[-1])
    if not len(valid):
        return [], -1
    i = valid[0]
    base = frame[:, i] * frame[-1, i] % 3
    ix = [j for j in range(frame.shape[1]) if j != i]
    directions = (frame[:, ix] - base[:, None] * frame[-1, ix]) % 3
    if directions.shape[1] > max_dimension:
        return None, directions.shape[1]
    options = []
    # X=log(delta3^-1), U-X=log(delta1^-1), V-X=log(delta2^-1)
    for co in product(range(3), repeat=directions.shape[1]):
        coordinates = (base + directions @ co) % 3
        X = np.einsum("i,ijk->jk", coordinates[:-1], basis) % 3
        if all(is_root_log(x) for x in (X, (U - X) % 3, (V - X) % 3)):
            options.append(X)
    return options, directions.shape[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("orbits", type=Path)
    p.add_argument("squares", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int)
    p.add_argument("--max-dimension", type=int, default=8)
    p.add_argument("--native-kernel", type=Path)
    args = p.parse_args()
    if args.native_kernel:
        use_native_kernel(args.native_kernel)
    groups = np.load(args.orbits)["tuples"].astype(np.int64)
    squares = np.load(args.squares)
    indices = squares["indices"]
    all_squares = squares["T"].astype(np.int64)
    basis = Lie_basis()
    result = []
    stats = Counter()
    unknown = []
    end = len(indices) if args.end is None else min(len(indices), args.end)
    for i in range(args.start, end):
        if i % 100 == 0:
            print("Node-axis system", i, dict(stats), flush=True)
        opts, d = node_axes(all_squares[i], groups[indices[i], 3], basis, args.max_dimension)
        stats[d] += 1
        if opts is None:
            unknown.append(i)
        else:
            result.extend((i, x) for x in opts)
    print(
        "Affine dimensions",
        dict(stats),
        "options",
        len(result),
        "unresolved",
        len(unknown),
        flush=True,
    )
    np.savez_compressed(
        args.output,
        squares=np.array([i for i, x in result]),
        X=np.array([x for i, x in result], dtype=np.uint8).reshape(-1, 26, 26),
        unresolved=np.array(unknown),
    )


if __name__ == "__main__":
    main()
