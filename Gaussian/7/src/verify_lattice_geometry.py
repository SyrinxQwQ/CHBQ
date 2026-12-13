"""Exact lattice bounds for octagon paths and the finite Fano marking action."""

import argparse
import json
from pathlib import Path
import numpy as np


def sign_quadratic(a, b):
    """Sign of a+b*sqrt(2), for integer a,b."""
    if not b:
        return (a > 0) - (a < 0)
    if not a:
        return (b > 0) - (b < 0)
    if (a > 0) == (b > 0):
        return 1 if a > 0 else -1
    cmp = (a * a > 2 * b * b) - (a * a < 2 * b * b)
    return cmp if a > 0 else -cmp


def small_vectors(dim, budget):
    stack = [((), budget)]
    while stack:
        prefix, remaining = stack.pop()
        if len(prefix) == dim:
            if any(prefix):
                yield prefix
            continue
        bound = int(remaining**0.5)
        for x in range(-bound, bound + 1):
            stack.append((prefix + (x,), remaining - x * x))


def octagon_bound():
    count = 0
    isotropic = 0
    roots = 0
    for v in small_vectors(12, 9):
        count += 1
        re = v[::2]
        im = v[1::2]
        norm = sum(x * x for x in v)
        for j in range(5):
            u = re[j] * re[j + 1] + im[j] * im[j + 1]
            w = re[j] * im[j + 1] - im[j] * re[j + 1]
            norm -= u + (-1 if j % 2 == 0 else 1) * w
        if norm not in (0, 1):
            continue
        ar = sum(re[::2])
        ai = sum(im[::2])
        br = sum(re[1::2])
        bi = sum(im[1::2])
        S = ar * ar + ai * ai + br * br + bi * bi
        T = br * ar + bi * ai - bi * ar + br * ai
        if norm == 0:
            # a=(3 sqrt(2)-2); compare a^2(S+sqrt(2)T) <= (36/5)^2.
            isotropic += sign_quadratic(25 * (22 * S - 24 * T) - 1296, 25 * (22 * T - 12 * S)) <= 0
        else:
            roots += sign_quadratic(S - 1, T) <= 0
    assert (count, isotropic, roots) == (959800, 0, 32), (count, isotropic, roots)
    return {
        "integer_vectors": count,
        "short_isotropic_vectors": isotropic,
        "nearest_root_vectors": roots,
    }


def fano_action():
    def dot(a, b):
        return (a & b).bit_count() % 2

    def q(v):
        y = v & 15
        z = v >> 4
        return ((y & 1) + (z & 1) + dot(y, z)) % 2

    def B(v, w):
        return q(v ^ w) ^ q(v) ^ q(w)

    roots = [1 + 2 * p for p in range(1, 8)] + [(1 + 2 * p) << 4 for p in range(1, 8)]
    assert all(q(r) for r in roots)

    def trans(v, r):
        return v ^ r if B(v, r) else v

    nonsingular = {v for v in range(1, 256) if q(v)}
    points = {v for v in range(1, 256) if not q(v)}
    planes = {tuple(sorted((v, w, v ^ w))) for v in points for w in points if v < w and not B(v, w)}

    def orbit(seed, action):
        queue = [seed]
        seen = {seed}
        for x in queue:
            for r in roots:
                y = action(x, r)
                if y not in seen:
                    seen.add(y)
                    queue.append(y)
        return seen

    assert len(nonsingular) == 136 and len(planes) == 1071
    assert orbit(min(nonsingular), trans) == nonsingular
    assert orbit(min(planes), lambda p, r: tuple(sorted(trans(v, r) for v in p))) == planes
    return {"nonsingular_vectors": 136, "singular_planes": 1071, "both_actions_transitive": True}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--finite-only", action="store_true")
    args = p.parse_args()
    report = {"fano_markings": fano_action()}
    if not args.finite_only:
        report["octagon_path_bound"] = octagon_bound()
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
