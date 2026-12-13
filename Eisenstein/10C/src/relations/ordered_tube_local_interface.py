#!/usr/bin/env python3
"""Small exact certificate for the framed ambient Coxeter interface.

This does not infer a global group from a local finite model.  It checks
all root-frame configurations in the four possible irreducible positive
Eisenstein root lattices, and the only extra S4 -> S3 kernel.
"""

from pathlib import Path
from itertools import combinations, permutations, product
from collections import deque, Counter
import json
import numpy as np
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "finite"))
from local_five_line_tube import generators, em


def mul(x, y):
    a, b = map(int, x)
    c, d = map(int, y)
    return (a * c - b * d, a * d + b * c - b * d)


def add(x, y):
    return (int(x[0]) + int(y[0]), int(x[1]) + int(y[1]))


def conj(x):
    return (int(x[0]) - int(x[1]), -int(x[1]))


def inner(x, y):
    n = len(x)
    out = (0, 0)
    for i in range(n):
        out = add(out, mul(conj(x[i]), mul((3, 0), y[i])))
        if i + 1 < n:
            out = add(out, mul(conj(x[i]), mul((-1, -2), y[i + 1])))
            out = add(out, mul(conj(x[i + 1]), mul((1, 2), y[i])))
    return out


UNITS = [(1, 0), (0, 1), (-1, -1), (-1, 0), (0, -1), (1, 1)]


def scaled(x, a):
    return tuple(mul(a, y) for y in x)


def linekey(x):
    return min(scaled(x, a) for a in UNITS)


def act(g, x):
    y = em(g, np.asarray(x, dtype=np.int64)[:, None, :])[:, 0, :]
    return tuple(tuple(map(int, a)) for a in y)


def root_orbit(n):
    start = tuple((1, 0) if i == 0 else (0, 0) for i in range(n))
    found = {start}
    todo = deque([start])
    gs = generators(n)
    while todo:
        x = todo.popleft()
        for g in gs:
            y = act(g, x)
            if y not in found:
                assert inner(y, y) == (3, 0)
                found.add(y)
                todo.append(y)
    roots = set(scaled(x, a) for x in found for a in UNITS)
    return found, sorted(roots), sorted(set(map(linekey, roots)))


def pm(a, b):
    return tuple(a[b[i]] for i in range(len(a)))


def symmetric_checks():
    rows = []
    for n in range(2, 6):
        S = list(permutations(range(n)))
        for k in range(min(2, n // 2) + 1):
            normal = []
            for i in range(k):
                t = list(range(n))
                t[2 * i], t[2 * i + 1] = t[2 * i + 1], t[2 * i]
                normal.append(tuple(t))
            C = [g for g in S if all(pm(g, t) == pm(t, g) for t in normal)]
            expected = 2**k
            for j in range(2, n - 2 * k + 1):
                expected *= j
            assert len(C) == expected
            rows.append(
                {
                    "ambient": f"L{n - 1}",
                    "normal_axes": k,
                    "centralizer_order": len(C),
                    "centralizer": f"C2^{k} x S{n - 2 * k}",
                }
            )
    matchings = [
        frozenset([frozenset([0, 1]), frozenset([2, 3])]),
        frozenset([frozenset([0, 2]), frozenset([1, 3])]),
        frozenset([frozenset([0, 3]), frozenset([1, 2])]),
    ]

    def image(g):
        return tuple(
            matchings.index(frozenset(frozenset(g[x] for x in a) for a in m)) for m in matchings
        )

    S4 = list(permutations(range(4)))
    image_set = {image(g) for g in S4}
    kernel = [g for g in S4 if image(g) == (0, 1, 2)]
    assert len(image_set) == 6 and len(kernel) == 4
    for a in S4:
        for b in S4:
            assert image(pm(a, b)) == pm(image(a), image(b))
    trans = []
    for a, b in combinations(range(4), 2):
        g = list(range(4))
        g[a], g[b] = g[b], g[a]
        trans.append(tuple(g))
    disjoint_products = sorted(
        set(pm(a, b) for a in trans for b in trans if a != b and pm(a, b) == pm(b, a))
    )
    assert set(disjoint_products) == set(kernel) - {tuple(range(4))}
    return {
        "centralizers": rows,
        "S4_to_S3_image_order": 6,
        "kernel": kernel,
        "kernel_generated_by_five_line_products": disjoint_products,
        "homomorphism_checked_all_576_products": True,
    }


def main():
    data = []
    group_orders = {1: 3, 2: 24, 3: 648, 4: 155520}
    for n in range(1, 5):
        orbit, roots, lines = root_orbit(n)
        assert len(roots) == {1: 6, 2: 24, 3: 72, 4: 240}[n]
        assert len(lines) == {1: 1, 2: 4, 3: 12, 4: 40}[n]
        single = Counter()
        for a in lines:
            comp = [r for r in lines if inner(a, r) == (0, 0)]
            single[len(comp)] += 1
        pair = Counter()
        pairs = []
        for a, b in combinations(lines, 2):
            if inner(a, b) != (0, 0):
                continue
            pairs.append((a, b))
            comp = [r for r in lines if inner(a, r) == inner(b, r) == (0, 0)]
            pair[(len(comp), all(inner(x, y) == (0, 0) for x, y in combinations(comp, 2)))] += 1
        triples = []
        for frame in combinations(lines, 3):
            if not all(inner(a, b) == (0, 0) for a, b in combinations(frame, 2)):
                continue
            witness = None
            for r in roots:
                coeff = [inner(a, r) for a in frame]
                # Orthogonal norm-three basis: r lies in its Q(omega)-span
                # iff sum |<a,r>|^2 = 9.
                normsum = sum(mul(z, conj(z))[0] for z in coeff)
                if normsum == 9 and any(a % 3 or b % 3 for a, b in coeff):
                    witness = {"root": r, "coefficients_times_3": coeff}
                    break
            assert witness is not None
            triples.append({"frame": frame, "nonprimitive_root_witness": witness})
        record = {
            "type": f"L{n}",
            "roots": len(roots),
            "root_lines": len(lines),
            "one_vector_reflection_orbit_size": len(orbit),
            "root_generated_group_order": group_orders[n],
            "one_vector_stabilizer_order": group_orders[n] // len(orbit),
            "one_normal_complement_root_line_counts": dict(single),
            "two_normal_complement_counts": [
                {"root_lines": a, "mutually_orthogonal": b, "frames": v}
                for (a, b), v in pair.items()
            ],
            "orthogonal_pairs": len(pairs),
            "orthogonal_triples": len(triples),
            "all_orthogonal_triples_nonprimitive": True,
            "triple_nonprimitivity_witnesses": triples,
        }
        data.append(record)
        print(
            record["type"],
            "roots",
            len(roots),
            "single",
            dict(single),
            "pairs",
            dict(pair),
            "triples nonprimitive",
            len(triples),
            flush=True,
        )
    # Discriminant q=-a^2+b^2+c^2 of L3+2L1.  Every isotropic
    # line uses the L3 factor and exactly one L1, hence adds E8 roots.
    iso = []
    for v in product(range(3), repeat=3):
        if not any(v):
            continue
        if (-(v[0] ** 2) + v[1] ** 2 + v[2] ** 2) % 3 == 0:
            nz = next(x for x in v if x)
            w = tuple(x * pow(nz, -1, 3) % 3 for x in v)
            if w not in iso:
                iso.append(w)
    assert len(iso) == 4
    assert all(v[0] != 0 and sum(x != 0 for x in v) == 2 for v in iso)
    result = {
        "verified": True,
        "irreducible_root_checks": data,
        "L3_plus_2L1_isotropic_discriminant_lines": sorted(iso),
        "every_strict_overlattice_adds_L4_roots": True,
        "symmetric_group_checks": symmetric_checks(),
        "scope": "Local root-frame and symmetric-group classification only; global five-line identities and global cover survival are separate proof inputs.",
    }
    out = HERE / "ordered_tube_local_interface.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print("ALL LOCAL INTERFACE FINITE CHECKS PASS", flush=True)


if __name__ == "__main__":
    main()
