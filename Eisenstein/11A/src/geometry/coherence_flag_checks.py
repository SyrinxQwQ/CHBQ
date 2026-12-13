#!/usr/bin/env python3
"""Exact normal flags and exhaustive three-transposition types for descent."""

from pathlib import Path
from itertools import combinations, permutations
from collections import Counter
import json, sys, time
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lattice"))
import lattice_exact as ar
from baby_4l1_q222_lattice import old_model


def compose(p, q):
    return tuple(p[q[i]] for i in range(len(p)))


def transposition(n, a, b):
    p = list(range(n))
    p[a], p[b] = p[b], p[a]
    return tuple(p)


def main():
    started = time.time()
    g, nn, labels, y, *_ = old_model()
    rr = {s: y[:, i] for i, s in enumerate(labels)}
    flags = []
    for name, ordinary, kind in [
        ("orthogonal_four", ["f1", "d1", "d2", "d3"], "6L1"),
        ("isolated_plus_A3", ["f1", "e1", "d1", "d2"], "L3+3L1"),
        ("mixed_prototype", ["f1", "d2", "c2"], "3L1+L2"),
    ]:
        c = np.stack([*nn, *[rr[s] for s in ordinary]], axis=1)
        sm = smith_normal_form(ar.ez(c), domain=sp.ZZ)
        ds = [abs(int(sm[i, i])) for i in range(2 * c.shape[1])]
        assert ds == [1] * (2 * c.shape[1])
        gram = ar.gram(c, g)
        assert ar.real_gram(gram).is_positive_definite
        flags.append(
            {
                "name": name,
                "ordinary_roots": ordinary,
                "fixed_roots": ["nu2", "nu3"],
                "type": kind,
                "ambient_columns": ar.arr(c),
                "Hermitian_Gram": ar.arr(gram),
                "real_Smith": ds,
            }
        )
    centralizers = []
    for n in range(2, 6):
        for a in range(min(2, n // 2) + 1):
            chosen = [transposition(n, 2 * i, 2 * i + 1) for i in range(a)]
            actual = [
                p
                for p in permutations(range(n))
                if all(compose(p, t) == compose(t, p) for t in chosen)
            ]
            expected = 2**a * int(sp.factorial(n - 2 * a))
            assert len(actual) == expected
            ordinary = [
                (u, v)
                for u, v in combinations(range(n), 2)
                if transposition(n, u, v) in actual
                and (u, v) not in [(2 * i, 2 * i + 1) for i in range(a)]
            ]
            assert ordinary == list(combinations(range(2 * a, n), 2))
            centralizers.append(
                {
                    "ambient_symmetric_degree": n,
                    "ordered_selected_transpositions": a,
                    "centralizer_order": expected,
                    "ordinary_reflections": ordinary,
                    "formula": "C2^a x S_(n-2a)",
                }
            )
    # Any three distinct reflection labels involve at most six letters.
    counts = Counter()
    examples = {}
    for edges in combinations(list(combinations(range(6), 2)), 3):
        vertices = set(sum((list(e) for e in edges), []))
        components = []
        while vertices:
            seen = {next(iter(vertices))}
            todo = list(seen)
            while todo:
                v = todo.pop()
                for x, z in edges:
                    if v in (x, z):
                        w = z if v == x else x
                        if w not in seen:
                            seen.add(w)
                            todo.append(w)
            vertices -= seen
            ee = [e for e in edges if set(e) <= seen]
            components.append((len(seen), len(ee), seen, ee))
        ce = sorted(x[1] for x in components)
        if ce == [1, 1, 1]:
            typ = "independent_orthogonal"
        elif ce == [1, 2]:
            typ = "isolated_plus_S3"
        elif ce == [3]:
            v, e, vs, es = components[0]
            if v == 3:
                typ = "same_S3_three_branches"
            else:
                assert v == 4
                deg = sorted(sum(w in ed for ed in es) for w in vs)
                assert deg in ([1, 1, 2, 2], [1, 1, 1, 3])
                typ = "S4_chain" if deg == [1, 1, 2, 2] else "S4_star"
        else:
            raise AssertionError(ce)
        counts[typ] += 1
        examples.setdefault(typ, edges)
    assert sum(counts.values()) == 455
    out = {
        "verified": True,
        "actual_primitive_flags": flags,
        "completed_ordered_centralizers": centralizers,
        "all_three_distinct_transposition_types": dict(counts),
        "examples": examples,
        "scope": "Exact ambient primitive flags and finite local branch classification. Actual global path calibration and cover coherence are proved in the corresponding section of the paper.",
        "seconds": time.time() - started,
    }
    (HERE / "coherence_flag_checks.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        "PASS primitive6L1, primitiveL3+3L1 and primitive mixed flag; all455 triple reflection configurations classified."
    )
    print("seconds", out["seconds"])


if __name__ == "__main__":
    main()
