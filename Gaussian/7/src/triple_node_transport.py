"""Carry the three disjoint d-node loops to the explicit nine-hole chart."""

import argparse
import json
from math import lcm
from pathlib import Path

import numpy as np
import sympy as sp

from braid_monodromy import artin_action, evaluate_permutation, free_reduce, inverse
from certify_braids import Polynomial, ZERO, braid, point, scale
from marked_presentation import change_matching, matching_pairs, reduce_word, schreier
from shorten_presentation import canonical


def transported_meridians(artin, start, finish):
    row = artin[finish]
    mid = len(row) // 2
    stem = row[:mid]
    assert row == stem + [start + 1] + inverse(stem)

    def remove(words):
        return [
            (abs(x) - (abs(x) > start + 1)) * (1 if x > 0 else -1)
            for x in words
            if abs(x) != start + 1
        ]

    return [
        free_reduce(inverse(remove(stem)) + remove(w) + remove(stem))
        for j, w in enumerate(artin)
        if j != finish
    ]


def reduce_marked(w, base, actions, names, substitutions):
    indices = {(i, j): k for k, (i, j, _) in names.items()}
    r = []
    i = base
    for x in w:
        action = actions[abs(x) - 1]
        if x > 0:
            r.append(indices.get((i, x), 0))
            i = action[i]
        else:
            i = action.index(i)
            r.append(-indices.get((i, -x), 0))
    assert i == base
    for g, _, sub in substitutions:
        inv = tuple(-x for x in reversed(sub))
        r = reduce_word(y for x in r for y in (sub if x == g else inv if x == -g else (x,)))
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("braids", type=Path)
    p.add_argument("marked", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--roots", type=int, nargs=3, default=(0, 1, 2))
    p.add_argument("--approach", type=float, default=0.33)
    p.add_argument("--match-top", action="store_true")
    p.add_argument("--direct", action="store_true")
    args = p.parse_args()
    data = json.loads(args.braids.read_text())
    marked = json.loads(args.marked.read_text())
    t, s = sp.symbols("t s")
    u = (357 + 596 * sp.I) / 1000
    a = t**3 + t**2 + (2 + 2 * u) * t + u
    d0 = t**6 - t**5 - t - 1 + u * (t**4 + 2 * t**3 + t**2 + 3 * t)
    b = sp.prod(t - r for r in args.roots)
    if args.match_top:
        tcoef = (u - sp.Rational(1, 4)) / 2
        b = t**3 - t**2 / 2 + tcoef * t + (2 * u + tcoef) / 2
    d = sp.expand(b * b + s * (d0 - b * b))
    f = sp.expand(a * a - d)
    unit = lcm(
        *(
            int(z.q)
            for expr in (d, f)
            for c in sp.Poly(expr, t, s).coeffs()
            for z in c.as_real_imag()
        )
    )
    pd, pf = Polynomial(unit * d, t, s), Polynomial(unit * f, t, s)
    axis = complex(np.exp(0.326j))
    w0 = (-15 + 300j) / axis
    eps = 0.001953125
    path = (
        [1 + 0j, eps + 0j]
        if args.direct
        else [1 + 0j, 1 + 0.24j, 0.31 + args.approach * 1j, eps + 0.10j, eps + 0j]
    )

    def holes(s0):
        d_values = -np.polyval(pd.first_u(s0), pd.roots_at(s0)) / unit
        f_values = np.polyval(pf.first_u(s0), pf.roots_at(s0)) / unit
        order = np.argsort((np.r_[d_values, f_values, w0] * axis).real)
        return d_values, f_values, order, np.flatnonzero(order == 9).item()

    ds, fs, order, start = holes(path[0])
    d1, f1, endorder, finish = holes(path[-1])
    dots = sorted(np.argsort(abs(d1))[:3].tolist())
    endno = [j for j in endorder if j != 9]
    cluster = [endno.index(i) for i in dots]
    assert max(cluster) - min(cluster) == 2, (d1, f1, cluster)
    word, counts = braid(path, [(pd, -1), (pf, 1)], axis, [(scale(point(w0), unit), ZERO)])
    images = transported_meridians(artin_action(10, word), start, finish)
    loops = [images[i] for i in cluster]
    perms = [evaluate_permutation(w, data["six"]) for w in loops]
    pairs = tuple(sorted(tuple(i for i, x in enumerate(g) if i != x) for g in perms))
    assert all(len(q) == 2 for q in pairs) and sorted(sum(pairs, ())) == list(range(6)), perms
    markings = sorted(matching_pairs(tuple(range(6))))
    idx = markings.index(pairs)
    actions = [[markings.index(change_matching(m, q)) for m in markings] for q in data["six"]]
    _, _, names = schreier(actions, [])
    orders = {3: 3, 4: 3, 5: 3, 6: 2, 7: 3, 8: 6}
    words = [reduce_marked(w, idx, actions, names, marked["substitutions"]) for w in loops]
    short = [canonical(w, orders) for w in words]
    print("Certified open braid", counts, "length", len(word), "vanishing pairs", pairs, flush=True)
    print(
        "Word lengths in the two charts", list(map(len, loops)), list(map(len, words)), flush=True
    )
    print("Cyclic representatives", short, flush=True)
    args.output.write_text(
        json.dumps(
            {
                "path": [(p.real, p.imag) for p in path],
                "braid": word,
                "counts": counts,
                "marking": idx,
                "pairs": pairs,
                "meridians": loops,
                "words": words,
                "cyclic": short,
            }
        )
    )


if __name__ == "__main__":
    main()
