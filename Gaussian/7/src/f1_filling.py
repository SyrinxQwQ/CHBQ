"""Attach the three marking-dependent fillings at f1=0 in the double-plane chart."""

from collections import Counter
import argparse
import json
from pathlib import Path

import numpy as np

from braid_monodromy import (
    artin_action,
    best_matching,
    evaluate_permutation,
    free_reduce,
    inverse,
    read_crossings,
    step_along,
)
from marked_presentation import (
    matching_pairs,
    change_matching,
    eliminate,
    schreier,
    abelian_data,
    save,
)


def coefficients():
    u = 0.357 + 0.596j
    a = np.array([1, 1, 2 + 2 * u, u])
    d = np.array([1, -1, u, 2 * u, u, 3 * u - 1, -1])
    return np.polymul(a, a), d, np.polymul(a, a) - d


def filling_braid():
    axis = complex(np.exp(0.326j))
    w0 = (-15 + 300j) / axis
    a_square, d0, f0 = coefficients()

    def critical(coeff):
        return np.polyval(coeff, np.roots(np.polyder(coeff)))

    def punctures(s):
        return np.concatenate((-critical(a_square - s * f0) / s, critical(f0[1:]), [w0]))

    v = punctures(1)
    order = np.argsort((v * axis).real)
    start = v[order]
    marked = np.flatnonzero(order == 9).item()
    d_ids = np.flatnonzero(order < 5)
    f_ids = np.flatnonzero((order >= 5) & (order < 9))

    def match(old, new):
        out = old.copy()
        out[d_ids] = best_matching(old[d_ids], new[:5])
        out[f_ids] = new[5:9][np.argmin(abs(old[f_ids, None] - new[None, 5:9]), axis=1)]
        return out

    # Directly approach the zero section along the imaginary direction.
    eps = 0.001
    circle = [1j * eps * np.exp(2j * np.pi * k / 72) for k in range(73)]
    circle[-1] = circle[0]
    path = [1 + 0j, 1 + 0.4j, 0.15 + 0.45j, *circle, 0.15 + 0.45j, 1 + 0.4j, 1 + 0j]
    segments = step_along(start, path, punctures, match=match, tolerance=0.14)
    word = read_crossings(segments, axis)
    images = artin_action(10, word)
    centre = len(images[marked]) // 2
    assert images[marked][centre] == marked + 1
    U = images[marked][:centre]
    assert images[marked] == U + [marked + 1] + inverse(U)
    phi = []

    def below(i):
        a = abs(i)
        return (a - (a > marked + 1)) * (1 if i > 0 else -1)

    omit = lambda seq: [below(i) for i in seq if abs(i) != marked + 1]
    for j, r in enumerate(images):
        if j == marked:
            continue
        phi.append(free_reduce(inverse(omit(U)) + omit(r) + omit(U)))

    def d_roots(s):
        cf = a_square - s * f0
        cf[-1] += s * w0
        return np.roots(cf)

    d_start = d_roots(1 + 0j)
    final = step_along(d_start, path, d_roots)[-1][3]
    perm = np.argmin(abs(final[:, None] - d_start[None, :]), axis=1).tolist()
    closure = perm[:]
    assert all(closure[closure[j]] == j and closure[j] != j for j in range(6))
    return word, phi, perm, marked, path, [(1.0, 0.0)] + [(s[1].real, s[1].imag) for s in segments]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--presentation", type=Path)
    p.add_argument("--length-limit", type=int, default=180)
    p.add_argument("--reverse", action="store_true")
    opt = p.parse_args()
    data = json.loads(opt.data.read_text())
    word, phi, perm, slot, path, mesh = filling_braid()
    rel = []
    for i, image in enumerate(phi, 1):
        x = 10 if opt.reverse else -10
        r = free_reduce([x, i, -x] + inverse(image))
        assert evaluate_permutation(r, data["six"] + [perm]) == list(range(6)), (i, perm, r)
        rel.append(r)
    opt.output.write_text(
        json.dumps(
            {
                "braid": word,
                "relations": rel,
                "six": perm,
                "slot": slot,
                "path": [[p.real, p.imag] for p in path],
                "mesh": mesh,
            }
        )
    )
    print(
        "f1 local monodromy",
        perm,
        "braid length",
        len(word),
        "lift relation lengths",
        list(map(len, rel)),
        flush=True,
    )
    if opt.presentation is None:
        return
    all_perms = data["six"] + [perm]
    labels = sorted(matching_pairs(tuple(range(6))))
    actions = [[labels.index(change_matching(m, p)) for m in labels] for p in all_perms]
    vanishing = tuple(sorted(tuple(sorted((i, perm[i]))) for i in range(6) if i < perm[i]))
    print("Vanishing matching", vanishing, flush=True)

    def extra(i):
        for j, p in enumerate(actions[:9]):
            yield [j + 1] * (3 if p[i] == i else 2)
        intersection = len(set(labels[i]) & set(vanishing))
        e_power = {3: 2, 1: 3, 0: 4}[intersection]
        yield [10] * e_power

    rels = [w for w in data["relators"] if len(w) <= opt.length_limit] + rel
    gens, rels, names = schreier(actions, rels, extra)
    print("Lifted filling presentation", len(gens), len(rels), flush=True)
    gens, rels = eliminate(gens, rels, max_substitute_length=250)
    print("Simplified", len(gens), len(rels), max(map(len, rels), default=0), flush=True)
    print("Abelian invariants", abelian_data(gens, rels)[0], flush=True)
    save(opt.presentation, gens, rels, names)


if __name__ == "__main__":
    main()
