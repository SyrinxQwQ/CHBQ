"""Exact Reidemeister-Schreier and Tietze operations on the braid words."""

import argparse
from collections import Counter, deque
from itertools import product
import json
from pathlib import Path

import sympy as sp
from sympy.matrices.normalforms import hermite_normal_form


def inverse(word):
    return tuple(-g for g in reversed(word))


def reduce_word(word):
    reduced = []
    for g in word:
        if g == 0:
            continue
        if reduced and g == -reduced[-1]:
            reduced.pop()
        else:
            reduced.append(g)
    return tuple(reduced)


def least_rotation(word):
    if len(word) <= 1:
        return word
    n = len(word)
    doubled = word + word
    i, j, k = 0, 1, 0
    while i < n and j < n and k < n:
        a, b = doubled[i + k], doubled[j + k]
        if a == b:
            k += 1
            continue
        if a > b:
            i += k + 1
            if i == j:
                i += 1
        else:
            j += k + 1
            if i == j:
                j += 1
        k = 0
    offset = min(i, j)
    return doubled[offset : offset + n]


def canonical(word):
    w = reduce_word(word)
    lo, hi = 0, len(w)
    while hi - lo > 1 and w[lo] == -w[hi - 1]:
        lo += 1
        hi -= 1
    w = w[lo:hi]
    # The cut-off preserves the relator itself. It only skips deduplication.
    if len(w) >= 70:
        return w
    return min(least_rotation(w), least_rotation(inverse(w)))


def matching_pairs(remaining):
    if not remaining:
        yield ()
        return
    a = remaining[0]
    for b in remaining[1:]:
        for rest in matching_pairs(tuple(v for v in remaining if v != a and v != b)):
            yield ((a, b), *rest)


def change_matching(pairs, perm):
    return tuple(sorted(tuple(sorted((perm[a], perm[b]))) for a, b in pairs))


def schreier(actions, relators, extra=None):
    n = len(actions)
    size = len(actions[0])
    forward = {}
    backwards = [[0] * size for _ in range(n)]
    for j, p in enumerate(actions):
        for i, k in enumerate(p):
            backwards[j][k] = i
    paths = {0: ()}
    queue = deque([0])
    while queue:
        i = queue.popleft()
        for j, p in enumerate(actions):
            k = p[i]
            if k not in paths:
                paths[k] = (*paths[i], j + 1)
                queue.append(k)
                forward[i, j] = 0
    assert len(paths) == size
    names = {}
    for i in range(size):
        for j in range(n):
            if (i, j) not in forward:
                number = len(names) + 1
                forward[i, j] = number
                names[number] = (i, j + 1, (*paths[i], j + 1, *inverse(paths[actions[j][i]])))

    def lift(i, word):
        start = i
        lifted = []
        for x in word:
            j = abs(x) - 1
            if x > 0:
                lifted.append(forward[i, j])
                i = actions[j][i]
            else:
                i = backwards[j][i]
                lifted.append(-forward[i, j])
        assert i == start
        return canonical(lifted)

    result = set()
    for i in range(size):
        result.update(lift(i, r) for r in relators)
        if extra is not None:
            result.update(lift(i, r) for r in extra(i))
    result.discard(())
    return set(names), result, names


def marked(data, length_limit=None):
    labels = sorted(matching_pairs(tuple(range(6))))
    actions = [[labels.index(change_matching(m, p)) for m in labels] for p in data["six"]]
    relations = [r for r in data["relators"] if length_limit is None or len(r) <= length_limit]

    def extra(i):
        for j, p in enumerate(actions):
            # Divide by the lifted cubic at a genuine wall and fill each
            # complete crossover loop on a two-cycle.
            yield [j + 1] * (3 if p[i] == i else 2)

    return schreier(actions, relations, extra)


def eliminate(gens, relations, max_substitute_length=None, log=None):
    discarded = []
    while relations:
        choice = None
        for r in sorted(relations, key=lambda word: (len(word), word)):
            if max_substitute_length is not None and len(r) > max_substitute_length:
                break
            count = Counter(map(abs, r))
            for i, x in enumerate(r):
                if count[abs(x)] == 1:
                    choice = r, i, x
                    break
            if choice:
                break
        if not choice:
            break
        r, i, x = choice
        g = abs(x)
        sub = r[i + 1 :] + r[:i]
        if x > 0:
            sub = inverse(sub)
        back = inverse(sub)
        genes = {g, -g}
        gens.remove(g)
        discarded.append(g)
        relations.remove(r)
        output = set()
        for rr in relations:
            if genes.intersection(rr):
                rr = canonical(
                    a for h in rr for a in (sub if h == g else back if h == -g else (h,))
                )
            if rr:
                output.add(rr)
        relations = output
        if log is not None:
            log.append((g, list(r), list(sub)))
        if len(discarded) % 25 == 0:
            print(
                "Eliminated",
                len(discarded),
                "remaining",
                len(gens),
                "relators",
                len(relations),
                flush=True,
            )
    return gens, relations


def exponents(gens, relations):
    pos = {g: i for i, g in enumerate(sorted(gens))}
    rows = set()
    for word in relations:
        v = [0] * len(gens)
        for x in word:
            v[pos[abs(x)]] += 1 if x > 0 else -1
        if any(v):
            if next(x for x in v if x) < 0:
                v = [-x for x in v]
            rows.add(tuple(v))
    return sp.Matrix(sorted(rows)) if rows else sp.zeros(0, len(gens))


def abelian_data(gens, relations):
    from sympy.matrices.normalforms import smith_normal_decomp

    exponent = hermite_normal_form(exponents(gens, relations).T).T
    d, _, transform = smith_normal_decomp(exponent, domain=sp.ZZ)
    diagonal = [int(abs(d[i, i])) if i < d.rows else 0 for i in range(len(gens))]
    moduli = [i for i, k in enumerate(diagonal) if k != 1]
    return diagonal, [(diagonal[i], list(map(int, transform[:, i]))) for i in moduli]


def commutator_group(gens, relations, bound, limit=None):
    diagonal, transforms = abelian_data(gens, relations)
    if 0 in diagonal:
        raise ValueError("Abelianisation infinite")
    moduli = [k for k, _ in transforms]
    vectors = [v for _, v in transforms]
    states = list(product(*(range(k) for k in moduli)))
    if len(states) > bound:
        raise ValueError(f"Index {len(states)} exceeds computation bound {bound}")
    lookup = {v: i for i, v in enumerate(states)}
    actions = []
    for j, _ in enumerate(sorted(gens)):
        actions.append(
            [
                lookup[tuple((s[i] + v[j]) % moduli[i] for i, v in enumerate(vectors))]
                for s in states
            ]
        )
    renumber = {g: j + 1 for j, g in enumerate(sorted(gens))}
    raw_relators = [
        tuple(renumber[abs(g)] * (1 if g > 0 else -1) for g in r)
        for r in relations
        if limit is None or len(r) <= limit
    ]
    if limit is not None:
        test = abelian_data(set(renumber.values()), raw_relators)[0]
        assert diagonal == test, (diagonal, test)
    return schreier(actions, raw_relators)


def save(path, gens, relations, names, log=None):
    out = {
        "generators": sorted(gens),
        "relators": sorted(relations, key=lambda word: (len(word), word)),
        "markings": {g: v for g, v in names.items() if g in gens},
    }
    if log is not None:
        out["substitutions"] = log
    path.write_text(json.dumps(out))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--length-limit", type=int)
    parser.add_argument("--commutator-index-bound", type=int)
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    if args.commutator_index_bound is not None:
        gens, relators, names = commutator_group(
            set(data["generators"]),
            set(map(tuple, data["relators"])),
            args.commutator_index_bound,
            args.length_limit,
        )
    else:
        gens, relators, names = marked(data, args.length_limit)
    print("Initial presentation", len(gens), len(relators), flush=True)
    log = []
    gens, relators = eliminate(gens, relators, log=log)
    print(
        "Reduced presentation",
        sorted(gens),
        len(relators),
        max((len(r) for r in relators), default=0),
        flush=True,
    )
    print("Abelian invariants", abelian_data(gens, relators)[0], flush=True)
    save(args.output, gens, relators, names, log)


if __name__ == "__main__":
    main()
