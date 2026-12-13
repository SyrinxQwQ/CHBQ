"""Length-decreasing exact relator rewrite. Every rewriting rule is retained."""

import argparse
import json
from pathlib import Path

from marked_presentation import eliminate, least_rotation, abelian_data, inverse


def known_orders(relations):
    return {abs(r[0]): len(r) for r in sorted(relations) if len(r) in (2, 3) and len(set(r)) == 1}


def power_reduce(word, orders):
    out = []
    for x in word:
        g = abs(x)
        m = orders.get(g)
        if m == 2:
            x = g
        if out and (out[-1] == -x or (m == 2 and out[-1] == x)):
            out.pop()
        elif m == 3 and out and out[-1] == x:
            out[-1] = -x
        else:
            out.append(x)
    return tuple(out)


def canonical(word, orders):
    w = power_reduce(word, orders)
    while len(w) > 1:
        edge = power_reduce([w[-1], w[0]], orders)
        if len(edge) == 2:
            break
        w = w[1:-1] + edge
    if len(w) >= 75:
        return w
    return min(least_rotation(w), least_rotation(power_reduce(inverse(w), orders)))


def shorten(gens, relations, max_rounds=20, cutoff=16):
    orders = known_orders(relations)
    order_relations = {tuple([g] * k) for g, k in orders.items()}
    relations = {canonical(r, orders) for r in relations} | order_relations
    relations.discard(())
    for step in range(max_rounds):
        before = len(gens), len(relations), sum(map(len, relations))
        kept = {r for r in relations if len(r) <= cutoff}
        rule_sets = {}
        for r in sorted(kept):
            if len(r) < 3:
                continue
            n = len(r) // 2 + 1
            rules = rule_sets.setdefault(n, {})
            for w in (r, power_reduce(inverse(r), orders)):
                for i in range(len(w)):
                    v = w[i:] + w[:i]
                    left, right = v[:n], power_reduce(inverse(v[n:]), orders)
                    old = rules.get(left)
                    if old is None or (len(right), right) < (len(old), old):
                        rules[left] = right
        indexed = {}
        for n, rules in sorted(rule_sets.items()):
            for left, right in rules.items():
                indexed.setdefault(left[0], []).append((n, left, right))
        for a in indexed:
            indexed[a] = sorted(indexed[a])
        for r in relations - kept:
            start = 0
            while start < len(r):
                match = next(
                    (
                        (n, right)
                        for n, left, right in indexed.get(r[start], ())
                        if r[start : start + n] == left
                    ),
                    None,
                )
                if match is None:
                    start += 1
                    continue
                n, right = match
                r = power_reduce(r[:start] + right + r[start + n :], orders)
                start = max(0, start - cutoff - 1)
            rr = canonical(r, orders)
            if rr:
                kept.add(rr)
        gens, relations = eliminate(gens, kept, max_substitute_length=75)
        orders = known_orders(relations)
        order_relations = {tuple([g] * k) for g, k in orders.items()}
        relations = {canonical(r, orders) for r in relations} | order_relations
        relations.discard(())
        after = len(gens), len(relations), sum(map(len, relations))
        print("Round", step + 1, after, flush=True)
        if before == after or not relations:
            break
    return gens, relations


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--cutoff", type=int, default=16)
    args = parser.parse_args()
    doc = json.loads(args.input.read_text())
    gens, relations = shorten(
        set(doc["generators"]), set(map(tuple, doc["relators"])), args.rounds, args.cutoff
    )
    doc["generators"] = sorted(gens)
    doc["relators"] = sorted(relations, key=lambda w: (len(w), w))
    print("Abelian invariants", abelian_data(gens, relations)[0], flush=True)
    args.output.write_text(json.dumps(doc))


if __name__ == "__main__":
    main()
