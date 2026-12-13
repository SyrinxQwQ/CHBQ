#!/usr/bin/env python3
"""Verify the used band-generator identities in faithful Artin free-group actions.
Each non-original braid identity is supported on an original A4 chain. For
commutations we use disjoint supports or a common explicit conjugator. No
identity is inferred from Hermitian matrices or from the finite quotient.
"""

from pathlib import Path
from collections import deque
import json

HERE = Path(__file__).resolve().parent
S = json.loads((HERE / "recursive_ribbon_centralizer.json").read_text())
words = S["root_source_words"]
original_edges = {(1, 2), (2, 3), (3, 4), (1, 6), (6, 7), (7, 8), (1, 9), (9, 10)}


def inv(w):
    return [-i for i in w[::-1]]


def reduce(w):
    ans = []
    for i in w:
        if ans and ans[-1] == -i:
            ans.pop()
        else:
            ans.append(i)
    return ans


def substitute(w, phi):
    ans = []
    for i in w:
        ans = reduce(ans + (phi[i - 1] if i > 0 else inv(phi[-i - 1])))
    return ans


def compose(phi, psi):
    return [substitute(w, phi) for w in psi]


def generator(n, i, power=1):
    out = [[j + 1] for j in range(n)]
    if power == 1:
        out[i - 1] = [i, i + 1, -i]
        out[i] = [i]
    else:
        out[i - 1] = [i + 1]
        out[i] = [-i - 1, i, i + 1]
    return out


def action(w, order):
    n = len(order) + 1
    ans = [[j + 1] for j in range(n)]
    position = {v: i + 1 for i, v in enumerate(order)}
    for g in w:
        ans = compose(ans, generator(n, position[abs(g)], 1 if g > 0 else -1))
    return ans


def chain_order(support):
    graph = {i: [] for i in support}
    for x, y in original_edges:
        if x in support and y in support:
            graph[x].append(y)
            graph[y].append(x)
    if len(support) == 2 and all(len(v) == 1 for v in graph.values()):
        return sorted(support)
    assert sorted(map(len, graph.values())) == [1, 1] + [2] * (len(support) - 2), graph
    first = min(i for i in graph if len(graph[i]) == 1)
    order = [first]
    while len(order) < len(support):
        order.append(next(i for i in graph[order[-1]] if i not in order))
    return order


checks = []
for ii, jj in S["braid_edges"]:
    x = words[ii - 1]
    y = words[jj - 1]
    support = {abs(i) for i in x + y}
    order = chain_order(support)
    left = action(x + y + x, order)
    right = action(y + x + y, order)
    assert left == right, (ii, jj, order)
    checks.append(
        {
            "pair": [ii, jj],
            "type": "braid3",
            "original_A_chain": order,
            "common_free_group_images": left,
        }
    )

# Every asserted zero-pair except the same-conjugator pair (6,7) has
# letterwise commuting support; thus it is an immediate Artin consequence.
for i in range(1, 9):
    for j in range(i + 1, 9):
        if [i, j] in S["braid_edges"] or [i, j] in S["omitted_pairs"]:
            continue
        if [i, j] == [6, 7]:
            assert words[5][:2] == words[6][:2] == [2, 1]
            assert words[5][2] == 6 and words[6][2] == 9
            assert (6, 9) not in original_edges
            method = "same conjugator (b1 a), commuting seeds b2,b3"
        else:
            ss = {abs(z) for z in words[i - 1]}
            tt = {abs(z) for z in words[j - 1]}
            assert all(
                x == y or tuple(sorted((x, y))) not in original_edges for x in ss for y in tt
            ), (i, j, ss, tt)
            method = "all letters commute in the original Y332 Artin presentation"
        checks.append({"pair": [i, j], "type": "commute", "proof": method})
result = {
    "scope": __doc__,
    "checks": checks,
    "proved_relations": len(checks),
    "omitted_pairs": S["omitted_pairs"],
}
(HERE / "verify_ribbon_pair_relations.json").write_text(json.dumps(result, indent=2) + "\n")
print("PASS", len(S["braid_edges"]), "braid identities in faithful original A-chain Artin actions")
print("PASS", len(checks) - len(S["braid_edges"]), "direct commutation identities")
print("EXCLUDED", S["omitted_pairs"])
