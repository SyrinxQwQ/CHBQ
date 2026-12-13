"""Solve the f1-degeneration transports for a surviving chart representation."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from f4_hsquare_intertwiner import invariant_form, intertwiner, use_native_kernel, word_value
from f4_module import EYE, rank
from f4_root_tuples import modular_inverse
from marked_presentation import change_matching, matching_pairs, schreier
from verify_chart_candidate import reduced_matrices
from weierstrass_filling import based_artin


def network(table, actions, names):
    lookup = {(i, j): g for g, (i, j, _) in names.items()}

    def edge(i, j):
        g = lookup.get((i, j), 0)
        return table[g] if g else EYE

    def evaluate(i, word):
        value = EYE
        for x in word:
            action = actions[abs(x) - 1]
            if x > 0:
                value = value @ edge(i, x) % 3
                i = action[i]
            else:
                i = action.index(i)
                value = value @ modular_inverse(edge(i, -x)) % 3
        return i, value

    return edge, evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("squares", type=Path)
    p.add_argument("solutions", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--native-kernel", type=Path)
    args = p.parse_args()
    if args.native_kernel:
        use_native_kernel(args.native_kernel)
    data = args.data
    old = json.loads((data / "braids.json").read_text())
    marked = json.loads((data / "marked.json").read_text())
    new = json.loads((data / "f1.json").read_text())
    maps = based_artin(new["braid"], new["slot"], 10)
    orbits = np.load(data / "Z_orbits.npz")["tuples"].astype(np.int64)
    sq = np.load(args.squares)["indices"]
    answer = np.load(args.solutions)
    lab = sorted(matching_pairs(tuple(range(6))))
    acts = [[lab.index(change_matching(m, q)) for m in lab] for q in old["six"]]
    emap = [lab.index(change_matching(m, new["six"])) for m in lab]
    vanishing = lab[emap.index(emap[-1])]
    perm = new["six"]
    vanishing = tuple((i, perm[i]) for i in range(6) if i < perm[i])
    _, _, names = schreier(acts, [])
    form, centre = invariant_form()
    out = []
    for i, H in zip(answer["indices"], answer["H"].astype(np.int64)):
        base = reduced_matrices(*orbits[sq[i]], H)
        for g, r, sub in reversed(marked["substitutions"]):
            base[g] = word_value(sub, base)
            base[-g] = word_value([-x for x in reversed(sub)], base)
        edge, ev = network(base, acts, names)
        BFS = [0]
        transport = {0: (EYE, EYE)}
        for j in BFS:
            left, right = transport[j]
            for x, a in enumerate(acts, 1):
                y = a[j]
                y0, v = ev(emap[j], maps[x - 1])
                assert y0 == emap[y]
                if y not in transport:
                    transport[y] = (modular_inverse(edge(j, x)) @ left % 3, right @ v % 3)
                    BFS.append(y)
        assert len(BFS) == 15
        U = []
        V = []
        for j in BFS:
            l, r = transport[j]
            for x, a in enumerate(acts, 1):
                y = a[j]
                ly, ry = transport[y]
                _, v = ev(emap[j], maps[x - 1])
                U.append(r @ v @ modular_inverse(ry) % 3)
                V.append(modular_inverse(l) @ edge(j, x) @ ly % 3)
        basis = intertwiner(U, V)
        print("Filling intertwiner", i, "dimension", len(basis), flush=True)
        if len(basis) > 10:
            out.append({"candidate": int(i), "dimension": len(basis), "unresolved": True})
            continue
        for co in product(range(3), repeat=len(basis)):
            if not any(co):
                continue
            e = np.einsum("i,ijk->jk", co, basis) % 3
            if not np.array_equal(e @ centre % 3, centre) or not np.array_equal(
                e.T @ form @ e % 3, form
            ):
                continue
            transitions = [transport[j][0] @ e @ transport[j][1] % 3 for j in range(15)]
            allowed = True
            powers = []
            for j in range(15):
                inter = len(set(lab[j]) & set(vanishing))
                n = {0: 4, 1: 3, 3: 2}[inter]
                value = EYE
                at = j
                for _ in range(n):
                    value = value @ transitions[at] % 3
                    at = emap[at]
                assert at == j
                failure = rank(value - EYE)
                allowed = allowed and failure == 0
                powers.append([j, inter, n, failure, rank(transitions[j] - EYE)])
            print("Filling powers", i, powers, flush=True)
            out.append(
                {
                    "candidate": int(i),
                    "dimension": len(basis),
                    "allows_filling": bool(allowed),
                    "powers": powers,
                    "transitions": [x.tolist() for x in transitions],
                }
            )
        if not any(a["candidate"] == i for a in out):
            out.append({"candidate": int(i), "dimension": len(basis), "allows_filling": False})
    args.output.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
