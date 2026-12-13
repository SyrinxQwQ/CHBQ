#!/usr/bin/env python3
"""Finite Young-group checks for the Fi23 and Fi22 nested normal markings.

Enumerates every placement of one S3 normal and one/two ordered C2
normals in products of S_{k+1}, k<=4, of root rank at most five.
These are local checks, not a proof that a global tube map is injective.
"""

from itertools import permutations, product
from pathlib import Path
import json, time

HERE = Path(__file__).resolve().parent


def partitions(n, hi=4):
    if n == 0:
        yield ()
        return
    for k in range(min(n, hi), 0, -1):
        for rest in partitions(n - k, k):
            yield (k,) + rest


def mul(a, b):
    return tuple(a[i] for i in b)


def inv(a):
    b = [0] * len(a)
    for i, j in enumerate(a):
        b[j] = i
    return tuple(b)


def conj(g, x):
    return mul(mul(g, x), inv(g))


def closure(gens, n):
    one = tuple(range(n))
    seen = {one}
    queue = [one]
    for x in queue:
        for g in gens:
            y = mul(x, g)
            if y not in seen:
                seen.add(y)
                queue.append(y)
    return seen


def trans(n, a, b):
    x = list(range(n))
    x[a], x[b] = x[b], x[a]
    return tuple(x)


def ambient(parts):
    blocks = []
    off = 0
    for k in parts:
        blocks.append(list(range(off, off + k + 1)))
        off += k + 1
    W = []
    for p in product(*(list(permutations(b)) for b in blocks)):
        W.append(tuple(j for b in p for j in b))
    return W, blocks


def placements(blocks, sizes):
    for alloc in product(range(len(blocks)), repeat=len(sizes)):
        counts = [0] * len(blocks)
        for i, s in zip(alloc, sizes):
            counts[i] += s
        if any(x > len(b) for x, b in zip(counts, blocks)):
            continue
        used = [0] * len(blocks)
        letters = []
        for i, s in zip(alloc, sizes):
            letters.append(blocks[i][used[i] : used[i] + s])
            used[i] += s
        yield alloc, letters


def cg(W, gens):
    return {g for g in W if all(mul(g, x) == mul(x, g) for x in gens)}


def ng(W, H, gens):
    return {g for g in W if all(conj(g, x) in H for x in gens)}


def prod(A, B):
    return {mul(a, b) for a in A for b in B}


def main():
    start = time.monotonic()
    generic = []
    higher = []
    nested = []
    for rank in [3, 4, 5]:
        for parts in partitions(rank):
            W, blocks = ambient(parts)
            n = sum(k + 1 for k in parts)
            for alloc, letters in placements(blocks, [3, 2]):
                a, b, c = letters[0]
                u, v = letters[1]
                sg = [trans(n, a, b), trans(n, b, c)]
                nu = trans(n, u, v)
                gs = sg + [nu]
                H = closure(gs, n)
                C = cg(W, gs)
                Z = cg(H, gs)
                N = ng(W, H, gs)
                assert len(H) == 12 and len(Z) == 2
                assert prod(H, C) == N
                row = {
                    "root_rank": rank,
                    "ambient_L_factors": parts,
                    "normal_factor_assignment": alloc,
                    "ambient_order": len(W),
                    "H_order": len(H),
                    "C_order": len(C),
                    "Z_order": len(Z),
                    "effective_order": len(C) // len(Z),
                    "N_equals_HC": True,
                }
                (generic if rank == 4 else higher).append(row)

            if rank < 4:
                continue
            for alloc, letters in placements(blocks, [3, 2, 2]):
                a, b, c = letters[0]
                u, v = letters[1]
                w, z = letters[2]
                sg = [trans(n, a, b), trans(n, b, c)]
                nu = trans(n, u, v)
                t = trans(n, w, z)
                G0 = sg + [nu]
                G1 = G0 + [t]
                H0 = closure(G0, n)
                H1 = closure(G1, n)
                C0 = cg(W, G0)
                C1 = cg(W, G1)
                Z0 = cg(H0, G0)
                Z1 = cg(H1, G1)
                N0 = ng(W, H0, G0)
                # Ordered normalization preserves both specified C2 normals.
                NS3 = ng(W, closure(sg, n), sg)
                N1ord = {g for g in NS3 if conj(g, nu) == nu and conj(g, t) == t}
                assert C1 <= C0
                assert C1 & H0 == Z0
                assert Z0 <= Z1 and len(Z0) == 2 and len(Z1) == 4
                assert t not in Z0 and t in C1
                assert N1ord & N0 == prod(H0, C1)
                row = {
                    "root_rank": rank,
                    "ambient_L_factors": parts,
                    "normal_factor_assignment_S3_oldC2_newC2": alloc,
                    "ambient_order": len(W),
                    "C0_order": len(C0),
                    "C1_order": len(C1),
                    "Z0_order": 2,
                    "Z1_order": 4,
                    "new_ten_effective_order": len(C0) // 2,
                    "intermediate_nine_tube_order": len(C1) // 2,
                    "old_nine_effective_order": len(C1) // 4,
                    "intermediate_injects_locally": True,
                    "old_effective_map_not_induced": True,
                    "ordered_normalizer_intersection_equals_H0_C1": True,
                }
                nested.append(row)
    assert sorted(r["effective_order"] for r in generic) == [1, 1, 1, 1, 2, 2]
    # Two copies of L1 in L2+L1+L1 are label-equivalent; the exhaustive
    # placement list intentionally retains both for checking ordered flags.
    output = {
        "verified": True,
        "scope": "Local finite Coxeter normalized-component maps only; no global pi1 injection or generation asserted.",
        "generic_rank4_placements": generic,
        "other_rank3_rank5_placements": higher,
        "nested_rank4_rank5_placements": nested,
        "general_nested_identity": "C_W(H1)/Z(H0) embeds into C_W(H0)/Z(H0); its kernel over C_W(H1)/Z(H1) is the new normal C2.",
        "seconds": time.monotonic() - start,
    }
    (HERE / "fi23_local_completion.json").write_text(json.dumps(output, indent=2) + "\n")
    print(
        "PASS generic rank4 placements:",
        len(generic),
        "effective orders",
        [r["effective_order"] for r in generic],
    )
    print("PASS other rank3/rank5 placements:", len(higher))
    print("PASS all nested Fi22/Fi23 local placements:", len(nested))
    print(
        "PASS new normal C2 must remain in intermediate tube; old effective quotient does not induce the inclusion."
    )
    print("seconds", round(output["seconds"], 4))


if __name__ == "__main__":
    main()
