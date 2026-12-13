#!/usr/bin/env python3
"""Exact Coxeter normalizer maps for the nested 3A1 < A2+2A1 flag.

This checks finite local group maps, not their geometric marking.  The
marking is supplied by the ambient reflection-cover theorem and retained
in the corresponding section of the paper.
"""

from pathlib import Path
from itertools import permutations
import json
import math
import time

D = Path(__file__).resolve().parent


def mul(a, b):
    return tuple(a[b[i]] for i in range(len(a)))


def inv(a):
    return tuple(a.index(i) for i in range(len(a)))


def trans(n, a, b):
    p = list(range(n))
    p[a], p[b] = p[b], p[a]
    return tuple(p)


def closure(gens, n):
    seen = {tuple(range(n))}
    todo = list(seen)
    for x in todo:
        for g in gens:
            y = mul(x, g)
            if y not in seen:
                seen.add(y)
                todo.append(y)
    return seen


def centralizer(W, H):
    return {g for g in W if all(mul(g, h) == mul(h, g) for h in H)}


def normalizer(W, H):
    return {g for g in W if {mul(mul(g, h), inv(g)) for h in H} == H}


def main():
    start = time.monotonic()
    rows = []
    for n, k in [(3, 0), (4, 0), (5, 0), (5, 1)]:
        W = set(permutations(range(n)))
        a = trans(n, 0, 1)
        b = trans(n, 1, 2)
        extra = [trans(n, 3 + 2 * j, 4 + 2 * j) for j in range(k)]
        H0 = closure([a] + extra, n)
        H1 = closure([a, b] + extra, n)
        C0 = centralizer(W, H0)
        C1 = centralizer(W, H1)
        Z1 = H1 & C1
        N1 = normalizer(W, H1)
        # There is at most one extra C2 here, so normalizer already retains
        # its required order. More than one extra factor lies in another
        # irreducible Coxeter factor and is treated by a product.
        assert N1 == {mul(h, c) for h in H1 for c in C1}
        assert C1 <= C0 and C1 & H0 == Z1
        assert N1 & C0 == {mul(h, c) for h in H0 for c in C1}
        assert len(C1) // len(Z1) == math.factorial(n - 3 - 2 * k)
        rows.append(
            {
                "ambient_Coxeter": "S" + str(n),
                "normal": "S3" + ("xC2" if k else ""),
                "old_normal_order": len(H0),
                "new_normal_order": len(H1),
                "old_ordered_centralizer_order": len(C0),
                "new_centralizer_order": len(C1),
                "new_normal_center_order": len(Z1),
                "new_normalizer_order": len(N1),
                "old_effective_local_order": len(C0) // len(H0),
                "new_effective_local_order": len(C1) // len(Z1),
                "new_effective_to_old_effective_injective": True,
                "normalized_restriction_normalizer_identity": True,
            }
        )
    # The newly needed S3 -> C2 completion kernel in the L4/L2 row is
    # the alternating subgroup, as opposed to the old S4 -> S3 V4 kernel.
    S3 = list(permutations(range(3)))

    def parity(p):
        return sum(p[i] > p[j] for i in range(3) for j in range(i + 1, 3)) % 2

    assert all(parity(mul(a, b)) == (parity(a) ^ parity(b)) for a in S3 for b in S3)
    kernel = [p for p in S3 if parity(p) == 0]
    assert len(kernel) == 3
    out = {
        "verified": True,
        "nested_normal_Coxeter_maps": rows,
        "L4_with_normal_L2_intrinsic_square_group": "S3",
        "L4_with_normal_L2_effective_group": "C2",
        "L4_with_normal_L2_kernel": [list(p) for p in kernel],
        "scope": "Finite maps only. The actual Young marking, arithmetic component and cone completion are proved separately in the accompanying note.",
        "seconds": time.monotonic() - start,
    }
    (D / "nine_ball_completion_interface.json").write_text(json.dumps(out, indent=2) + "\n")
    print("PASS all four nested normal Coxeter maps and normalized restriction identities.")
    print("PASS new L4/L2 completion kernel A3 of order3; ordinary S3 maps onto C2.")
    print("seconds", round(out["seconds"], 3))


if __name__ == "__main__":
    main()
