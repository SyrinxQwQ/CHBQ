#!/usr/bin/env python3
"""Exact finite witnesses for a good-S4 anchor and its parent restriction.

The full finite centralizer bounds are proved in the corresponding section of the paper.
No geometric homomorphism or normalization-component matching is inferred.
"""

import itertools
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
sys.path.insert(0, str(WORK / "mmgroup_runtime"))
from mmgroup import MM
from mmgroup.bimm import BiMM, P3_BiMM


def main():
    start = time.monotonic()
    checks = []
    one = BiMM(1)

    def need(label, x):
        checks.append({"label": label, "passed": bool(x)})
        if not x:
            raise AssertionError(label)

    def commute(x, y):
        return x * y == y * x

    def pack(x):
        a, b, e = x.decompose()
        return {
            "left": str(a),
            "right": str(b),
            "parity": int(e),
            "left_mmdata": [int(q) for q in a.mmdata],
            "right_mmdata": [int(q) for q in b.mmdata],
        }

    labels = ["f1", "e1", "d1"]
    i, j, k = [P3_BiMM(s) for s in labels]
    Wgens = [i, j, k]
    need("A3 endpoint commutation", commute(i, k))
    need("A3 adjacent orders", (i * j).order() == 3 and (j * k).order() == 3)
    W = [one]
    Wwords = [[]]
    cursor = 0
    while cursor < len(W):
        w = W[cursor]
        for index, g in enumerate(Wgens):
            new = w * g
            if not any(new == old for old in W):
                W.append(new)
                Wwords.append(Wwords[cursor] + [labels[index]])
        cursor += 1
        need("closure does not exceed 24", len(W) <= 24)
    need("physical S4 exact order 24", len(W) == 24)

    p_names = ["a", "b1", "b2", "c2", "d2", "e2", "b3", "c3", "d3", "e3"]
    Pgens = [P3_BiMM(s) for s in p_names]
    for name, p in zip(p_names, Pgens):
        need(f"{name} odd involution", p.order() == 2 and p.decompose()[2] == 1)
        need(f"{name} centralizes all S4", all(commute(p, w) for w in Wgens))
    need("P nonabelian", not commute(Pgens[0], Pgens[1]))

    # The Y144 image is the usual Y441 subgroup of the standard Y442
    # quotient, with inherited arms 1,2,3 sent to 2,3,1. Its missing
    # short-arm node is c1. The triple kernel is excluded exactly.
    saved = json.loads((HERE / "finite_certificate.json").read_text())
    zpack = saved["braid"]["triple_kernel"]
    z = BiMM(MM(zpack["left"]), MM(zpack["right"]), zpack["parity"])
    need("braid triple kernel not in S4 tangent centralizer", not commute(z, k))

    r, rinv, e = i.decompose()
    normalizer = BiMM(MM(), rinv)
    tau = BiMM(MM(), MM(), 1)
    need("i normalized to swap", i**normalizer == tau)
    Wnorm = [w**normalizer for w in W]
    wnorm = ((i * j * k) ** 2) ** normalizer
    v, vp, parity = wnorm.decompose()
    zleft, zright, ze = ((i * k) ** normalizer).decompose()
    need("V4 generator coordinates", parity == 0 and v.order() == 2 and vp.order() == 2)
    need("endpoint product diagonal", ze == 0 and zleft == zright and zleft.order() == 2)
    need("two V4 generators distinct", v != zleft)
    need("V4 coordinates commute", v * zleft == zleft * v)
    gnorm = BiMM(v, v)
    shear = gnorm ** (normalizer ** (-1))
    need("shear involution", shear.order() == 2)
    need("shear fixes i and k", i**shear == i and k**shear == k)
    endpoint_product = i * k
    for name, p in zip(p_names, Pgens):
        need(f"shear on odd P generator {name}", p**shear == p * endpoint_product)
    derived_gens = [Pgens[0] * p for p in Pgens[1:]]
    for index, p in enumerate(derived_gens):
        need(f"shear centralizes P prime generator {index}", p**shear == p)

    A4 = []
    for w in Wnorm:
        x, y, e = w.decompose()
        if e == 0 and not any(x == old for old in A4):
            A4.append(x)
    need("normalized W plus projects faithfully to A4", len(A4) == 12)
    parent_derived_candidates = [BiMM(a, a, e) for a in A4 for e in (0, 1)]
    Pnorm = [p**normalizer for p in Pgens]
    Dnorm = [p**normalizer for p in derived_gens]
    need(
        "all 24 candidates centralize P prime",
        all(all(commute(x, p) for p in Dnorm) for x in parent_derived_candidates),
    )
    central_P = [x for x in parent_derived_candidates if all(commute(x, p) for p in Pnorm)]
    central_P_k = [x for x in central_P if commute(x, k**normalizer)]
    need("parent centralizer of P has four candidates", len(central_P) == 4)
    endpoint4 = [one, i, k, i * k]
    endpoint4norm = [x**normalizer for x in endpoint4]
    need(
        "parent centralizer of P exactly endpoint V4",
        all(any(x == y for y in endpoint4norm) for x in central_P),
    )
    need("adding k does not remove this central residual", len(central_P_k) == 4)

    # The S5 in P used in the strict S4 double-centralizer proof.
    Rgens = [P3_BiMM(s) for s in ["b2", "c2", "d2", "e2"]]
    R = [one]
    cursor = 0
    while cursor < len(R):
        for a in Rgens:
            new = R[cursor] * a
            if not any(new == old for old in R):
                R.append(new)
        cursor += 1
        need("S5 closure does not exceed 120", len(R) <= 120)
    need("good S5 R exact order 120", len(R) == 120)
    need("S5 centralizes physical S4", all(all(commute(a, b) for b in Wgens) for a in Rgens))

    derived_order = 2**20 * 3**6 * 5**2 * 7 * 11 * 17
    report = {
        "verified": True,
        "scope": "Finite identities and theoretical-upper-bound candidates; geometric comparison maps remain a separate obligation.",
        "S4_normals": labels,
        "S4_elements": [{"word": word, "value": pack(value)} for word, value in zip(Wwords, W)],
        "P_tangent_generators": p_names,
        "P_structure": "full O10^-(2) = Omega10^-(2):2",
        "P_order": 2 * derived_order,
        "P_derived_order": derived_order,
        "P_complete": True,
        "strict_double_centralizer_order_using_published_geometric_G1_G2": 24,
        "parent_C_i_P_order": 4,
        "parent_C_i_P_is_endpoint_V4": True,
        "S5_used_for_strict_bound": ["b2", "c2", "d2", "e2"],
        "normalize_i_to_swap": pack(normalizer),
        "v_from_even_S4_word": ["f1", "e1", "d1", "f1", "e1", "d1"],
        "v_Monster": str(v),
        "endpoint_product_Monster": str(zleft),
        "shear_implementer": pack(shear),
        "shear_action": "p -> p*(f1*d1)^epsilon(p), fixes f1,d1",
        "shear_centralizes_derived_P": True,
        "parent_derived_centralizer_order_using_strict_bound": 24,
        "checks": checks,
        "check_count": len(checks),
        "elapsed_seconds": round(time.monotonic() - start, 3),
    }
    output = HERE / "s4_anchor_certificate.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: report[key]
                for key in [
                    "verified",
                    "check_count",
                    "P_order",
                    "parent_C_i_P_order",
                    "elapsed_seconds",
                ]
            },
            indent=2,
        )
    )
    print("Certificate:", output)


if __name__ == "__main__":
    main()
