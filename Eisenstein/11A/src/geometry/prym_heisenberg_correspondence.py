#!/usr/bin/env python3
"""Four actual cyclic-triple Prym correspondences from one Heisenberg cover.

All group-ring identities are over Z and proved by exhaustive multiplication
in the 54-element group. They imply odd-degree isogenies, and a coherent
identification on two-torsion, for the stated Hurwitz family. Identifying
this family with the native common-ball parent systems is a separate gate.
"""

from pathlib import Path
from itertools import product, permutations
from collections import defaultdict
import json

HERE = Path(__file__).resolve().parent
G = list(product(range(3), range(3), range(3), range(2)))
one = (0, 0, 0, 0)
t = (0, 0, 0, 1)
z = (0, 0, 1, 0)


def mul(x, y):
    a, b, c, e = x
    d, f, k, h = y
    sign = 1 if e == 0 else -1
    d *= sign
    f *= sign
    return ((a + d) % 3, (b + f) % 3, (c + k + a * f - b * d) % 3, (e + h) % 2)


def inv(x):
    return next(y for y in G if mul(x, y) == one and mul(y, x) == one)


def power(x, n):
    if n < 0:
        return power(inv(x), -n)
    q = one
    for _ in range(n):
        q = mul(q, x)
    return q


def ring(entries):
    d = defaultdict(int)
    for g, c in entries:
        d[g] += c
    return {g: c for g, c in d.items() if c}


def add(*terms):
    return ring((g, c) for a in terms for g, c in a.items())


def scale(a, c):
    return {g: c * k for g, k in a.items() if c * k}


def rm(a, b):
    return ring((mul(g, h), c * d) for g, c in a.items() for h, d in b.items())


def rp(*terms):
    a = {one: 1}
    for b in terms:
        a = rm(a, b)
    return a


def generated(gs):
    found = {one}
    queue = [one]
    for q in queue:
        for g in gs:
            v = mul(q, g)
            if v not in found:
                found.add(v)
                queue.append(v)
    return found


def genus_of_quotient(H, branches):
    # Right cosets gH, with the G monodromy acting on the left.
    unseen = set(G)
    cosets = []
    while unseen:
        g = min(unseen)
        c = {mul(g, h) for h in H}
        cosets.append(c)
        unseen -= c
    pos = {g: i for i, c in enumerate(cosets) for g in c}
    defects = []
    for branch in branches:
        perm = [pos[mul(branch, min(c))] for c in cosets]
        todo = set(range(len(cosets)))
        cycles = []
        while todo:
            k = min(todo)
            cy = []
            while k not in cy:
                cy.append(k)
                todo.remove(k)
                k = perm[k]
            assert k == cy[0]
            cycles.append(cy)
        defects.append(len(cosets) - len(cycles))
    twice = -2 * len(cosets) + sum(defects)
    assert twice % 2 == 0
    return {"degree": len(cosets), "genus": 1 + twice // 2, "branch_defects": defects}


def main():
    assert len(G) == 54
    assert all(mul(mul(a, b), c) == mul(a, mul(b, c)) for a in G for b in G for c in G)
    assert power(z, 3) == one and power(t, 2) == one
    assert all(mul(z, x) == mul(x, z) for x in G)
    directions = [(1, 0), (0, 1), (1, 1), (1, 2)]
    U = []
    H = []
    E = []
    Q = []
    for a, b in directions:
        u = (a, b, 0, 0)
        us = generated([u])
        hs = generated([u, t])
        assert len(us) == 3 and len(hs) == 6
        U.append(us)
        H.append(hs)
        Q.append({x: 1 for x in us})
        E.append({x: 1 for x in hs})
    assert all(H[i] & H[j] == {one, t} for i in range(4) for j in range(i))
    # The integer central projector numerator. It kills trivial C3
    # characters and is three times identity on the two nontrivial ones.
    chi = ring([(one, 2), (z, -1), (power(z, 2), -1)])
    theta = ring([(one, 1), (z, 2)])
    pair_identities = []
    for i, j in permutations(range(4), 2):
        residual = rp(add(rm(Q[i], Q[j]), {one: -3}), E[i], chi)
        assert residual == {}, (i, j, residual)
        pair_identities.append(
            {"from": i, "to": j, "composition": "[3]", "integer_group_ring_residual_terms": 0}
        )
    triangle_identities = []
    for i, j, k in permutations(range(4), 3):
        left = rp(Q[k], Q[j], E[i], chi)
        direct = rp(theta, Q[k], E[i], chi)
        signs = [s for s in (1, -1) if left == scale(direct, s)]
        assert len(signs) == 1, (i, j, k)
        triangle_identities.append(
            {
                "i": i,
                "j": j,
                "k": k,
                "central_multiplier": ("+" if signs[0] > 0 else "-") + "(1+2*z)",
            }
        )
    # The marked plane already used in the twelve-point Hurwitz chart.
    colors1 = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]
    colors2 = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0]
    branches = [(a, b, 0, 1) for a, b in zip(colors1, colors2)]
    assert all(power(b, 2) == one and b != one for b in branches)
    branch_product = one
    for b in branches:
        branch_product = mul(branch_product, b)
    assert branch_product == one
    assert generated(branches) == set(G)
    zgroup = generated([z])
    z_genus = genus_of_quotient({one}, branches)
    y_genus = genus_of_quotient({one, t}, branches)
    assert z_genus["genus"] == 109 and y_genus["genus"] == 46
    quotients = []
    for i, h in enumerate(H):
        zh = generated(list(h) + [z])
        assert len(zh) == 18
        dg = genus_of_quotient(h, branches)
        cg = genus_of_quotient(zh, branches)
        assert dg["degree"] == 9 and dg["genus"] == 10
        assert cg["degree"] == 3 and cg["genus"] == 4
        assert 2 * dg["genus"] - 2 == 3 * (2 * cg["genus"] - 2)
        quotients.append(
            {
                "line": directions[i],
                "D": dg,
                "C": cg,
                "D_to_C_degree": 3,
                "D_to_C_unramified": True,
                "Prym_dimension": dg["genus"] - cg["genus"],
            }
        )
    out = {
        "verified": True,
        "scope": "A genuine four-Prym odd-correspondence construction for the stated Heisenberg Hurwitz family. Its identification with either native ball-parent representation is NOT asserted.",
        "group_order": 54,
        "multiplication": "(v,c,e)*(w,d,f)=(v+(-1)^e*w,c+d+sympl(v,(-1)^e*w),e+f)",
        "associativity_checks": 54**3,
        "subgroup_orders": [len(h) for h in H],
        "pairwise_subgroup_intersection": "<t> of order 2",
        "branch_tuple": branches,
        "branch_tuple_product": one,
        "branch_tuple_generates_full_group": True,
        "cover_Z": z_genus,
        "common_quotient_Y": y_genus,
        "four_Prym_quotients": quotients,
        "correspondence": "Gamma_ij=(Y->D_j)_* (Y->D_i)^*: P_i -> P_j",
        "integer_pair_identities": pair_identities,
        "integer_triangle_identities": triangle_identities,
        "two_torsion_consequence": [
            "Gamma_ji Gamma_ij=[3], hence each Gamma_ij is an isomorphism on two-torsion.",
            "Gamma_jk Gamma_ij=+/- (1+2*z) Gamma_ik, hence Gamma_jk Gamma_ij=Gamma_ik on two-torsion.",
            "All correspondences commute with the marked central C3 deck action and are therefore F4-linear on Prym two-torsion.",
            "The construction uses quotient maps of one marked G-cover, so it is natural in the Hurwitz family and respects its monodromy.",
        ],
        "unproved_interface": "No Kondo/Deligne-Mostow period-map identification or actual full 4L1 parent comparison follows from the integer group-ring identities alone.",
    }
    (HERE / "prym_heisenberg_correspondence.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        json.dumps(
            {
                "verified": True,
                "genus_Z": 109,
                "genus_Y": 46,
                "genus_D": 10,
                "genus_C": 4,
                "Prym_dimension": 6,
                "pair_identities": len(pair_identities),
                "coherent_mod2_triangles": len(triangle_identities),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
