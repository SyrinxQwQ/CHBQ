#!/usr/bin/env python3
"""Explicit six-dimensional unitary quotients of the calibrated Q222 diagram.

This is a finite representation certificate, not an identification of a
geometric Prym local system.  F4 is encoded by 0,1,w,1+w = 0,1,2,3.
"""

from itertools import combinations, product
from pathlib import Path
import json
import time
import numpy as np

MUL = np.array([[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]], dtype=np.uint8)
BAR = np.array([0, 1, 3, 2], dtype=np.uint8)
I = np.eye(6, dtype=np.uint8)
J = np.zeros((6, 6), dtype=np.uint8)
J[:3, 3:] = J[3:, :3] = np.eye(3, dtype=np.uint8)
LABELS = ["a", "b", "c", "d", "e", "f", "ap", "cp", "ep"]
EDGES = {
    frozenset(p)
    for p in [
        ("a", "b"),
        ("b", "c"),
        ("c", "d"),
        ("d", "e"),
        ("e", "f"),
        ("f", "a"),
        ("a", "ap"),
        ("c", "cp"),
        ("e", "ep"),
    ]
}


def mm(a, b):
    return np.bitwise_xor.reduce(MUL[a[:, :, None], b[None, :, :]], axis=1)


def mv(a, b):
    return np.bitwise_xor.reduce(MUL[a, b[None, :]], axis=1)


def inner(a, b):
    return int(np.bitwise_xor.reduce(MUL[BAR[a], mv(J, b)]))


def rank(a):
    a = np.array(a, dtype=np.uint8, copy=True)
    r = 0
    for c in range(a.shape[1]):
        p = next((p for p in range(r, len(a)) if a[p, c]), None)
        if p is None:
            continue
        a[[p, r]] = a[[r, p]]
        a[r] = MUL[BAR[a[r, c]], a[r]]
        for k in range(len(a)):
            if k != r and a[k, c]:
                a[k] ^= MUL[a[k, c], a[r]]
        r += 1
        if r == len(a):
            break
    return r


def conjugate(w, v):
    return list(reversed(v)) + w + v


def words():
    aa = conjugate(["a"], ["ap", "b", "f", "a"])
    cc = conjugate(["c"], ["cp", "d", "b", "c"])
    ce = conjugate(cc, ["e", "ep", "d", "e"])
    ca = conjugate(cc, ["a", "ap", "b", "a"])
    return {
        "V": ["a", "d", "b", "e", "c", "f"] * 4,
        "r": (ce + aa) * 4,
        "R": (ce + ca) * 2,
        "z1": ["c", "cp", "b", "d", "a", "e", "ep"] * 9,
        "z2": ["c", "cp", "b", "d", "e", "a", "ap"] * 9,
        "z3": ["e", "ep", "d", "f", "c", "a", "ap"] * 9,
        "ma": ["a", "ap", "f", "b", "c", "d"] * 5,
        "me": ["e", "ep", "d", "f", "a", "b"] * 5,
        "mc": ["c", "cp", "b", "d", "e", "f"] * 5,
    }


def build(phase):
    v = {"a": I[:, 0], "c": I[:, 1], "e": I[:, 2], "ap": I[:, 3], "cp": I[:, 4], "ep": I[:, 5]}
    v.update(b=v["ap"] ^ v["cp"], d=v["cp"] ^ v["ep"], f=MUL[phase, v["ap"]] ^ v["ep"])
    mats = {x: I ^ MUL[u[:, None], mv(J, BAR[u])[None, :]] for x, u in v.items()}
    for x, u in v.items():
        assert inner(u, u) == 0
        assert np.array_equal(mm(mats[x], mats[x]), I)
        assert np.array_equal(mm(mm(BAR[mats[x]].T, J), mats[x]), J)
    for x, y in combinations(LABELS, 2):
        p = mm(mats[x], mats[y])
        q = I.copy()
        order = 3 if frozenset((x, y)) in EDGES else 2
        for k in range(order):
            q = mm(q, p)
        assert np.array_equal(q, I), (phase, x, y)

    def evaluate(w):
        ans = I.copy()
        for x in w:
            ans = mm(ans, mats[x])
        return ans

    relations = {x: bool(np.array_equal(evaluate(w), I)) for x, w in words().items()}
    projective_relations = {}
    for x, w in words().items():
        a = evaluate(w)
        scalars = [s for s in (1, 2, 3) if np.array_equal(a, MUL[s, I])]
        projective_relations[x] = {
            "is_scalar": bool(scalars),
            "scalar": scalars[0] if scalars else None,
        }
    dependent = []
    for xyz in combinations(LABELS, 3):
        if any(inner(v[x], v[y]) for x, y in combinations(xyz, 2)):
            continue
        if rank(np.array([v[x] for x in xyz])) != 2:
            continue
        rel = []
        for p, q in product(range(1, 4), repeat=2):
            if np.array_equal(
                v[xyz[0]] ^ MUL[p, v[xyz[1]]] ^ MUL[q, v[xyz[2]]], np.zeros(6, dtype=np.uint8)
            ):
                rel.append([1, p, q])
        elements = []
        for mask in range(8):
            a = I.copy()
            for j, x in enumerate(xyz):
                if mask >> j & 1:
                    a = mm(a, mats[x])
            elements.append(a.tobytes())
        dependent.append(
            {
                "letters": list(xyz),
                "relation_coefficients": rel,
                "transvection_subgroup_order": len(set(elements)),
            }
        )
    return {
        "phase": phase,
        "vectors": {x: u.tolist() for x, u in v.items()},
        "matrices": {x: m.tolist() for x, m in mats.items()},
        "coxeter_relations_passed": True,
        "extra_relations": relations,
        "projective_extra_relations": projective_relations,
        "orthogonal_dependent_triples": dependent,
    }


def projective_group_order(model):
    from sympy.combinatorics import Permutation, PermutationGroup

    def canonical(v):
        first = next(int(x) for x in v if x)
        return tuple(int(x) for x in MUL[BAR[first], v])

    points = set()
    for raw in product(range(4), repeat=6):
        if not any(raw):
            continue
        v = np.array(raw, dtype=np.uint8)
        if inner(v, v) == 0:
            points.add(canonical(v))
    points = sorted(points)
    lookup = {p: i for i, p in enumerate(points)}
    assert len(points) == 693
    matrices = {x: np.array(a, dtype=np.uint8) for x, a in model["matrices"].items()}
    perms = [
        Permutation(
            [lookup[canonical(mv(matrices[x], np.array(p, dtype=np.uint8)))] for p in points]
        )
        for x in LABELS
    ]
    group = PermutationGroup(perms)
    order = int(group.order())
    assert order == 9196830720
    return {
        "isotropic_points": len(points),
        "exact_permutation_group_order": order,
        "method": "SymPy exact Schreier-Sims",
        "PSU6_2_order": 9196830720,
        "equals_PSU6_2": True,
    }


def omitted_leaf_candidates(model):
    """Exhaust all 693 unitary transvections, using only pair incidence."""
    vectors = {x: np.array(v, dtype=np.uint8) for x, v in model["vectors"].items()}
    points = []
    for raw in product(range(4), repeat=6):
        if not any(raw) or next(x for x in raw if x) != 1:
            continue
        v = np.array(raw, dtype=np.uint8)
        if inner(v, v) == 0:
            points.append(v)
    assert len(points) == 693
    output = []
    for name, neighbor, paired in [("L0", "a", "ap"), ("L7", "c", "cp"), ("L2", "e", "ep")]:
        candidates = [
            u for u in points if all(bool(inner(u, vectors[x])) == (x == neighbor) for x in LABELS)
        ]
        assert len(candidates) == 1
        assert np.array_equal(candidates[0], vectors[paired])
        output.append(
            {
                "omitted_leaf": name,
                "only_neighbor": neighbor,
                "candidate_count": len(candidates),
                "candidate_vector": candidates[0].tolist(),
                "same_linear_transvection_as": paired,
            }
        )
    return output


def main():
    started = time.perf_counter()
    models = [build(phase) for phase in (1, 2, 3)]
    for m in models[1:]:
        assert all(v["is_scalar"] for v in m["projective_extra_relations"].values())
    # The Frobenius automorphism exchanges phases 2 and 3, so one order
    # computation suffices.  This is exact, not a random sampling bound.
    order = projective_group_order(models[1])
    report = {
        "scope": "Finite unitary quotient only; actual geometric Prym identification remains an explicit separate obligation.",
        "field": "F4 with w^2+w+1=0",
        "hermitian_gram": J.tolist(),
        "models": models,
        "phase_2_projective_group": order,
        "omitted_leaf_reconstruction": omitted_leaf_candidates(models[1]),
        "elapsed_seconds": time.perf_counter() - started,
    }
    Path(__file__).with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    for m in models:
        print(
            json.dumps(
                {
                    k: m[k]
                    for k in ["phase", "projective_extra_relations", "orthogonal_dependent_triples"]
                }
            )
        )
    print(json.dumps(order))


if __name__ == "__main__":
    main()
