#!/usr/bin/env python3
"""Exact K_{3,3} pants / three square cycles / F4 Prym certificate.

No numerical linear algebra, no guessed group orders.  The optional --order
uses Schreier--Sims on the 693 isotropic projective points of F4^6.
The geometry requiring matching to the ball roots is stated in the companion
markdown report; this script certifies the specified topological model.
"""

from pathlib import Path
import argparse
import itertools
import json
import numpy as np

EDGES = [(i, j) for i in range(1, 4) for j in range(1, 4)]


def rank_mod(a, p):
    a = np.array(a, dtype=np.int64) % p
    rr = 0
    for j in range(a.shape[1]):
        ids = np.flatnonzero(a[rr:, j])
        if not len(ids):
            continue
        i = rr + int(ids[0])
        a[[rr, i]] = a[[i, rr]]
        a[rr] = a[rr] * pow(int(a[rr, j]), -1, p) % p
        for i in range(a.shape[0]):
            if i != rr and a[i, j]:
                a[i] = (a[i] - a[i, j] * a[rr]) % p
        rr += 1
        if rr == len(a):
            break
    return rr


def edge_chain(values):
    return np.array([values.get(e, 0) for e in EDGES], dtype=np.int64)


# All edges are oriented from row to column.
BOUNDARY = np.zeros((6, 9), dtype=np.int64)
for q, (i, j) in enumerate(EDGES):
    BOUNDARY[i - 1, q] = -1
    BOUNDARY[3 + j - 1, q] = 1

SQUARES = {
    "a": edge_chain({(1, 1): 1, (2, 1): -1, (2, 2): 1, (1, 2): -1}),
    "c1": edge_chain({(2, 2): 1, (3, 2): -1, (3, 3): 1, (2, 3): -1}),
    "c2": edge_chain({(1, 1): 1, (3, 1): -1, (3, 3): 1, (1, 3): -1}),
}
# Gauge: the first row and first column (a spanning tree) have coefficient 0.
# The actual all-plus lattice marking, as identified by the independent
# discriminant-code audit: eta = delta_e13 - delta_d1 = delta_32-delta_23.
# Orient necks so that their intersection with row->column paths is +1.
ETA = edge_chain({(2, 3): -1, (3, 2): 1})
# Follow a: m11 -> m22 through row1,col2;
# c1: m22 -> m33 through row2,col3;
# c2: m33 -> m11 through row3,col1.
XI = edge_chain({(1, 1): -1, (1, 2): 1, (2, 2): -1, (2, 3): 1, (3, 3): -1, (3, 1): 1})

NODE_LABELS = {
    (1, 1): "b2",
    (1, 2): "s",
    (1, 3): "e23",
    (2, 1): "b3",
    (2, 2): "b1",
    (2, 3): "d1",
    (3, 1): "d2",
    (3, 2): "e13",
    (3, 3): "e12",
}
LABELS = ["a", "b1", "c1", "d1", "b2", "c2", "d2", "b3", "s", "e12", "e13", "e23"]

# F4 = F2[w]/(w²+w+1); 0,1,w,w² are 0,1,2,3.
MUL = np.array([[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]], dtype=np.uint8)
BAR = np.array([0, 1, 3, 2], dtype=np.uint8)
INV = np.array([0, 1, 3, 2], dtype=np.uint8)


def mm(a, b):
    return np.bitwise_xor.reduce(MUL[a[:, :, None], b[None, :, :]], axis=1)


def mpow(a, n):
    out = np.eye(len(a), dtype=np.uint8)
    while n:
        if n & 1:
            out = mm(out, a)
        a = mm(a, a)
        n >>= 1
    return out


J = np.zeros((6, 6), dtype=np.uint8)
J[:3, 3:] = J[3:, :3] = np.eye(3, dtype=np.uint8)


def prym_model(gamma):
    ee = np.eye(6, dtype=np.uint8)
    ea, eb, ec, fa, fb, fc = ee
    v = {
        "a": ea,
        "c1": eb,
        "c2": ec,
        "s": fa,
        "b3": fa,
        "d1": fb,
        "e13": fb,
        "d2": fc,
        "e23": fc,
        "b1": fa ^ fb,
        "b2": fa ^ fc,
        "e12": fb ^ MUL[gamma, fc],
    }
    ident = np.eye(6, dtype=np.uint8)
    mats = {}
    for label, z in v.items():
        cov = mm(BAR[z][None, :], J)[0]
        assert np.bitwise_xor.reduce(MUL[z, cov]) == 0
        mats[label] = ident ^ MUL[z[:, None], cov[None, :]]
        assert np.array_equal(mm(mats[label], mats[label]), ident)
        assert np.array_equal(mm(mm(BAR[mats[label]].T, J), mats[label]), J)
    return v, mats


def iso_points():
    ans = []
    for vv in itertools.product(range(4), repeat=6):
        if not any(vv):
            continue
        first = next(x for x in vv if x)
        if first != 1:
            continue
        v = np.array(vv, dtype=np.uint8)
        if np.bitwise_xor.reduce(MUL[BAR[v], mm(J, v[:, None])[:, 0]]) == 0:
            ans.append(v)
    assert len(ans) == 693
    return np.array(ans)


def projective_order(mats):
    from sympy.combinatorics import Permutation, PermutationGroup

    pts = iso_points()
    lookup = {tuple(v): i for i, v in enumerate(pts)}
    perms = []
    for mat in mats.values():
        im = mm(mat, pts.T).T
        first = im[np.arange(len(im)), (im != 0).argmax(axis=1)]
        im = MUL[INV[first, None], im]
        perms.append(Permutation([lookup[tuple(v)] for v in im]))
    return int(PermutationGroup(perms).order())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", action="store_true")
    opts = ap.parse_args()
    sq = np.array(list(SQUARES.values()))
    assert np.all(BOUNDARY @ sq.T == 0)
    assert np.all(BOUNDARY @ XI == 0)
    assert np.all(sq @ ETA == 0)
    assert int(XI @ ETA) == -1
    assert rank_mod(BOUNDARY, 3) == 5
    assert rank_mod(sq, 3) == 3
    assert rank_mod(np.vstack([sq, XI]), 3) == 4
    # Modulo graph coboundaries, the simultaneous annihilator of the three
    # square cycles has dimension 9-5-3=1 and ETA spans it.
    assert rank_mod(np.vstack([BOUNDARY, ETA]), 3) == 6
    adjacency = set()
    for black, cycle in SQUARES.items():
        assert np.count_nonzero(cycle) == 4
        for e, coeff in zip(EDGES, cycle):
            if coeff:
                adjacency.add(frozenset([black, NODE_LABELS[e]]))
    assert len(adjacency) == 12
    overlaps = {
        f"{a},{b}": [
            NODE_LABELS[e] for e, ca, cb in zip(EDGES, SQUARES[a], SQUARES[b]) if ca and cb
        ]
        for a, b in itertools.combinations(SQUARES, 2)
    }
    assert all(len(x) == 1 for x in overlaps.values())
    # At each of six pants there are exactly two square seams. They have one
    # common cuff and one distinct endpoint each; cutting the two seams gives
    # a disk. Gluing the nine pairs of cuffs gives a closed genus-four surface.
    seams = {}
    for vert in range(6):
        incident = set(np.flatnonzero(BOUNDARY[vert]))
        sv = {lab: sorted(incident & set(np.flatnonzero(cyc))) for lab, cyc in SQUARES.items()}
        sv = {lab: es for lab, es in sv.items() if es}
        assert len(sv) == 2 and all(len(es) == 2 for es in sv.values())
        a, b = list(sv.values())
        assert len(set(a) & set(b)) == 1
        assert set(a) | set(b) == incident
        seams[str(vert)] = {lab: [NODE_LABELS[EDGES[e]] for e in es] for lab, es in sv.items()}

    data = {
        "edge_orientation": "row to column",
        "edges": EDGES,
        "node_labels": {f"{i}{j}": lab for (i, j), lab in NODE_LABELS.items()},
        "squares": {a: b.tolist() for a, b in SQUARES.items()},
        "eta": ETA.tolist(),
        "xi": XI.tolist(),
        "eta_xi": int(ETA @ XI),
        "graph_cycle_rank": 4,
        "square_rank_F3": 3,
        "annihilator_mod_coboundaries_dimension": 1,
        "square_pair_shared_cuffs": overlaps,
        "pants_seams": seams,
        "closed_surface_genus": 4,
        "complement_disks": 6,
        "models": [],
    }
    witness = [
        "e12",
        "a",
        "c2",
        "d1",
        "b2",
        "d1",
        "b2",
        "b1",
        "e12",
        "e12",
        "b2",
        "c2",
        "a",
        "c1",
        "b3",
        "e13",
        "b1",
        "s",
        "e13",
        "d1",
        "e12",
        "b3",
        "c2",
        "e12",
    ]
    for gamma in (1, 2, 3):
        vec, mats = prym_model(gamma)
        checks = 0
        for a, b in itertools.combinations(LABELS, 2):
            order = 3 if frozenset([a, b]) in adjacency else 2
            assert np.array_equal(mpow(mm(mats[a], mats[b]), order), np.eye(6, dtype=np.uint8))
            checks += 1
        w = np.eye(6, dtype=np.uint8)
        for lab in witness:
            w = mm(w, mats[lab])
        w11 = mpow(w, 2508226560)
        is11 = not np.array_equal(w11, np.eye(6, dtype=np.uint8)) and np.array_equal(
            mpow(w11, 11), np.eye(6, dtype=np.uint8)
        )
        assert is11 == (gamma != 1)
        row = {
            "gamma": gamma,
            "pair_relations_verified": checks,
            "vectors": {a: b.tolist() for a, b in vec.items()},
            "matrices": {a: b.tolist() for a, b in mats.items()},
            "word11": witness,
            "word11_power": 2508226560,
            "exact_order11": is11,
        }
        if opts.order:
            row["projective_group_order"] = projective_order(mats)
            assert row["projective_group_order"] == (1451520 if gamma == 1 else 9196830720)
        data["models"].append(row)
    # Independent labelled comparison, if the finite-model agent's certificate
    # is present. This is a literal permutation of the six basis vectors.
    reference = Path(__file__).parents[1] / "finite/parabolic_levi_certificate.json"
    if reference.exists():
        branches = json.loads(reference.read_text())["branches"]
        change = np.eye(6, dtype=np.uint8)[:, [2, 3, 5, 1, 0, 4]]
        data["finite_certificate_basis_change"] = change.tolist()
        for row in data["models"]:
            matches = []
            for branch in branches:
                if all(
                    np.array_equal(
                        change @ np.array(row["matrices"][lab]) @ change.T, np.array(mat)
                    )
                    for lab, mat in zip(branch["Levi_labels"], branch["Levi_matrices"])
                ):
                    matches.append(branch["branch"])
            row["finite_certificate_matched_branches"] = matches
            assert len(matches) == 1
    target = Path(__file__).with_suffix(".json")
    target.write_text(json.dumps(data, indent=2) + "\n")
    print(
        json.dumps({k: v for k, v in data.items() if k not in ["models", "pants_seams"]}, indent=2)
    )
    print(
        "Models:",
        [
            {k: v for k, v in a.items() if k not in ["vectors", "matrices", "word11"]}
            for a in data["models"]
        ],
    )
    print(target)


if __name__ == "__main__":
    main()
