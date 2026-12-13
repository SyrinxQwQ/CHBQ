#!/usr/bin/env python3
"""Actual cellular odd-degree trace maps for Y=Z/<t> -> D_i=Z/H_i.

Every homology map comes from maps of the marked branched covers.  The
mod-2 computation includes the entire chi part of H1(Y), not a rational
t-plus summand transplanted to characteristic two.
"""

from pathlib import Path
from itertools import combinations
import json, time
import numpy as np
import prym_heisenberg_correspondence as H

HERE = Path(__file__).resolve().parent
MUL = np.array([[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]], dtype=np.uint8)
INV = np.array([0, 1, 3, 2], dtype=np.uint8)


def mm(a, b):
    a0, a1 = a & 1, a >> 1
    b0, b1 = b & 1, b >> 1
    c0 = a0 @ b0
    c1 = a1 @ b1
    cs = (a0 ^ a1) @ (b0 ^ b1)
    return ((c0 ^ c1) & 1) | (((cs ^ c0) & 1) << 1)


def rref(a):
    a = a.copy()
    piv = []
    for j in range(a.shape[1]):
        hits = np.flatnonzero(a[len(piv) :, j])
        if not len(hits):
            continue
        k = len(piv) + int(hits[0])
        a[[k, len(piv)]] = a[[len(piv), k]]
        a[len(piv)] = MUL[INV[a[len(piv), j]], a[len(piv)]]
        coeff = a[:, j].copy()
        coeff[len(piv)] = 0
        a ^= MUL[coeff[:, None], a[len(piv), None, :]]
        piv.append(j)
        if len(piv) == a.shape[0]:
            break
    return a, piv


def rank(a):
    return len(rref(a)[1])


def kernel(a):
    red, piv = rref(a)
    free = [j for j in range(a.shape[1]) if j not in piv]
    out = np.zeros((a.shape[1], len(free)), dtype=np.uint8)
    out[free, np.arange(len(free))] = 1
    for i, j in enumerate(piv):
        out[j] = red[i, free]
    assert not mm(a, out).any()
    return out


def left_inverse(a):
    _, rows = rref(a.T)
    n = a.shape[1]
    assert len(rows) == n
    red, piv = rref(np.column_stack([a[rows], np.eye(n, dtype=np.uint8)]))
    assert piv[:n] == list(range(n))
    out = np.zeros((n, a.shape[0]), dtype=np.uint8)
    out[:, rows] = red[:, n:]
    assert np.array_equal(mm(out, a), np.eye(n, dtype=np.uint8))
    return out


def cosets(subgroup):
    remaining = set(H.G)
    out = []
    while remaining:
        g = min(remaining)
        c = {H.mul(g, h) for h in subgroup}
        remaining -= c
        out.append(c)
    return out, {g: i for i, c in enumerate(out) for g in c}


def complex_for(subgroup, branches):
    cs, lookup = cosets(subgroup)
    n = len(cs)
    reps = [min(c) for c in cs]
    perms = [[lookup[H.mul(b, g)] for g in reps] for b in branches]
    B1 = np.zeros((n, 12 * n), dtype=np.uint8)
    faces = []
    for i, p in enumerate(perms):
        for q in range(n):
            B1[q, 12 * q + i] ^= 1
            B1[p[q], 12 * q + i] ^= 1
        remaining = set(range(n))
        while remaining:
            q = min(remaining)
            v = np.zeros(12 * n, dtype=np.uint8)
            while q in remaining:
                remaining.remove(q)
                v[12 * q + i] ^= 1
                q = p[q]
            faces.append(v)
    for q0 in range(n):
        q = q0
        v = np.zeros(12 * n, dtype=np.uint8)
        for i, p in enumerate(perms):
            v[12 * q + i] ^= 1
            q = p[q]
        assert q == q0
        faces.append(v)
    B2 = np.stack(faces, axis=1)
    assert not mm(B1, B2).any()
    _, piv = rref(B2)
    boundary = B2[:, piv]
    cycles = kernel(B1)
    total = np.column_stack([boundary, cycles])
    _, piv = rref(total)
    assert piv[: boundary.shape[1]] == list(range(boundary.shape[1]))
    full = total[:, piv]
    hb = full[:, boundary.shape[1] :]
    quotient = left_inverse(full)[boundary.shape[1] :]
    assert np.array_equal(mm(quotient, hb), np.eye(hb.shape[1], dtype=np.uint8))
    zperm = [lookup[H.mul(H.z, g)] for g in reps]
    zedges = np.zeros((12 * n, 12 * n), dtype=np.uint8)
    for q in range(n):
        for i in range(12):
            zedges[12 * zperm[q] + i, 12 * q + i] = 1
    zhom = mm(quotient, mm(zedges, hb))
    dim = len(zhom)
    assert np.array_equal(mm(zhom, mm(zhom, zhom)), np.eye(dim, dtype=np.uint8))
    chi = kernel(zhom ^ MUL[2, np.eye(dim, dtype=np.uint8)])
    chil = left_inverse(chi)
    return {
        "cosets": cs,
        "lookup": lookup,
        "reps": reps,
        "B1": B1,
        "B2": B2,
        "homology_basis": hb,
        "homology_quotient": quotient,
        "deck": zhom,
        "chi_basis": chi,
        "chi_left_inverse": chil,
        "dimension": dim,
        "ranks": [rank(B1), rank(B2)],
    }


def map_between(Y, D):
    n = len(Y["cosets"])
    m = len(D["cosets"])
    collapse = [D["lookup"][g] for g in Y["reps"]]
    edge = np.zeros((12 * m, 12 * n), dtype=np.uint8)
    for q in range(n):
        for i in range(12):
            edge[12 * collapse[q] + i, 12 * q + i] = 1
    assert not mm(D["homology_quotient"], mm(edge, Y["B2"])).any()
    assert not mm(Y["homology_quotient"], mm(edge.T, D["B2"])).any()
    assert not mm(D["B1"], mm(edge, Y["homology_basis"])).any()
    assert not mm(Y["B1"], mm(edge.T, D["homology_basis"])).any()
    push = mm(D["homology_quotient"], mm(edge, Y["homology_basis"]))
    pull = mm(Y["homology_quotient"], mm(edge.T, D["homology_basis"]))
    assert np.array_equal(mm(push, pull), np.eye(D["dimension"], dtype=np.uint8))
    p = mm(D["chi_left_inverse"], mm(push, Y["chi_basis"]))
    e = mm(Y["chi_left_inverse"], mm(pull, D["chi_basis"]))
    assert np.array_equal(mm(D["chi_basis"], p), mm(push, Y["chi_basis"]))
    assert np.array_equal(mm(Y["chi_basis"], e), mm(pull, D["chi_basis"]))
    assert np.array_equal(mm(p, e), np.eye(6, dtype=np.uint8))
    return p, e, collapse


def wedge3(a):
    rb = list(combinations(range(a.shape[0]), 3))
    cb = list(combinations(range(a.shape[1]), 3))
    ci = np.array(cb, dtype=int)
    out = np.zeros((len(rb), len(cb)), dtype=np.uint8)
    for k, (i, j, l) in enumerate(rb):
        for perm in [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]:
            out[k] ^= MUL[MUL[a[i, ci[:, perm[0]]], a[j, ci[:, perm[1]]]], a[l, ci[:, perm[2]]]]
    return out


def main():
    start = time.perf_counter()
    colors1 = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]
    colors2 = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0]
    branches = [(a, b, 0, 1) for a, b in zip(colors1, colors2)]
    Y = complex_for({H.one, H.t}, branches)
    assert Y["dimension"] == 92 and Y["chi_basis"].shape == (92, 30)
    D = []
    P = []
    E = []
    collapses = []
    directions = [(1, 0), (0, 1), (1, 1), (1, 2)]
    for a, b in directions:
        ds = complex_for(H.generated([(a, b, 0, 0), H.t]), branches)
        assert ds["dimension"] == 20 and ds["chi_basis"].shape == (20, 6)
        p, e, collapse = map_between(Y, ds)
        D.append(ds)
        P.append(p)
        E.append(e)
        collapses.append(collapse)
    Gamma = [[mm(P[j], E[i]) for j in range(4)] for i in range(4)]
    for i in range(4):
        for j in range(4):
            assert np.array_equal(mm(Gamma[j][i], Gamma[i][j]), np.eye(6, dtype=np.uint8))
            for k in range(4):
                assert np.array_equal(mm(Gamma[j][k], Gamma[i][j]), Gamma[i][k])
    # All maps now have the SAME target, namely the chi homology of D_0.
    L = [mm(Gamma[i][0], P[i]) for i in range(4)]
    for i in range(4):
        for j in range(4):
            assert np.array_equal(mm(L[i], E[j]), Gamma[j][0])
    W = [wedge3(li) for li in L]
    diffs = [rank(L[i] ^ L[0]) for i in range(4)]
    wdiffs = [rank(W[i] ^ W[0]) for i in range(4)]
    stacked_rank = rank(np.vstack(L))
    wstack = rank(np.vstack(W))
    flatten_rank = rank(np.stack([li.reshape(-1) for li in L]))
    common_image_rank = rank(np.column_stack(E))
    differences = np.vstack([L[i] ^ L[0] for i in range(1, 4)])
    difference_rank = rank(differences)
    exterior_difference_rank = rank(np.vstack([W[i] ^ W[0] for i in range(1, 4)]))
    B = L[1] ^ L[0]
    parameters = []
    for li in L:
        options = [u for u in range(4) if np.array_equal(li, L[0] ^ MUL[u, B])]
        assert len(options) == 1
        parameters.append(options[0])
    assert sorted(parameters) == list(range(4))
    assert not (L[0] ^ L[1] ^ L[2] ^ L[3]).any()
    # Exhibit one literal wedge of cellular homology basis vectors on
    # which the normalized odd trace maps fail to agree, if they do.
    witness = None
    for i in range(1, 4):
        hits = np.argwhere(W[i] ^ W[0])
        if len(hits):
            row, col = map(int, hits[0])
            triple = list(combinations(range(30), 3))[col]
            witness = {
                "comparison": [0, i],
                "chi_basis_triple": triple,
                "four_outputs": [wi[:, col].tolist() for wi in W],
                "first_differing_target_triple": list(combinations(range(6), 3))[row],
            }
            break
    out = {
        "verified": True,
        "field": "F4; omega=2",
        "branch_tuple": branches,
        "Y_cell_counts": [27, 324, Y["B2"].shape[1]],
        "Y_boundary_ranks": Y["ranks"],
        "Y_H1_dimension": 92,
        "Y_chi_dimension": 30,
        "D_cell_counts": [[len(d["cosets"]), d["B1"].shape[1], d["B2"].shape[1]] for d in D],
        "D_H1_dimensions": [d["dimension"] for d in D],
        "D_chi_dimensions": [6] * 4,
        "all_four_degree_three_push_pull_identities": True,
        "all_Gamma_pair_and_triangle_identities": True,
        "directions": directions,
        "Y_to_D_sheet_collapses": collapses,
        "normalized_trace_maps": [li.tolist() for li in L],
        "pullback_maps": [ei.tolist() for ei in E],
        "Gamma_ij": [[v.tolist() for v in row] for row in Gamma],
        "normalized_trace_pair_difference_ranks": diffs,
        "normalized_trace_joint_rank": stacked_rank,
        "normalized_trace_flattened_span_dimension": flatten_rank,
        "normalized_trace_common_difference_rank": difference_rank,
        "affine_pencil_formula": "L_i=A+lambda_i*B, with A=L_0 and B=L_1-L_0",
        "affine_pencil_parameters_F4": parameters,
        "Prym_pullbacks_joint_image_dimension": common_image_rank,
        "exterior_cube_pair_difference_ranks": wdiffs,
        "exterior_cube_joint_rank": wstack,
        "exterior_cube_total_difference_rank": exterior_difference_rank,
        "equality_subspace_codimension": exterior_difference_rank,
        "exterior_maps_agree_on_all_Y": all(x == 0 for x in wdiffs),
        "explicit_exterior_disagreement_witness": witness,
        "scope": "Literal cellular maps for the actual Y->D_i degree-three covers. They preserve the proven coherent Prym two-torsion comparison. They test, rather than assume, a proposed equality of the four exterior-cube trace maps on all of H1(Y)_chi. No actual Johnson value or parent affine class is asserted.",
        "elapsed_seconds": round(time.perf_counter() - start, 4),
    }
    np.savez_compressed(
        HERE / "prym_heisenberg_y_trace.npz",
        Y_homology_basis=Y["homology_basis"],
        Y_chi_basis=Y["chi_basis"],
        Y_boundary_1=Y["B1"],
        Y_boundary_2=Y["B2"],
        **{f"D{i}_homology_basis": d["homology_basis"] for i, d in enumerate(D)},
        **{f"D{i}_chi_basis": d["chi_basis"] for i, d in enumerate(D)},
    )
    (HERE / "prym_heisenberg_y_trace.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: out[k]
                for k in [
                    "verified",
                    "Y_chi_dimension",
                    "normalized_trace_pair_difference_ranks",
                    "normalized_trace_joint_rank",
                    "normalized_trace_flattened_span_dimension",
                    "normalized_trace_common_difference_rank",
                    "Prym_pullbacks_joint_image_dimension",
                    "affine_pencil_parameters_F4",
                    "exterior_cube_pair_difference_ranks",
                    "exterior_cube_joint_rank",
                    "exterior_cube_total_difference_rank",
                    "exterior_maps_agree_on_all_Y",
                    "elapsed_seconds",
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
