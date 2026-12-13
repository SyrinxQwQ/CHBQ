#!/usr/bin/env python3
"""Actual Schreier dictionary from a marked Heisenberg cover to Prym eta.

Every matrix is over F3.  The 3-sheet curve has one vertex per sheet,
one edge per (sheet, branch), and the fixed/two-cycle/product faces.
The cochain is derived from explicit coset representatives in G54.
"""

from pathlib import Path
from itertools import product
import json, time
import numpy as np
import prym_heisenberg_correspondence as H

HERE = Path(__file__).resolve().parent


def rref(A):
    A = np.array(A, dtype=np.int64).copy() % 3
    row = 0
    piv = []
    for col in range(A.shape[1]):
        hit = next((i for i in range(row, A.shape[0]) if A[i, col]), None)
        if hit is None:
            continue
        A[[row, hit]] = A[[hit, row]]
        A[row] = A[row] * pow(int(A[row, col]), -1, 3) % 3
        for i in range(A.shape[0]):
            if i != row and A[i, col]:
                A[i] = (A[i] - A[i, col] * A[row]) % 3
        piv.append(col)
        row += 1
        if row == A.shape[0]:
            break
    return A, piv


def rank(A):
    return len(rref(A)[1])


def kernel(A):
    R, piv = rref(A)
    free = [i for i in range(R.shape[1]) if i not in piv]
    out = np.zeros((R.shape[1], len(free)), dtype=np.int64)
    for k, j in enumerate(free):
        out[j, k] = 1
        for i, p in enumerate(piv):
            out[p, k] = -R[i, j] % 3
    assert not np.any(np.asarray(A) @ out % 3)
    return out


def extend_columns(base, columns, wanted):
    result = np.array(base, dtype=np.int64).copy()
    r = rank(result)
    for v in columns.T:
        test = np.column_stack([result, v])
        rr = rank(test)
        if rr > r:
            result = test
            r = rr
        if r == wanted:
            break
    assert r == wanted
    return result


def main():
    start = time.perf_counter()
    a = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.int64)
    b0 = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0], dtype=np.int64)
    n = 12
    s = np.array([1 if i % 2 == 0 else 2 for i in range(n)], dtype=np.int64)
    assert s @ a % 3 == 0 and len(set(a)) > 1
    Omega = np.zeros((n, n), dtype=np.int64)
    for j in range(n):
        for i in range(j + 1, n):
            Omega[j, i] = s[j] * s[i] % 3
            Omega[i, j] = -Omega[j, i] % 3
    assert not np.any((Omega + Omega.T) % 3)
    edges = [(q, i) for q in range(3) for i in range(n)]
    index = {v: k for k, v in enumerate(edges)}
    B1 = np.zeros((3, 36), dtype=np.int64)
    eta = np.zeros((36, 12), dtype=np.int64)
    for k, (q, i) in enumerate(edges):
        qp = int((a[i] - q) % 3)
        B1[q, k] -= 1
        B1[qp, k] += 1
        eta[k, i] = (2 * q - a[i]) % 3
    B1 %= 3
    faces = []
    face_labels = []
    for i in range(n):
        fixed = int(2 * a[i] % 3)
        v = np.zeros(36, dtype=np.int64)
        v[index[fixed, i]] = 1
        faces.append(v)
        face_labels.append({"kind": "fixed-sheet branch disc", "branch": i, "sheet": fixed})
        qs = [q for q in range(3) if q != fixed]
        v = np.zeros(36, dtype=np.int64)
        for q in qs:
            v[index[q, i]] = 1
        faces.append(v)
        face_labels.append({"kind": "two-cycle branch disc", "branch": i, "sheets": qs})
    for q0 in range(3):
        q = q0
        v = np.zeros(36, dtype=np.int64)
        walk = []
        for i in range(n):
            v[index[q, i]] += 1
            walk.append([q, i])
            q = int((a[i] - q) % 3)
        assert q == q0
        faces.append(v)
        face_labels.append({"kind": "product disc", "initial_sheet": q0, "walk": walk})
    B2 = np.stack(faces, axis=1) % 3
    assert not np.any(B1 @ B2 % 3)
    assert rank(B1) == 2 and rank(B2) == 26
    assert 36 - rank(B1) - rank(B2) == 8
    face_eta = B2.T @ eta % 3
    assert not np.any(face_eta[:24])
    constraints = np.stack([s, a @ Omega % 3])
    assert rank(constraints) == 2
    for q0 in range(3):
        assert np.array_equal(face_eta[24 + q0], (2 * q0 * s - a @ Omega) % 3)
    closed_b = kernel(constraints)
    assert closed_b.shape == (12, 10)
    assert not np.any(face_eta @ closed_b % 3)
    # Every cochain satisfying the 24 local branch-face conditions has
    # the displayed eta_b form: one free value for each branch pair.
    assert rank(eta) == 12 and rank(B2[:, :24]) == 24
    assert rank(eta @ closed_b) == 10
    # The two coboundaries have explicit polynomial primitives on F3.
    one = np.ones(12, dtype=np.int64)
    qvals = np.arange(3, dtype=np.int64)
    assert np.array_equal(eta @ one % 3, B1.T @ (-qvals) % 3)
    assert np.array_equal(eta @ a % 3, B1.T @ (-qvals * qvals) % 3)
    assert rank(np.column_stack([one, a])) == 2
    assert rank(np.column_stack([eta @ closed_b % 3, B1.T])) == 10
    # Explicit integral coset representatives prove the cochain formula,
    # rather than identifying two spaces by their dimensions.
    schreier = []
    for ai, bi, q in product(range(3), repeat=3):
        branch = (ai, bi, 0, 1)
        Rq = (q, 0, 0, 0)
        qp = (ai - q) % 3
        Rqp = (qp, 0, 0, 0)
        correction = H.mul(H.inv(Rqp), H.mul(branch, Rq))
        expected = (0, bi, bi * (2 * q - ai) % 3, 1)
        assert correction == expected
        schreier.append({"a": ai, "b": bi, "q": q, "next_q": qp, "Schreier_element": correction})
    # H1 basis represented by actual cellular cycles, modulo all faces.
    cycles = kernel(B1)
    _, piv = rref(B2)
    boundaries = B2[:, piv]
    allcycles = extend_columns(boundaries, cycles, 34)
    homology = allcycles[:, 26:]
    assert homology.shape == (36, 8)
    b_basis = extend_columns(np.column_stack([one, a]), closed_b, 10)
    cohom_values = homology.T @ eta @ b_basis % 3
    assert not np.any(cohom_values[:, :2]) and rank(cohom_values[:, 2:]) == 8
    # The sphere-color symplectic quotient and its relative a-perp space.
    color_cycles = kernel(s[None, :])
    form = color_cycles.T @ Omega @ color_cycles % 3
    assert color_cycles.shape == (12, 11) and rank(form) == 10
    assert not np.any(color_cycles.T @ Omega @ one % 3)
    assert rank(b_basis.T @ Omega @ b_basis % 3) == 8
    assert not np.any(constraints @ b0 % 3)
    eta0 = eta @ b0 % 3
    assert np.any(homology.T @ eta0 % 3)
    # The literal nine-sheet étale cover represented by eta0.
    sheets = list(product(range(3), repeat=2))
    sp = {v: i for i, v in enumerate(sheets)}
    perms = []
    for i in range(12):
        p = [
            sp[((int(a[i]) - q) % 3, (c + int(b0[i]) * (2 * q - int(a[i]))) % 3)] for q, c in sheets
        ]
        assert all(p[p[j]] == j for j in range(9))
        assert sum(p[j] == j for j in range(9)) == 3
        perms.append(p)
    final = list(range(9))
    for p in perms:
        final = [p[x] for x in final]
    assert final == list(range(9))
    reached = {0}
    todo = [0]
    for v in todo:
        for p in perms:
            w = p[v]
            if w not in reached:
                reached.add(w)
                todo.append(w)
    assert len(reached) == 9
    branches = [(int(x), int(y), 0, 1) for x, y in zip(a, b0)]
    assert H.generated(branches) == set(H.G)
    total = H.one
    for x in branches:
        total = H.mul(total, x)
    assert total == H.one
    out = {
        "verified": True,
        "coefficient_field": "F3",
        "a_colors": a.tolist(),
        "b_colors_example": b0.tolist(),
        "edge_order": edges,
        "boundary_1": B1.tolist(),
        "boundary_2": B2.tolist(),
        "faces": face_labels,
        "chain_dimensions": [3, 36, 27],
        "boundary_ranks": [2, 26],
        "curve_genus": 4,
        "H1_dimension": 8,
        "eta_cochain_matrix": eta.tolist(),
        "eta_formula": "eta_b(edge(q,i))=b_i*(2*q-a_i)",
        "Schreier_representatives": "R_q=(q,0,0,0); H=< (0,1,0,0),t >; K=<H,z>",
        "all_27_Schreier_checks": schreier,
        "alternating_color_form": Omega.tolist(),
        "closed_b_constraints": constraints.tolist(),
        "product_face_formula": "eta_b(product_face(q))=2*q*translation(b)-central_product(a,b)",
        "closed_b_dimension": 10,
        "cochain_map_rank": 12,
        "closed_cochain_rank": 10,
        "kernel_in_cohomology_basis": [one.tolist(), a.tolist()],
        "kernel_primitives": ["-q", "-q^2"],
        "homology_cycle_basis": homology.tolist(),
        "b_basis_first_two_are_kernel": b_basis.tolist(),
        "cohomology_evaluation_matrix": cohom_values.tolist(),
        "induced_map_rank": 8,
        "color_space_kernel_translation_dimension": 11,
        "color_space_alternating_rank": 10,
        "a_perp_quotient_alternating_rank": 8,
        "example_eta_values": eta0.tolist(),
        "example_H1_pairings": (homology.T @ eta0 % 3).tolist(),
        "nine_sheet_branch_permutations": perms,
        "nine_sheet_action_transitive": True,
        "nine_sheet_branch_product_identity": True,
        "genus_of_etale_cover": 10,
        "nine_sheet_cover_unramified_over_three_sheet_curve": True,
        "literal_G54_branch_tuple_generates_order": 54,
        "dictionary": "b modulo span(1,a), with translation(b)=central(a,b)=0, maps naturally and bijectively to H1(C,F3)^dual via eta_b. A nonzero line gives a connected etale cyclic triple cover, up to deck inversion.",
        "scope": "A literal cellular and Schreier dictionary for the marked branched-cover family. No arithmetic Kondo-to-DM identification or affine parent-cover comparison is inferred.",
        "elapsed_seconds": round(time.perf_counter() - start, 4),
    }
    (HERE / "prym_heisenberg_cellular_dictionary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: out[k]
                for k in [
                    "verified",
                    "boundary_ranks",
                    "H1_dimension",
                    "induced_map_rank",
                    "closed_b_dimension",
                    "genus_of_etale_cover",
                    "literal_G54_branch_tuple_generates_order",
                    "elapsed_seconds",
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
