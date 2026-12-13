#!/usr/bin/env python3
"""Exact commutants for the actual five-normal orthogonal overlap.

The input matrices all have the same inherited HL source gauge.  No
canonical/actual matrix identification is made by their root labels.
This computes a linear centralizer algebra; its units are not automatically
elements of the finite parent group.
"""

from pathlib import Path
from itertools import product
import json, time
import numpy as np
import q222_unitary_six_model as q

HERE = Path(__file__).resolve().parent


def kernel(M):
    M = np.array(M, dtype=np.uint8, copy=True)
    piv = []
    r = 0
    for c in range(M.shape[1]):
        nz = np.flatnonzero(M[r:, c])
        if not len(nz):
            continue
        k = r + int(nz[0])
        M[[r, k]] = M[[k, r]]
        M[r] = q.MUL[q.BAR[M[r, c]], M[r]]
        nz = np.flatnonzero(M[:, c])
        nz = nz[nz != r]
        M[nz] ^= q.MUL[M[nz, c, None], M[r, None, :]]
        piv.append(c)
        r += 1
        if r == len(M):
            break
    free = [c for c in range(M.shape[1]) if c not in piv]
    N = np.zeros((M.shape[1], len(free)), dtype=np.uint8)
    for j, c in enumerate(free):
        N[c, j] = 1
        N[piv, j] = M[: len(piv), c]
    return N


def multiply(A, B):
    # Avoid cubic temporary arrays when one dimension is 729.
    C = np.zeros((A.shape[0], B.shape[1]), dtype=np.uint8)
    for k in range(A.shape[1]):
        C ^= q.MUL[A[:, k, None], B[k, None, :]]
    return C


def commutant(matrices):
    n = matrices[0].shape[0]
    B = np.eye(n * n, dtype=np.uint8)
    dims = []
    for A in matrices:
        T = B.reshape(n, n, -1)
        C = np.zeros_like(T)
        for k in range(n):
            C ^= q.MUL[A[:, k, None, None], T[k, None, :, :]]
            C ^= q.MUL[T[:, k, None, :], A[k, None, :, None]]
        B = multiply(B, kernel(C.reshape(n * n, -1)))
        dims.append(B.shape[1])
    return B, dims


def column_span_coeff(B, V):
    C = np.column_stack([B, V])
    N = kernel(C)
    assert N.shape[1] == V.shape[1]
    X = N[: B.shape[1]]
    Y = N[B.shape[1] :]
    # The matrices used below are independent; Y is the identity for the
    # column-pivot convention, checked rather than presumed.
    assert np.array_equal(Y, np.eye(V.shape[1], dtype=np.uint8))
    assert np.array_equal(multiply(B, X), V)
    return X


def refine(B, g):
    T = B.reshape(27, 27, -1)
    E = np.zeros_like(T)
    for k in range(27):
        E ^= q.MUL[g[:, k, None, None], T[k, None, :, :]]
        E ^= q.MUL[T[:, k, None, :], g[k, None, :, None]]
    return multiply(B, kernel(E.reshape(729, -1)))


def invariant_forms():
    """The old minuscule E6 basis, constructed without a prior-directory input.

    The cubic is the sum of the 45 zero-total-weight triples.  Its exact
    preservation by the old fourteen generators is checked below, so only
    the existence of this displayed invariant, not its full stabilizer
    characterization, is used for the exclusion argument.
    """
    from itertools import combinations

    C = 2 * np.eye(6, dtype=int)
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 4), (2, 5)]:
        C[i, j] = C[j, i] = -1
    W = {(1, 0, 0, 0, 0, 0)}
    while True:
        V = W | {tuple(np.array(w) - w[i] * C[:, i]) for w in W for i in range(6)}
        if V == W:
            break
        W = V
    W = sorted(W)
    assert len(W) == 27
    lookup = {w: i for i, w in enumerate(W)}
    fold = (4, 3, 2, 1, 0, 5)
    H = np.zeros((27, 27), dtype=np.uint8)
    for i, w in enumerate(W):
        H[i, lookup[tuple(-w[j] for j in fold)]] = 1
    cubic = [
        (i, j, k)
        for i, j, k in combinations(range(27), 3)
        if all(W[i][s] + W[j][s] + W[k][s] == 0 for s in range(6))
    ]
    assert len(cubic) == 45
    return H, cubic


def cubic_coefficients(g, cubic):
    T = np.zeros((27, 27, 27), dtype=np.uint8)
    for i, j, k in cubic:
        T ^= q.MUL[q.MUL[g[i, :, None, None], g[j, None, :, None]], g[k, None, None, :]]
    values = []
    monomials = []
    for i in range(27):
        values.append(T[i, i, i])
        monomials.append((i, i, i))
        for j in range(i + 1, 27):
            values.append(T[i, i, j] ^ T[i, j, i] ^ T[j, i, i])
            monomials.append((i, i, j))
            values.append(T[i, j, j] ^ T[j, i, j] ^ T[j, j, i])
            monomials.append((i, j, j))
            for k in range(j + 1, 27):
                values.append(
                    T[i, j, k] ^ T[i, k, j] ^ T[j, i, k] ^ T[j, k, i] ^ T[k, i, j] ^ T[k, j, i]
                )
                monomials.append((i, j, k))
    return np.array(values, dtype=np.uint8), monomials


def main():
    started = time.time()
    inp = np.load(HERE / "cech_extra_tangents.npz")
    source = inp["source_matrices27"]
    extra = inp["matrices27"]
    labels = ["origin", "node5", "node19", "node24"] + [f"node{i}" for i in range(10, 19)]
    physical = ["L8", "P0", "P2", "P11", "L9", "L2", "L3", "L12", "L11", "L5", "L1", "L7", "L0"]
    I = np.eye(27, dtype=np.uint8)
    assert all(np.array_equal(q.mm(g, g), I) for g in source)
    idx = [0, 11, 1, 3, 4, 5, 6, 7, 8, 9, 10, 12]
    J = source[0]
    K = source[11]
    C = source[7]
    assert all(
        np.array_equal(q.mm(g, J), q.mm(J, g)) and np.array_equal(q.mm(g, K), q.mm(K, g))
        for g in source[idx]
    )
    assert all(np.array_equal(q.mm(g, C), q.mm(C, g)) for g in source[idx])
    B, dims = commutant(list(source[idx]))
    assert B.shape == (729, 5)
    before = B.copy()
    results = []
    for j, g in enumerate(extra):
        assert np.array_equal(q.mm(g, g), I)
        assert np.array_equal(q.mm(g, J), q.mm(J, g))
        assert np.array_equal(q.mm(g, K), q.mm(K, g))
        BJ = refine(before, g)
        results.append(
            {
                "word": inp["queries"][j].tolist(),
                "commutes_L12": bool(np.array_equal(q.mm(g, C), q.mm(C, g))),
                "commutant_dimension": BJ.shape[1],
            }
        )
        if j == 0:
            B = BJ
    JK = q.mm(J, K)
    expected = np.stack([I.reshape(-1), J.reshape(-1), K.reshape(-1), JK.reshape(-1)], axis=1)
    if B.shape[1] == 4:
        coeff = column_span_coeff(B, expected)
        assert q.rank(coeff) == 4
    else:
        coeff = np.zeros((B.shape[1], 0), dtype=np.uint8)
    # The displayed old fourteen generators preserve both forms.  Every
    # actual parent value is a word in these generators, up to a cube-root
    # scalar, which preserves both forms as well.
    H, cubic = invariant_forms()
    target, monomials = cubic_coefficients(I, cubic)
    old = np.load(HERE / "golay_source_values.npz")["old14_matrices27"]

    def unitary(g):
        return np.array_equal(q.mm(q.mm(q.BAR[g].T, H), g), H)

    def norm_preserving(g):
        return np.array_equal(cubic_coefficients(g, cubic)[0], target)

    assert all(unitary(g) and norm_preserving(g) for g in list(old) + list(source) + list(extra))
    N = J ^ I
    M = K ^ I
    NM = q.mm(N, M)
    assert q.rank(N) == q.rank(M) == 6 and q.rank(NM) == 1
    R = I ^ NM
    rc, monomials = cubic_coefficients(R, cubic)
    witnesses = np.flatnonzero(rc ^ target)
    assert len(witnesses)
    first = int(witnesses[0])
    # A common unitary scalar can be divided out.  The normalized unitary
    # units in F4[N,M] are exactly the eight displayed binary choices.
    normalized = []
    survive = []
    for b, c, d in product(range(4), repeat=3):
        g = I ^ q.MUL[b, N] ^ q.MUL[c, M] ^ q.MUL[d, NM]
        if unitary(g):
            normalized.append([b, c, d])
            if norm_preserving(g):
                survive.append([b, c, d])
    assert normalized == [list(x) for x in product(range(2), repeat=3)]
    assert survive == [[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 1]]
    actual_normal = [I, J, K, JK]
    assert all(norm_preserving(g) for g in actual_normal)
    # Full pair source: restore the omitted P2 seed.  This is an actual
    # centralizer computation, not the inference C_G(F)=Z(F).
    pair_basis = refine(before, source[2])
    assert pair_basis.shape == (729, 2)
    pair_expected = np.stack([I.reshape(-1), J.reshape(-1)], axis=1)
    pair_coeff = column_span_coeff(pair_basis, pair_expected)
    assert q.rank(pair_coeff) == 2
    pair_units = []
    pair_cubic = []
    pair_survivors = []
    for co in product(range(4), repeat=2):
        g = np.bitwise_xor.reduce(
            q.MUL[np.array(co, dtype=np.uint8)[None, :], pair_basis], axis=1
        ).reshape(27, 27)
        if unitary(g):
            pair_units.append(list(co))
            if norm_preserving(g):
                pair_cubic.append(list(co))
                pair_survivors.append(g)
    assert len(pair_units) == len(pair_cubic) == 6
    assert {g.tobytes() for g in pair_survivors} == {
        q.MUL[z, g].tobytes() for z in [1, 2, 3] for g in [I, J]
    }
    report = {
        "verified": True,
        "actual_source_labels": labels,
        "physical_root_lines_in_integrally_selected_frame110": physical,
        "initial_indices": idx,
        "initial_dimension_steps": dims,
        "initial_commutant_dimension": before.shape[1],
        "extra_meridians": results,
        "first_extra_final_commutant_dimension": B.shape[1],
        "first_extra_commutant_is_F4_span_I_origin_L7_origin_times_L7": bool(B.shape[1] == 4),
        "invariant_cubic_squarefree_monomials_zero_based": cubic,
        "all_old_fourteen_and_actual_matrices_preserve_H_and_cubic": True,
        "ranks_N_origin_N_L7_product": [6, 6, 1],
        "normalized_unitary_units_coefficients_N_origin_N_L7_product": normalized,
        "normalized_unitary_and_cubic_units": survive,
        "excluded_rank_one_unit_cubic_witness": {
            "monomial_zero_based": monomials[first],
            "original_coefficient": int(target[first]),
            "transformed_coefficient": int(rc[first]),
        },
        "finite_projective_centralizer_bound": "<origin,node17> = C2^2",
        "finite_full_parent_centralizer_bound": "Z(H_i) times <j,k> = <nu2,nu3,i,j,k>",
        "full_pair_source_centralizer": {
            "constraints": "actual origin and all twelve actual seed nooses",
            "linear_commutant_dimension": 2,
            "linear_commutant_basis": "I,origin",
            "unitary_units": 6,
            "cubic_unitary_units": 6,
            "projective_centralizer_bound": "<origin>",
            "full_group_centralizer": "T4=<nu2,nu3,i,j>",
            "reason_for_equality": "The displayed involutions give the upper bound; T4 is already central in the full pair source F, giving the reverse inclusion.",
        },
        "scope": "The exact parent centralizer bound follows from the displayed invariant forms and the known projective27 kernel Z(H_i). The actual overlap must contain the certified tangent meridians and its two calibrated normal inertias; the separate geometric transport/orbit argument supplies that hypothesis.",
        "seconds": time.time() - started,
    }
    np.savez_compressed(
        HERE / "cech_actual_commutant27.npz",
        basis=B,
        initial_basis=before,
        expected_basis=expected,
        expected_coefficients=coeff,
        source_indices=np.array(idx),
        full_pair_basis=pair_basis,
        full_pair_expected_coefficients=pair_coeff,
    )
    (HERE / "cech_commutant27.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
