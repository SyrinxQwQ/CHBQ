#!/usr/bin/env python3
"""Actual rank-six Prym cohomology from rank-three parabolic cochains.

The twelve local matrices are the literal induced-character matrices of
the nine-sheet etale cover, not a guessed finite reflection representation.
Artin substitutions act on cocycles before any quotient is taken.
"""

from pathlib import Path
import json, time
import numpy as np
import prym_heisenberg_y_trace as ff

HERE = Path(__file__).resolve().parent
MUL = ff.MUL
INV = ff.INV
mm = ff.mm
rank = ff.rank
I3 = np.eye(3, dtype=np.uint8)
I6 = np.eye(6, dtype=np.uint8)
POW = np.array([1, 2, 3], dtype=np.uint8)


def colours(v):
    c = np.zeros(12, dtype=np.int64)
    c[1:11] = v
    c[11] = sum((1 if j % 2 == 0 else -1) * int(c[j]) for j in range(11)) % 3
    return c


def canonical_b(a, b):
    b = np.asarray(b, dtype=np.int64).copy() % 3
    k = int(np.flatnonzero(a)[0])
    p = int(b[0])
    mu = int((b[k] - p) * a[k]) % 3
    return (b - p - mu * a) % 3, p, mu


def branch(a, b):
    A = np.zeros((3, 3), dtype=np.uint8)
    for q in range(3):
        A[(int(a) - q) % 3, q] = POW[int(b) * (2 * q - int(a)) % 3]
    assert np.array_equal(mm(A, A), I3) and rank(A ^ I3) == 1
    return A


def model(a, b):
    A = [branch(x, y) for x, y in zip(a, b)]
    v = []
    piv = []
    d0 = np.zeros((12, 3), dtype=np.uint8)
    d1 = np.zeros((3, 12), dtype=np.uint8)
    prefix = I3.copy()
    for i, G in enumerate(A):
        N = G ^ I3
        j = int(np.flatnonzero(np.any(N, axis=0))[0])
        u = N[:, j].copy()
        p = int(np.flatnonzero(u)[0])
        u = MUL[INV[u[p]], u]
        v.append(u)
        piv.append(p)
        d0[i] = N[p]
        d1[:, i] = mm(prefix, u[:, None])[:, 0]
        prefix = mm(prefix, G)
    assert np.array_equal(prefix, I3)
    assert rank(d0) == rank(d1) == 3 and not mm(d1, d0).any()
    Z = ff.kernel(d1)
    both = np.column_stack([d0, Z])
    _, cols = ff.rref(both)
    assert cols[:3] == [0, 1, 2] and len(cols) == 9
    full = both[:, cols]
    basis = full[:, 3:]
    projection = ff.left_inverse(full)[3:]
    assert basis.shape == (12, 6) and np.array_equal(mm(projection, basis), I6)
    cochains = np.array([MUL[u[:, None], row[None, :]] for u, row in zip(v, basis)], dtype=np.uint8)
    return {
        "A": A,
        "vectors": v,
        "pivots": piv,
        "d0": d0,
        "d1": d1,
        "basis": basis,
        "projection": projection,
        "cochains": cochains,
    }


def arrow(a, b, word, cache=None):
    if cache is None:
        cache = {}
    key = tuple(map(int, b))
    if key not in cache:
        cache[key] = model(a, b)
    src = cache[key]
    A = [x.copy() for x in src["A"]]
    f = src["cochains"].copy()
    aa = a.copy()
    bb = b.copy()
    for letter in word:
        i = abs(letter) - 1
        G, H = A[i], A[i + 1]
        u, v = f[i].copy(), f[i + 1].copy()
        x, y = int(aa[i]), int(aa[i + 1])
        s, t = int(bb[i]), int(bb[i + 1])
        if letter > 0:
            A[i], A[i + 1] = H, mm(mm(H, G), H)
            f[i], f[i + 1] = v, mm(H, u) ^ mm(I3 ^ mm(H, G), v)
            aa[i], aa[i + 1] = y, (2 * y - x) % 3
            bb[i], bb[i + 1] = t, (2 * t - s) % 3
        else:
            A[i], A[i + 1] = mm(mm(G, H), G), G
            f[i], f[i + 1] = mm(I3 ^ mm(G, H), u) ^ mm(G, v), u
            aa[i], aa[i + 1] = (2 * x - y) % 3, x
            bb[i], bb[i + 1] = (2 * s - t) % 3, s
    assert all(np.array_equal(G, branch(x, y)) for G, x, y in zip(A, aa, bb))
    shift = int((aa[0] - a[0]) * 2) % 3
    assert np.array_equal(aa, (a + 2 * shift) % 3)
    target, p, mu = canonical_b(a, bb)
    # Endpoint cochain gauge: q_old=q_new+shift and
    # F(q)=-p*q-mu*q^2.  This is the explicit Schreier coboundary.
    gauge = np.zeros((3, 3), dtype=np.uint8)
    for q in range(3):
        gauge[(q + shift) % 3, q] = POW[(-p * q - mu * q * q) % 3]
    gi = ff.left_inverse(gauge)
    assert all(np.array_equal(mm(mm(gi, G), gauge), branch(x, y)) for G, x, y in zip(A, a, target))
    key = tuple(map(int, target))
    if key not in cache:
        cache[key] = model(a, target)
    dst = cache[key]
    coeff = np.zeros((12, 6), dtype=np.uint8)
    for i, F in enumerate(f):
        F = mm(gi, F)
        coeff[i] = F[dst["pivots"][i]]
        assert np.array_equal(F, MUL[dst["vectors"][i][:, None], coeff[i][None, :]])
    assert not mm(dst["d1"], coeff).any()
    result = mm(dst["projection"], coeff)
    assert rank(result) == 6
    return (
        target,
        result,
        {"sheet_translation": shift, "coboundary_constant": p, "coboundary_a_coefficient": mu},
    )


def scalar(a):
    n = len(a)
    I = np.eye(n, dtype=np.uint8)
    return next((i for i in (1, 2, 3) if np.array_equal(a, MUL[i, I])), None)


def main():
    start = time.time()
    raw = json.loads((HERE / "kondo_relative_actions.json").read_text())
    src = np.load(HERE / "kondo_relative_actions.npz")
    align = json.loads((HERE / "dm12/relative_hurwitz_alignment.json").read_text())
    a = np.array(raw["actual_S3_colours"], dtype=np.int64)
    a = (a - a[0]) % 3
    B = np.array(raw["index_three_basis_columns"], dtype=np.int64)
    tocolor = (
        np.array(align["DM_to_Hurwitz_columns"], dtype=np.int64)
        @ ((B[:, :, 0] + B[:, :, 1]) % 3)
        % 3
    )

    def b_from_u(u):
        return canonical_b(a, colours(tocolor @ u % 3))[0]

    base = np.array([0, 2, 0, 0, 1, 0, 2, 2, 1, 0], dtype=np.int64)
    b = b_from_u(base)
    vectors = src["vectors"].astype(np.int64)
    # The nine relative lifts are retained and mapped explicitly to their
    # common absolute character, never discarded from the source graph.
    absolute = np.array([b_from_u(u) for u in vectors], dtype=np.int8)
    states, indices, counts = np.unique(absolute, axis=0, return_inverse=True, return_counts=True)
    assert states.shape == (6560, 12) and np.all(counts == 9)
    cache = {}
    records = []
    for rec, M in zip(raw["node_actions"], src["actions"]):
        target, A, gauge = arrow(a, b, rec["based_B12_word"], cache)
        assert np.array_equal(target, b_from_u(M @ base % 3))
        back, Binv, _ = arrow(a, target, [-j for j in rec["based_B12_word"][::-1]], cache)
        assert np.array_equal(back, b) and np.array_equal(mm(Binv, A), I6)
        fixed = np.array_equal(M @ base % 3, base)
        if fixed:
            assert scalar(mm(A, A)) == 1
            assert rank(A ^ I6) in (0, 1)
        triple = A.copy()
        cur = target.copy()
        if not fixed:
            for _ in range(2):
                cur, mat, _ = arrow(a, cur, rec["based_B12_word"], cache)
                triple = mm(mat, triple)
            assert np.array_equal(cur, b) and scalar(triple) is not None
            assert np.array_equal(ff.wedge3(triple), np.eye(20, dtype=np.uint8))
        records.append(
            {
                "node_index": rec["node_index"],
                "relative_target_vector": (M @ base % 3).tolist(),
                "absolute_target_b": target.tolist(),
                "matrix6_F4": A.tolist(),
                "exterior_cube20_F4": ff.wedge3(A).tolist(),
                "endpoint_gauge": gauge,
                "full_relative_mark_fixed": bool(fixed),
                "rank_A_minus_I_if_fixed": rank(A ^ I6) if fixed else None,
                "nonfixed_three_cycle_scalar": scalar(triple) if not fixed else None,
            }
        )
    base_model = cache[tuple(map(int, b))]
    out = {
        "verified": True,
        "scope": "Actual cellular Prym6 transport for all 34 certified node arrows at one actual full-relative mark; all 6560 absolute characters and their nine lifts are retained. Full 223040-arrow generation is a subsequent use of the same exact transport function.",
        "field": "F4, omega=2",
        "base_relative_vector": base.tolist(),
        "a_colors": a.tolist(),
        "base_b_colors": b.tolist(),
        "rank3_local_branch_matrices": [G.tolist() for G in base_model["A"]],
        "parabolic_coboundary": base_model["d0"].tolist(),
        "parabolic_product_constraint": base_model["d1"].tolist(),
        "parabolic_cohomology_basis": base_model["basis"].tolist(),
        "parabolic_quotient": base_model["projection"].tolist(),
        "parabolic_complex_dimensions": [3, 12, 3],
        "parabolic_boundary_ranks": [3, 3],
        "Prym_dimension_F4": 6,
        "full_relative_states": 59040,
        "absolute_nonzero_states": 6560,
        "relative_lifts_per_absolute_state": 9,
        "arrows": records,
        "seconds": time.time() - start,
    }
    (HERE / "prym6_source.json").write_text(json.dumps(out, indent=2) + "\n")
    np.savez_compressed(
        HERE / "prym6_source.npz",
        absolute_b_states=states,
        relative_to_absolute=indices,
        absolute_state_representatives=absolute,
        base_matrices6=np.array([r["matrix6_F4"] for r in records], dtype=np.uint8),
        base_matrices20=np.array([r["exterior_cube20_F4"] for r in records], dtype=np.uint8),
    )
    print(
        "PASS actual Prym parabolic complex: 12-3-3=6; 34 actual B12 transports and native Smith targets."
    )
    print("PASS all inverse arrows, fixed-node squares, nonfixed-node three-cycle fillings.")
    print("PASS 59040 relative states project nine-to-one onto 6560 absolute nonzero characters.")
    print("seconds", out["seconds"])


if __name__ == "__main__":
    main()
