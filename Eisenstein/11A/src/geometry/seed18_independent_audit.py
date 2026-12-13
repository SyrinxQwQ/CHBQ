#!/usr/bin/env python3
"""Independent field arithmetic replay of the eighteen-parameter seed proof."""

from pathlib import Path
import json, struct, time
import numpy as np

HERE = Path(__file__).resolve().parent


def mul(x, y):
    x0 = x & 1
    x1 = x >> 1
    y0 = y & 1
    y1 = y >> 1
    return ((x0 * y0) ^ (x1 * y1)) | (((x0 * y1) ^ (x1 * y0) ^ (x1 * y1)) << 1)


def mm(A, B):
    A = np.asarray(A, dtype=np.uint8)
    B = np.asarray(B, dtype=np.uint8)
    out = np.zeros((A.shape[0], B.shape[1]), dtype=np.uint8)
    for k in range(A.shape[1]):
        out ^= mul(A[:, k, None], B[k, None, :])
    return out


def reduce(A):
    A = np.asarray(A, dtype=np.uint8).copy()
    piv = []
    inverse = [0, 1, 3, 2]
    for j in range(A.shape[1]):
        rows = np.flatnonzero(A[len(piv) :, j])
        if not len(rows):
            continue
        k = len(piv)
        r = k + int(rows[0])
        A[[k, r]] = A[[r, k]]
        A[k] = mul(A[k], inverse[int(A[k, j])])
        for i in range(len(A)):
            if i != k and A[i, j]:
                A[i] ^= mul(A[k], A[i, j])
        piv.append(j)
        if len(piv) == len(A):
            break
    return A, piv


def rank(A):
    return len(reduce(A)[1])


def kernel(A):
    R, p = reduce(A)
    free = [j for j in range(A.shape[1]) if j not in p]
    out = np.zeros((A.shape[1], len(free)), dtype=np.uint8)
    for i, j in enumerate(free):
        out[j, i] = 1
        for k, t in enumerate(p):
            out[t, i] = R[k, j]
    assert not mm(A, out).any()
    return out


def main():
    start = time.time()
    I = np.eye(20, dtype=np.uint8)
    table = np.load(HERE / "prym6_full_source.npz")
    base = int(table["relative_to_absolute_groupoid"][0])
    M = table["matrices20_F4"][:, base]
    pts = [5, 19, 24]
    grid = list(range(10, 19))
    seeds = pts + grid
    assert all(table["absolute_actions"][j, base] == base for j in seeds)
    assert all(np.array_equal(mm(M[j], M[j]), I) for j in seeds)
    variables = {j: np.zeros((20, 18), dtype=np.uint8) for j in seeds}
    for k, j in enumerate(pts):
        N = M[j] ^ I
        _, piv = reduce(N)
        assert len(piv) == 6
        variables[j][:, 6 * k : 6 * k + 6] = N[:, piv]
    fn = HERE / "kondo_central_character_groupoid.bin"
    with fn.open("rb") as f:
        n, g, nr = struct.unpack("<3I", f.read(12))
        f.seek(4 * n * g, 1)
        relations = []
        for j in range(nr):
            length = struct.unpack("<I", f.read(4))[0]
            word = list(struct.unpack("<" + "i" * length, f.read(4 * length)))
            if all(abs(t) - 1 in seeds for t in word):
                relations.append((j, word))
    constraints = []
    byindex = {}
    for j, word in relations:
        T = I.copy()
        C = np.zeros((20, 18), dtype=np.uint8)
        for t in word:
            k = abs(t) - 1
            increment = variables[k] if t > 0 else mm(M[k], variables[k])
            C = mm(M[k], C) ^ increment
            T = mm(M[k], T)
        assert np.array_equal(T, I)
        constraints.append(C)
        byindex[j] = C
    assert len(constraints) == 63
    C = np.vstack(constraints)
    assert rank(C) == 14
    witnesses = [96, 98, 100, 102, 106, 187, 191, 220, 285]
    W = np.vstack([byindex[j] for j in witnesses])
    assert rank(W) == 14
    fixed = kernel(np.vstack([M[j] ^ I for j in grid]))
    assert fixed.shape == (20, 4)
    allfixed = kernel(np.vstack([M[j] ^ I for j in seeds]))
    assert allfixed.shape == (20, 0)
    saved = np.load(HERE / "seed18_linear.npz")
    assert np.array_equal(saved["seed_matrices"], M[seeds])
    assert np.array_equal(
        saved["seed_cocycle_coefficients"], np.array([variables[j] for j in seeds])
    )
    cob = saved["coboundary_parameters"]
    F = saved["grid_fixed"]
    assert (
        F.shape == (20, 4) and rank(F) == 4 and not mm(np.vstack([M[j] ^ I for j in grid]), F).any()
    )
    assert cob.shape == (18, 4) and rank(cob) == 4 and not mm(C, cob).any()
    for j in seeds:
        assert np.array_equal(mm(variables[j], cob), mm(M[j] ^ I, F))
    assert rank(np.column_stack([kernel(C), cob])) == 4
    out = {
        "verified": True,
        "independent_field_arithmetic": True,
        "source_relations": 63,
        "parameter_dimension": 18,
        "constraint_rank": 14,
        "nine_witness_relation_indices": witnesses,
        "witness_rank": 14,
        "nine_grid_fixed_dimension": 4,
        "all_twelve_fixed_dimension": 0,
        "kernel_exactly_the_grid_fixed_coboundaries": True,
        "scope": "Conditional only on the geometric common nine-grid gauge, individual ordinary-point parabolic conditions, and the separately proved source generation theorem.",
        "seconds": time.time() - start,
    }
    (HERE / "seed18_independent_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        "PASS independent GF4 arithmetic:18 variables,63 relations,rank14,exact4-dimensional coboundary kernel."
    )
    print("seconds", out["seconds"])


if __name__ == "__main__":
    main()
