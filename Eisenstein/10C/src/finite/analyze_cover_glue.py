#!/usr/bin/env python3
"""Extract the 2|1702|2 cover filtration and compare its four H1 glue classes.

This is an analysis of the finite ATLAS cover, not a claimed geometric lift.
All module maps, fixed spaces and cohomology comparisons are exact over F2.
"""

from pathlib import Path
import json, time
import numpy as np
import binary_matrix_arithmetic as b

ROOT = Path(__file__).parent


def rowints(a):
    return [
        int.from_bytes(v.tobytes(), "little") for v in np.packbits(a, axis=1, bitorder="little")
    ]


def dense(rows, n):
    w = (n + 7) // 8
    data = np.array([np.frombuffer(v.to_bytes(w, "little"), dtype=np.uint8) for v in rows])
    return np.unpackbits(data, axis=1, bitorder="little")[:, :n]


class Span:
    def __init__(self):
        self.rows = {}

    def reduce(self, v):
        while v:
            p = v.bit_length() - 1
            if p not in self.rows:
                break
            v ^= self.rows[p]
        return v

    def add(self, v):
        v = self.reduce(v)
        if v:
            self.rows[v.bit_length() - 1] = v
        return bool(v)


def kernel(a):
    n = a.shape[1]
    sp = Span()
    for row in rowints(a):
        sp.add(row)
    out = []
    for j in range(n):
        if j in sp.rows:
            continue
        v = 1 << j
        for p, row in sorted(sp.rows.items()):
            if (row & v).bit_count() & 1:
                v ^= 1 << p
        out.append(v)
    return dense(out, n).T


def apply(rows, v):
    out = 0
    for i, row in enumerate(rows):
        if (row & v).bit_count() & 1:
            out |= 1 << i
    return out


def arf_invariant(J, q):
    J = J.copy()
    q = q.copy()
    arf = 0
    while len(J):
        j = int(np.flatnonzero(J[0])[0])
        order = list(range(len(J)))
        order[1], order[j] = order[j], order[1]
        J = J[np.ix_(order, order)]
        q = q[order]
        arf ^= int(q[0] & q[1])
        x, y = J[2:, 1].copy(), J[2:, 0].copy()
        q = q[2:] ^ (x & q[0]) ^ (y & q[1]) ^ (x & y)
        J = J[2:, 2:] ^ np.outer(x, y) ^ np.outer(y, x)
    return arf


def invariant_form(A, B):
    n = len(A)
    AA, BB = b.pack(A), b.pack(B)
    dual = [b.pack(b.unpack(b.inv(g)).T) for g in [AA, BB]]
    rng = np.random.default_rng(20261217)
    found = None
    for attempt in range(100):
        op = np.zeros_like(AA)
        dop = np.zeros_like(AA)
        words = []
        for _ in range(4):
            word = rng.integers(0, 2, size=5).tolist()
            words.append(word)
            op ^= b.word(word, dict(enumerate([AA, BB])))
            dop ^= b.word(word, dict(enumerate(dual)))
        if b.rank(op) != n - 1 or b.rank(dop) != n - 1:
            continue
        found = (words, op, dop)
        break
    assert found is not None
    words, op, dop = found
    v = rowints(kernel(b.unpack(op)).T)[0]
    w = rowints(kernel(b.unpack(dop)).T)[0]
    print(
        "1702 dual intertwiner: one-dimensional fingerprint kernels at attempt", attempt, flush=True
    )
    ar = [rowints(g) for g in [A, B]]
    dr = [rowints(b.unpack(g)) for g in dual]
    basis = []
    target = []
    piv = {}

    def add(v, w):
        while v:
            p = v.bit_length() - 1
            if p in piv:
                j = piv[p]
                v ^= basis[j]
                w ^= target[j]
            else:
                piv[p] = len(basis)
                basis.append(v)
                target.append(w)
                return
        assert w == 0, "Failed simultaneous standard-basis relations"

    add(v, w)
    cursor = 0
    while cursor < len(basis):
        for x, y in zip(ar, dr):
            add(apply(x, basis[cursor]), apply(y, target[cursor]))
        cursor += 1
    assert len(basis) == n
    X = b.pack(dense(basis, n).T)
    Y = b.pack(dense(target, n).T)
    J = b.mm(Y, b.inv(X))
    jd = b.unpack(J)
    assert np.array_equal(jd, jd.T) and not np.any(np.diag(jd))
    for G in [AA, BB]:
        assert np.array_equal(b.mm(b.mm(b.pack(b.unpack(G).T), J), G), J)
    print("Unique nondegenerate alternating1702 form constructed and checked.", flush=True)
    return jd, {"attempt": attempt, "fingerprint_words": words}


def main():
    start = time.monotonic()
    A, B = map(b.unpack, b.read_atlas("4TE62G1-f2r1706B0"))
    n = 1706
    I = np.eye(n, dtype=np.uint8)
    fixed = kernel(np.vstack([A ^ I, B ^ I]))
    dual = kernel(np.vstack([A.T ^ I, B.T ^ I]))
    assert fixed.shape == (1706, 2) and dual.shape == (1706, 2)
    assert np.array_equal(fixed, I[:, -2:]) and np.array_equal(dual, I[:, :2])
    for G in [A, B]:
        assert np.array_equal(G[:2], I[:2]) and np.array_equal(G[:, -2:], I[:, -2:])
    data = np.load(ROOT / "fourteen_in_4E6_1706.npz")
    centre = [b.unpack(z ^ b.eye(1706)) for z in data["centres"]]
    assert all(not np.any(Z[:-2]) and not np.any(Z[:, 2:]) for Z in centre)
    corner = [Z[-2:, :2] for Z in centre]
    assert all(np.array_equal(c[0], c[1]) for c in corner)
    assert len({c.tobytes() for c in corner}) == 3 and all(np.any(c) for c in corner)
    print("Cover module filtration 2 |1702| 2; fixed and dual fixed dimensions2.", flush=True)
    print("Three central corners:", [c.tolist() for c in corner], flush=True)
    print("Centre common image dimension1; common kernel codimension2.", flush=True)
    mats = [G[2:-2, 2:-2] for G in [A, B]]
    U = [G[2:-2, :2] for G in [A, B]]
    V = [G[-2:, 2:-2] for G in [A, B]]
    X = [G[-2:, :2] for G in [A, B]]
    J, fp = invariant_form(*mats)
    Ji = b.unpack(b.inv(b.pack(J)))
    cochains = []
    for j in range(2):
        cochains.append(np.concatenate([u[:, j] for u in U]))
    for j in range(2):
        cochains.append(np.concatenate([(g @ (Ji @ v[j] & 1)) & 1 for g, v in zip(mats, V)]))
    # Coboundaries v -> ((A-I)v,(B-I)v). Compare all 16 linear combinations.
    C = np.vstack([g ^ np.eye(1702, dtype=np.uint8) for g in mats])
    span = Span()
    for col in rowints(C.T):
        span.add(col)
    assert len(span.rows) == 1702
    quotient = []
    extended = Span()
    extended.rows = span.rows.copy()
    zero = []
    values = rowints(np.array(cochains, dtype=np.uint8))
    for v in values:
        r = span.reduce(v)
        quotient.append(r)
        extended.add(v)
    for mask in range(16):
        v = 0
        for i in range(4):
            if mask >> i & 1:
                v ^= values[i]
        if not span.reduce(v):
            zero.append(mask)
    class_dimension = len(extended.rows) - 1702
    print("Four glue cocycles span dimension", class_dimension, "modulo coboundaries.", flush=True)
    print("Exact zero combinations among U1,U2,V1,V2:", zero, flush=True)
    assert class_dimension == 3 and len(zero) == 2
    relation_rhs = cochains[0] ^ cochains[2] ^ cochains[3]
    relation_solutions = kernel(np.column_stack([C, relation_rhs]))
    assert relation_solutions.shape == (1703, 1) and relation_solutions[-1, 0] == 1
    relation_vector = relation_solutions[:-1, 0]
    assert np.array_equal(C @ relation_vector & 1, relation_rhs)
    # Test the canonical action on quadratic refinements of J.
    upper = np.triu(J, 1)
    rhs = []
    for g in mats:
        # q0(g e_j) in all columns, where q0(x)=sum_{i<j}J_ij x_i x_j.
        rhs.append(np.sum(g * ((upper @ g) & 1), axis=0, dtype=np.uint64) & 1)
    equations = np.vstack([g.T ^ np.eye(1702, dtype=np.uint8) for g in mats])
    aug = np.column_stack([equations, np.concatenate(rhs).astype(np.uint8)])
    null = kernel(aug)
    invariant_quadratic = bool(np.any(null[-1]))
    print(
        "An invariant quadratic refinement of the alternating form exists:",
        invariant_quadratic,
        flush=True,
    )
    assert invariant_quadratic and null.shape == (1703, 1)
    quadratic_linear = null[:-1, 0]
    arf = arf_invariant(J, quadratic_linear)
    print("Invariant quadratic Arf invariant:", arf, flush=True)
    # Quotient by the fixed line e1704, which is different from the common
    # centre image e1704+e1705, retains a faithful central C2^2 action.
    keep = list(range(1704)) + [1705]
    assert all(np.any(Z[np.ix_(keep, keep)]) for Z in centre)
    quotient_corners = [Z[np.ix_([1705], [0, 1])].tolist() for Z in centre]
    result = {
        "dimension": 1706,
        "filtration_dimensions": [2, 1702, 2],
        "fixed_dimension": 2,
        "dual_fixed_dimension": 2,
        "central_image_dimension": 1,
        "central_common_kernel_codimension": 2,
        "central_corner_matrices": [c.tolist() for c in corner],
        "alternating_form": fp,
        "glue_H1_span_dimension": class_dimension,
        "zero_glue_combinations": zero,
        "invariant_quadratic_refinement_exists": invariant_quadratic,
        "quadratic_Arf_invariant": arf,
        "faithful_quotient_dimension": 1705,
        "quotient_filtration": [1, 1702, 2],
        "quotient_central_corners": quotient_corners,
        "seconds": time.monotonic() - start,
        "scope": "Finite module analysis. The four glues provide three independent H1 classes. This does not by itself trivialize their central H2 obstruction on the geometric fundamental group.",
    }
    (ROOT / "cover_glue_certificate.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(
        ROOT / "cover_glue_data.npz",
        A=mats[0],
        B=mats[1],
        J=J,
        U_A=U[0],
        U_B=U[1],
        V_A=V[0],
        V_B=V[1],
        X_A=X[0],
        X_B=X[1],
        cochains=np.array(cochains, dtype=np.uint8),
        quadratic_linear=quadratic_linear,
        relation_coboundary_vector=relation_vector,
    )
    print("Saved cover glue data; seconds", round(time.monotonic() - start, 3), flush=True)


if __name__ == "__main__":
    main()
