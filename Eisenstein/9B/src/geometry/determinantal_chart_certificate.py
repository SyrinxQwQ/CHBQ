#!/usr/bin/env python3
"""Exact certificate for the nine-dimensional det(M)-ell^3 chart.

No claimed fundamental-group identification is built into this script.
Polynomial arithmetic is over Z. Rank certificates over F_101 prove ranks
over Q; upper bounds come from the displayed SL3 x SL3 gauge action.
"""

from pathlib import Path
from itertools import permutations
import json
import random
import numpy as np

HERE = Path(__file__).resolve().parent
P = 101
NV = 5


def mons(d, n=NV):
    if n == 1:
        return [(d,)]
    return [(i,) + t for i in range(d + 1) for t in mons(d - i, n - 1)]


def add(a, b, scale=1):
    c = a.copy()
    for e, x in b.items():
        c[e] = c.get(e, 0) + scale * x
        if not c[e]:
            del c[e]
    return c


def mul(a, b):
    c = {}
    for e, x in a.items():
        for f, y in b.items():
            q = tuple(e[i] + f[i] for i in range(NV))
            c[q] = c.get(q, 0) + x * y
    return {e: x for e, x in c.items() if x}


def lin(a):
    return {tuple(int(j == i) for j in range(NV)): int(x) for i, x in enumerate(a) if x}


def diff(a, i):
    out = {}
    for e, x in a.items():
        if e[i]:
            f = list(e)
            f[i] -= 1
            out[tuple(f)] = x * e[i]
    return out


def det3(M):
    out = {}
    for s in permutations(range(3)):
        inv = sum(s[i] > s[j] for i in range(3) for j in range(i + 1, 3))
        t = mul(mul(M[0][s[0]], M[1][s[1]]), M[2][s[2]])
        out = add(out, t, (-1) ** inv)
    return out


def cofactor(M, i, j):
    ii = [k for k in range(3) if k != i]
    jj = [k for k in range(3) if k != j]
    return (
        add(mul(M[ii[0]][jj[0]], M[ii[1]][jj[1]]), mul(M[ii[0]][jj[1]], M[ii[1]][jj[0]]), -1)
        if (i + j) % 2 == 0
        else add(mul(M[ii[0]][jj[1]], M[ii[1]][jj[0]]), mul(M[ii[0]][jj[0]], M[ii[1]][jj[1]]), -1)
    )


def col(a, basis):
    return [a.get(e, 0) for e in basis]


def rank_certificate(A):
    A = np.asarray(A, dtype=np.int64).copy() % P
    n, m = A.shape
    rows = list(range(n))
    pivots = []
    chosen_rows = []
    det = 1
    r = 0
    for c in range(m):
        nz = np.flatnonzero(A[r:, c])
        if not len(nz):
            continue
        s = r + int(nz[0])
        if s != r:
            A[[s, r]] = A[[r, s]]
            rows[s], rows[r] = rows[r], rows[s]
        z = int(A[r, c])
        det = det * z % P
        A[r] = A[r] * pow(z, -1, P) % P
        if r + 1 < n:
            A[r + 1 :] = (A[r + 1 :] - A[r + 1 :, c, None] * A[r]) % P
        chosen_rows.append(rows[r])
        pivots.append(c)
        r += 1
        if r == n:
            break
    # Independent determinant of the actual original minor, with swap signs.
    original = np.asarray(A)  # only to make the next independent calculation explicit
    return {"rank": r, "row_indices": chosen_rows, "column_indices": pivots}


def det_mod(A):
    A = np.asarray(A, dtype=np.int64).copy() % P
    assert A.shape[0] == A.shape[1]
    z = 1
    for i in range(len(A)):
        q = np.flatnonzero(A[i:, i])
        if not len(q):
            return 0
        j = i + int(q[0])
        if j != i:
            A[[i, j]] = A[[j, i]]
            z = -z
        v = int(A[i, i])
        z = z * v % P
        if i + 1 < len(A):
            A[i + 1 :] = (A[i + 1 :] - A[i + 1 :, i, None] * pow(v, -1, P) * A[i]) % P
    return int(z % P)


def certify(A):
    A = np.asarray(A, dtype=np.int64)
    c = rank_certificate(A)
    minor = A[np.ix_(c["row_indices"], c["column_indices"])]
    c["minor_determinant_mod_prime"] = det_mod(minor)
    c["matrix_shape"] = list(A.shape)
    assert c["minor_determinant_mod_prime"] != 0
    return c


def main():
    rng = random.Random(20261209)
    coeff = [[[rng.randrange(-3, 4) for k in range(5)] for j in range(3)] for i in range(3)]
    ellcoeff = [1, 0, 0, 0, 0]
    M = [[lin(coeff[i][j]) for j in range(3)] for i in range(3)]
    ell = lin(ellcoeff)
    xs = [lin([int(i == j) for i in range(5)]) for j in range(5)]
    F = add(det3(M), mul(mul(ell, ell), ell), -1)
    b3 = mons(3)
    tangent = [mul(cofactor(M, i, j), xs[k]) for i in range(3) for j in range(3) for k in range(5)]
    tangent += [{e: -3 * x for e, x in mul(mul(ell, ell), xs[k]).items()} for k in range(5)]
    J = np.array([col(t, b3) for t in tangent], dtype=np.int64).T
    jc = certify(J)
    assert jc["rank"] == 34
    # Lie(SL3 x SL3), acting by delta M = A M + M B.
    sl = []
    for i in range(3):
        for j in range(3):
            if i != j:
                z = np.zeros((3, 3), dtype=np.int64)
                z[i, j] = 1
                sl.append(z)
    sl.extend([np.diag([1, -1, 0]), np.diag([0, 1, -1])])
    C = np.asarray(coeff, dtype=np.int64)
    gauge = []
    for A in sl:
        gauge.append(
            np.concatenate([np.einsum("ij,jkl->ikl", A, C).ravel(), np.zeros(5, dtype=np.int64)])
        )
    for B in sl:
        gauge.append(
            np.concatenate([np.einsum("ijl,jk->ikl", C, B).ravel(), np.zeros(5, dtype=np.int64)])
        )
    gauge = np.asarray(gauge, dtype=np.int64).T
    assert np.count_nonzero(J @ gauge) == 0
    gc = certify(gauge)
    assert gc["rank"] == 16
    # Coordinate changes x_j -> x_j + t*x_i: full GL5 orbit, including scale.
    coord = np.array(
        [col(mul(xs[i], diff(F, j)), b3) for i in range(5) for j in range(5)], dtype=np.int64
    ).T
    cc = certify(coord)
    assert cc["rank"] == 25
    # The degree-six Jacobian ideal piece is all degree-six polynomials.
    # This proves projective smoothness over algebraic closure, not merely
    # absence of F_101-rational singular points.
    b6 = mons(6)
    b4 = mons(4)
    macaulay = np.array(
        [col(mul(diff(F, j), {e: 1}), b6) for j in range(5) for e in b4], dtype=np.int64
    ).T
    mc = certify(macaulay)
    assert mc["rank"] == 210
    out = {
        "verified": True,
        "prime": P,
        "matrix_linear_coefficients": coeff,
        "ell_coefficients": ellcoeff,
        "cubic_monomial_order": b3,
        "cubic_coefficients": col(F, b3),
        "differential": jc,
        "sl3_left_right_kernel": gc,
        "gl5_coordinate_orbit": cc,
        "jacobian_degree6_macaulay": mc,
        "dimensions": {
            "parameter_affine": 50,
            "SL3_times_SL3": 16,
            "coefficient_image_affine": 34,
            "GL5_coordinate_orbit": 25,
            "moduli_image": 9,
        },
        "mathematical_conclusions": [
            "The displayed cubic F=det(M)-ell^3 is smooth over Qbar.",
            "The coefficient map has generic rank exactly 34; its generic kernel is exactly the 16-dimensional gauge tangent.",
            "After coordinate changes, the family has moduli dimension exactly nine.",
            "This does not by itself identify the global orbifold fundamental group or an arithmetic stabilizer.",
        ],
    }
    (HERE / "determinantal_chart_certificate.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        "PASS: smooth cubic; det-chart differential rank 34; gauge kernel 16; GL5 rank 25; moduli dimension 9."
    )


if __name__ == "__main__":
    main()
