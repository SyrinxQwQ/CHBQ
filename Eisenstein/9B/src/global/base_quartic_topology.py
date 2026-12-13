#!/usr/bin/env python3
"""An exact smooth transverse affine-plane section of the base quartic.
The linear algebra is mod101; its full rank certifies the stated rational
plane has smooth projective closure in characteristic zero.  The associated
Lefschetz/topology argument is recorded separately, not assumed by this code.
"""

import sympy as s, numpy as np, json, itertools, time
from pathlib import Path

D = Path(__file__).resolve().parent
q = s.symbols("q0:5")
u, v, w = s.symbols("u v w")
d = json.loads((D / "base_hessians.json").read_text())
f = s.sympify(d["gcd"], locals={str(x): x for x in q})
prime = 101


def mons(n):
    return [(i, j, n - i - j) for i in range(n + 1) for j in range(n - i + 1)]


def rankmod(A):
    A = np.array(A, dtype=np.int64) % prime
    r = 0
    piv = []
    for c in range(A.shape[1]):
        ii = np.flatnonzero(A[r:, c])
        if not len(ii):
            continue
        k = r + ii[0]
        A[[r, k]] = A[[k, r]]
        A[r] = A[r] * pow(int(A[r, c]), -1, prime) % prime
        ix = np.flatnonzero(A[:, c])
        ix = ix[ix != r]
        A[ix] = (A[ix] - A[ix, c, None] * A[r]) % prime
        piv.append(c)
        r += 1
        if r == A.shape[0]:
            break
    return r, piv


rng = np.random.default_rng(9261209)
for attempt in range(20):
    coeff = rng.integers(-3, 4, size=(5, 3))
    sub = {qi: sum(int(a) * x for a, x in zip(row, (u, v, w))) for qi, row in zip(q, coeff)}
    g = s.Poly(s.expand(f.subs(sub, simultaneous=True)), u, v, w)
    derivatives = [g.diff(x) for x in (u, v, w)]
    basis = mons(7)
    lookup = {m: i for i, m in enumerate(basis)}
    A = []
    for der in derivatives:
        for m in mons(4):
            col = [0] * len(basis)
            for e, c in der.terms():
                col[lookup[tuple(a + b for a, b in zip(e, m))]] = int(c) % prime
            A.append(col)
    A = np.array(A, dtype=np.int64).T
    rank, piv = rankmod(A)
    binary = s.Poly(g.as_expr().subs(w, 0).subs(v, 1), u)
    discr = s.discriminant(binary.as_expr(), u)
    if rank == 36 and binary.degree() == 4 and discr % prime and g.coeff_monomial(u**4) % prime:
        break
else:
    raise RuntimeError("No transverse plane found")
out = {
    "verified": True,
    "prime": prime,
    "attempt": attempt,
    "plane_q_coefficients_u_v_w": coeff.tolist(),
    "plane_quartic": str(g.as_expr()),
    "macaulay_degree": 7,
    "macaulay_shape": list(A.shape),
    "macaulay_rank": rank,
    "pivot_columns": piv,
    "macaulay_matrix_mod_p": A.tolist(),
    "infinity_polynomial_v1": str(binary.as_expr()),
    "infinity_discriminant": str(discr),
    "infinity_discriminant_mod_p": int(discr % prime),
    "smooth_projective_plane_curve": True,
    "transverse_to_infinity": True,
    "scope": "Exact smooth-section certificate; Lefschetz input is a separate theorem.",
}
(D / "base_quartic_topology.json").write_text(json.dumps(out, indent=2) + "\n")
print(
    "PASS: smooth plane quartic, degree7 Macaulay rank36, infinity four simple points", flush=True
)
print("plane", coeff.tolist(), flush=True)
print("quartic", g.as_expr(), flush=True)
