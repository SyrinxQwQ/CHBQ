#!/usr/bin/env python3
"""Exact lattice, discriminant, and nearest intrinsic mirrors for the Fi22 slice.

The nearest-mirror exhaustion is bound to the already complete T_+ pool from
the v5 archive. All filtering, coordinates and discriminant classes are
recomputed here. This does not claim orbifold meridian generation.
"""

from pathlib import Path
from itertools import product
from collections import Counter
import json
import time
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form

D = Path(__file__).resolve().parent
ROOT = D.parents[1]
V5 = ROOT / "ten_c"
OLD = ROOT / "ten_c"


def mul(a, b):
    return np.stack(
        [
            a[..., 0] * b[..., 0] - a[..., 1] * b[..., 1],
            a[..., 0] * b[..., 1] + a[..., 1] * b[..., 0] - a[..., 1] * b[..., 1],
        ],
        axis=-1,
    )


def bar(a):
    return np.stack([a[..., 0] - a[..., 1], -a[..., 1]], axis=-1)


def mm(a, b):
    return mul(a[:, :, None, :], b[None, :, :, :]).sum(axis=1)


def hp(a, b, H):
    return mul(mul(bar(a[:, None, :]), H).sum(axis=0), b).sum(axis=0)


def e_to_z(A):
    rows, cols = A.shape[:2]
    out = sp.zeros(2 * rows, 2 * cols)
    for i in range(rows):
        for j in range(cols):
            a, b = map(int, A[i, j])
            out[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = sp.Matrix([[a, -b], [b, a - b]])
    return out


def real_gram(H):
    n = len(H)
    out = sp.zeros(2 * n)
    for i in range(n):
        for j in range(n):
            a, b = map(int, H[i, j])
            block = sp.Matrix([[2 * a - b, -a - b], [-a + 2 * b, 2 * a - b]]) / 3
            assert all(x.q == 1 for x in block)
            out[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = block
    assert out == out.T and all(out[i, i] % 2 == 0 for i in range(2 * n))
    return out


def chain(n):
    H = np.zeros((n, n, 2), dtype=np.int64)
    for i in range(n):
        H[i, i] = [3, 0]
    for i in range(n - 1):
        H[i, i + 1] = [-1, -2]
        H[i + 1, i] = [1, 2]
    return H


def sqrt3_sign(a, b):
    a, b = int(a), int(b)
    if not b:
        return (a > 0) - (a < 0)
    if not a:
        return (b > 0) - (b < 0)
    if a * b > 0:
        return (a > 0) - (a < 0)
    value = a * a - 3 * b * b
    return ((value > 0) - (value < 0)) * ((a > 0) - (a < 0))


def frac_key(v):
    return tuple(x - sp.floor(x) for x in v)


def source(relative):
    p = V5 / relative
    return p if p.exists() else OLD / relative


def main():
    started = time.monotonic()
    G = np.zeros((11, 11, 2), dtype=np.int64)
    for i in range(3):
        G[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] = chain(3)
    G[9, 10] = [1, 2]
    G[10, 9] = [-1, -2]
    B = np.zeros((11, 2), dtype=np.int64)
    B[6] = [2, 0]
    B[7] = [-1, -2]
    B[8] = [-1, 0]
    row = mul(bar(B[:, None, :]), G).sum(axis=0)
    expected = np.zeros_like(row)
    expected[6] = [3, 0]
    assert np.array_equal(row, expected) and np.array_equal(hp(B, B, G), [6, 0])
    keep = [i for i in range(11) if i != 6]
    P = G[np.ix_(keep, keep)]
    assert np.array_equal(P[6:8, 6:8], chain(2))
    Q = real_gram(P)
    assert Q.det() == 36
    snf = smith_normal_form(Q, domain=sp.ZZ)
    assert sorted(abs(int(snf[i, i])) for i in range(20)) == [1] * 18 + [6, 6]
    assert all(real_gram(chain(j))[:k, :k].det() > 0 for j in [2, 3] for k in range(1, 2 * j + 1))

    # Construct actual dual-class generators, rather than importing named
    # D4/E6 discriminant forms.
    e6 = real_gram(chain(3))
    d4 = real_gram(chain(2))
    e6i = e6.inv()
    d4i = d4.inv()
    u = next(e6i[:, i] for i in range(6) if frac_key(e6i[:, i]) != (0,) * 6)
    assert (u.T * e6 * u)[0] % 2 == sp.Rational(4, 3)
    v = next(d4i[:, i] for i in range(4) if frac_key(d4i[:, i]) != (0,) * 4)
    w = next(d4i[:, i] for i in range(4) if frac_key(d4i[:, i]) not in {(0,) * 4, frac_key(v)})
    generators = []
    for offset, vec in [(0, u), (6, u), (12, v), (12, w)]:
        z = sp.zeros(20, 1)
        z[offset : offset + len(vec), 0] = vec
        assert all(x.q == 1 for x in Q * z)
        generators.append(z)
    classes = []
    keys = set()
    hist = Counter()
    for coordinates in product(range(3), range(3), range(2), range(2)):
        z = sum((x * g for x, g in zip(coordinates, generators)), sp.zeros(20, 1))
        k = frac_key(z)
        assert k not in keys
        keys.add(k)
        q = (z.T * Q * z)[0] % 2
        hist[str(q)] += 1
        if coordinates != (0, 0, 0, 0):
            assert q != 0
        classes.append({"coordinates": coordinates, "q_mod_2": str(q)})
    assert len(keys) == 36

    inv_path = source("root_orbits/root_invariants.json")
    inc_path = source("roots/incidence_slice.json")
    grid_path = source("roots/segre_grid_slice.json")
    pool_path = source("roots/tk10_rank2_triangles.json")
    inv = json.loads(inv_path.read_text())
    inc = json.loads(inc_path.read_text())
    grid = json.loads(grid_path.read_text())
    pool = json.loads(pool_path.read_text())
    labels = inv["root_labels"]
    roots = np.array(inv["N_coordinates_of_14_roots"], dtype=np.int64)
    tangent = [i for i, r in enumerate(roots) if not r[6].any()]
    tangent_labels = [labels[i] for i in tangent]
    assert tangent_labels == ["a", "b1", "c1", "d1", "b2", "c2", "d2", "b3", "c3", "e13", "e23"]
    R = roots[tangent][:, keep, :]
    span = e_to_z(R.transpose(1, 0, 2))
    ss = smith_normal_form(span, domain=sp.ZZ)
    assert span.rank() == 20 and all(abs(ss[i, i]) == 1 for i in range(20))

    # Bind the exact old coordinates and the complete T_+ root pool.
    ambient_roots = np.array(inc["root_columns"], dtype=np.int64)
    white = [
        next(i for i, z in enumerate(ambient_roots[labels.index(n)]) if any(z))
        for n in grid["ten_point_roots"]
    ]
    coords = [0] + white
    AM = np.array(inc["N_to_Allcock_columns"], dtype=np.int64).transpose(1, 0, 2)[coords]
    AMz = e_to_z(AM)
    AMzi = AMz.inv()
    A = np.zeros((11, 11, 2), dtype=np.int64)
    A[:, :, 0] = np.diag([-1] + [1] * 10)
    assert np.array_equal(mm(mm(bar(AM).transpose(1, 0, 2), A), AM), G)
    tau0 = np.zeros((11, 2), dtype=np.int64)
    tau0[0] = [4, 0]
    tau0[1:, 0] = 1
    tau1 = np.zeros_like(tau0)
    tau1[0] = [1, 0]
    ambient_B = mul(AM, B[None, :, :]).sum(axis=1)

    def abs_at_tau(r):
        a = hp(tau0, r, A)
        b = hp(tau1, r, A)
        const = mul(bar(a), a) + 3 * mul(bar(b), b)
        sqrt = mul(bar(a), b) + mul(bar(b), a)
        assert const[1] == sqrt[1] == 0
        return int(const[0]), int(sqrt[0])

    assert abs_at_tau(ambient_B) == (12, 6)
    candidates = np.array(pool["candidate_roots"], dtype=np.int64)
    assert len(candidates) == 115
    nearest = []
    for i, r in enumerate(candidates):
        assert np.array_equal(hp(r, r, A), [3, 0])
        a, b = abs_at_tau(r)
        if sqrt3_sign(a - 3, b) > 0:
            continue
        z = AMzi * sp.Matrix(r.ravel().tolist())
        if any(x.q != 1 for x in z):
            continue
        n = np.array(z, dtype=np.int64).reshape(11, 2)
        if n[6].any():
            continue
        assert (a, b) == (3, 0)
        nearest.append({"pool_index": i, "N_coordinates": n.tolist()})
    assert len(nearest) == 11
    units = np.array([[1, 0], [0, 1], [-1, -1], [-1, 0], [0, -1], [1, 1]], dtype=np.int64)

    def canon(x):
        return min(tuple(mul(x, u).ravel()) for u in units)

    assert {canon(np.array(x["N_coordinates"])) for x in nearest} == {
        canon(roots[i]) for i in tangent
    }

    out = {
        "verified": True,
        "lattice": "P=B3-perp in N = 2L3 + L2 + H",
        "B3_N_coordinates": B.tolist(),
        "h_B3_N_basis": row.tolist(),
        "P_basis_N_indices": keep,
        "Hermitian_Gram": P.tolist(),
        "Hermitian_determinant": -1458,
        "underlying_real_Gram": [list(map(int, Q.row(i))) for i in range(20)],
        "real_determinant": 36,
        "real_signature": [18, 2],
        "real_discriminant_invariants": [6, 6],
        "dual_class_generators": [[str(x) for x in g] for g in generators],
        "all36_discriminant_classes": classes,
        "quadratic_value_histogram": dict(hist),
        "nonzero_isotropic_discriminant_classes": 0,
        "proper_even_integral_overlattices": 0,
        "overlattice_consequence": "No integral even Eisenstein overlattice; in particular no same-dimensional Kondo or Deligne-Mostow overlattice chart.",
        "nearest_intrinsic_root_labels": tangent_labels,
        "nearest_intrinsic_root_N_coordinates": roots[tangent].tolist(),
        "eleven_roots_generate_P_as_integral_Eisenstein_lattice": True,
        "nearest_exhaustion": {
            "complete_source_pool": str(pool_path),
            "complete_source_pool_size": 115,
            "source_bound": "|h(tau,r)|^2 <= 9+3sqrt(3)",
            "new_basepoint": "p=tau-B3*h(B3,tau)/6",
            "h_tau_tau": "-9-8sqrt(3)",
            "h_p_p": "-11-9sqrt(3)",
            "h_tau_B3_squared": "12+6sqrt(3)",
            "nearest_h_p_root_squared": 3,
            "normalization": "unscaled p; h(p,r)=h(tau,r) for r in P",
            "selected_candidates": nearest,
        },
        "scope": "Complete integral lattice/discriminant calculations and intrinsic nearest-root list. No full trace-arrangement classification or meridian generation is claimed.",
        "seconds": time.monotonic() - started,
    }
    (D / "lattice_basics.json").write_text(json.dumps(out, indent=2) + "\n")
    print("PASS P=2L3+L2+H; Hermitian det=-1458, real det36, signature(18,2).")
    print(
        "PASS complete36 discriminant classes: no nonzero isotropic class, no proper even integral overlattice."
    )
    print(
        "PASS eleven closest intrinsic mirrors, and their integral E-span is all P:",
        ",".join(tangent_labels),
    )
    print("Seconds", round(out["seconds"], 3))


if __name__ == "__main__":
    main()
