#!/usr/bin/env python3
"""Exact index-nine DM overlattice of the primitive 4L1 nine-ball complement.

This is an arithmetic statement. It does not identify the Kondō curve period
map with the different trigonal Hurwitz period map, or compare parent covers.
"""

from pathlib import Path
import itertools
import json
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form
import lattice_exact as ar

HERE = Path(__file__).resolve().parent


def einverse(a):
    z = ar.ez(a).inv()
    out = np.zeros(a.shape, dtype=object)
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            out[i, j] = [z[2 * i, 2 * j], z[2 * i + 1, 2 * j]]
    assert ar.ez(out) == z
    assert np.array_equal(ar.mm(a, out), ar.identity(len(a)))
    return out


def serialize(a):
    return np.vectorize(lambda x: str(sp.Rational(x)), otypes=[str])(a).tolist()


def modtheta(a):
    return np.vectorize(lambda x: int(sp.Rational(x)) % 3)(a[..., 0] + a[..., 1])


def rank3(a):
    a = np.array(a, dtype=int) % 3
    row = 0
    for c in range(a.shape[1]):
        p = next((i for i in range(row, a.shape[0]) if a[i, c]), None)
        if p is None:
            continue
        a[[row, p]] = a[[p, row]]
        a[row] = (a[row] * pow(int(a[row, c]), -1, 3)) % 3
        for i in range(a.shape[0]):
            if i != row:
                a[i] = (a[i] - a[i, c] * a[row]) % 3
        row += 1
        if row == a.shape[0]:
            break
    return row


def main():
    # P basis u,z,b1,b2,b3,c1,c2,c3,e,f.
    pg = np.zeros((10, 10, 2), dtype=object)
    pg[0, 0] = [3, 0]
    pg[1, 1] = [3, 0]
    pg[2:5, 2:5] = ar.chain(3)
    pg[5:8, 5:8] = ar.chain(3)
    pg[8, 9] = ar.TH
    pg[9, 8] = -ar.TH
    eye = ar.identity(10)
    uu = eye[:, 0]
    zz = eye[:, 1]
    bb = ar.vec(10, {2: ar.ONE, 3: -ar.TH, 4: [-2, 0]})
    cc = ar.vec(10, {5: ar.ONE, 6: -ar.TH, 7: [-2, 0]})
    gg = ar.mul(uu + bb, -ar.TH) / sp.Integer(3)
    hh = ar.mul(zz + cc, -ar.TH) / sp.Integer(3)
    # Each column is in P tensor Q(omega).
    dm = np.stack(
        [
            eye[:, 2],
            eye[:, 3],
            eye[:, 4],
            -gg,
            eye[:, 5],
            eye[:, 6],
            eye[:, 7],
            -hh,
            eye[:, 8],
            eye[:, 9],
        ],
        axis=1,
    )
    dg = ar.gram(dm, pg)
    want = np.zeros_like(pg)
    want[:4, :4] = ar.chain(4)
    want[4:8, 4:8] = ar.chain(4)
    want[8:, 8:] = pg[8:, 8:]
    assert np.array_equal(dg, want)
    inc = einverse(dm)
    assert all(sp.Rational(x).q == 1 for x in inc.flat)
    assert abs(ar.ez(inc).det()) == 9
    sn = smith_normal_form(ar.ez(inc), domain=sp.ZZ)
    sd = sorted(abs(int(sn[i, i])) for i in range(20))
    assert sd == [1] * 18 + [3, 3]
    assert ar.real_gram(pg).det() == 81 and ar.real_gram(dg).det() == 1

    # In the unimodular DM theta reduction the two constraint vectors are
    # alpha=b1+b3, beta=c1+c3. Their orthogonals impose coefficients 3,7=0.
    sym = modtheta(ar.mul(dg, -ar.TH) / sp.Integer(3))
    assert np.array_equal(sym.T % 3, (-sym) % 3) and rank3(sym) == 10
    av = np.zeros((10, 2), dtype=int)
    av[0, 0] = av[2, 0] = 1
    av[4, 1] = av[6, 1] = 1
    constraints = (av.T @ sym) % 3
    assert np.array_equal(
        constraints, np.array([[0, 0, 0, 2, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 2, 0, 0]])
    )
    assert not ((av.T @ sym @ av) % 3).any()
    assert rank3(av) == 2 and rank3(modtheta(inc)) == 8
    assert not ((constraints @ modtheta(inc)) % 3).any()

    # Real trace-dual discriminant basis u/theta,z/theta,B/theta,C/theta.
    disc = ar.mul(np.stack([uu, zz, bb, cc], axis=1), -ar.TH) / sp.Integer(3)
    qdual = ar.ez(disc).T * ar.real_gram(pg) * ar.ez(disc)
    assert all(x.q == 1 for x in ar.real_gram(pg) * ar.ez(disc))
    dmat = ar.gram(disc, pg)
    assert np.array_equal(dmat[:, :, 0], np.diag([1, 1, 2, 2])) and not dmat[:, :, 1].any()
    q = np.diag([1, 1, 2, 2])
    iso = np.array([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=int)
    assert not ((iso.T @ q @ iso) % 3).any()
    sub = {tuple((iso @ np.array(v)) % 3) for v in itertools.product(range(3), repeat=2)}
    vs = {
        s: [
            np.array(v, dtype=int)
            for v in itertools.product(range(3), repeat=4)
            if int(np.array(v) @ q @ np.array(v)) % 3 == s
        ]
        for s in [1, 2]
    }
    orth = []

    def choose(cols):
        if len(cols) == 4:
            orth.append(np.stack(cols, axis=1))
            return
        for v in vs[int(q[len(cols), len(cols)])]:
            if all(int(u @ q @ v) % 3 == 0 for u in cols):
                choose(cols + [v])

    choose([])
    assert len(orth) == 1152
    par = [x for x in orth if {tuple((x @ np.array(v)) % 3) for v in sub} == sub]
    assert len(par) == 144
    w_actions = {tuple((x @ iso).flatten() % 3) for x in par}
    assert len(w_actions) == 48
    ker = [x for x in par if np.array_equal((x @ iso) % 3, iso)]
    assert len(ker) == 3
    q_orbits = {tuple(sorted(tuple((x @ np.array(v)) % 3) for v in sub)) for x in orth}
    assert len(q_orbits) == 8
    plane_count = (3**10 - 1) * (3**9 - 3) // ((3**2 - 1) * (3**2 - 3))
    assert plane_count == 24209680
    out = {
        "verified": True,
        "scope": "Exact lattices, discriminant groups and finite orthogonal parabolic. No claim that arithmetic images are surjective onto the parabolic, nor that curve-period maps or geometric parent monodromies are identified.",
        "P_basis": ["u", "z", "b1", "b2", "b3", "c1", "c2", "c3", "e", "f"],
        "P_Gram": ar.arr(pg),
        "DM_basis": ["b1", "b2", "b3", "-g", "c1", "c2", "c3", "-h", "e", "f"],
        "g": "(u+b1-theta*b2-2*b3)/theta",
        "h": "(z+c1-theta*c2-2*c3)/theta",
        "DM_in_P_fractional_columns": serialize(dm),
        "P_in_DM_integral_columns": ar.arr(inc),
        "DM_Gram": ar.arr(dg),
        "P_real_determinant": 81,
        "DM_real_determinant": 1,
        "index_DM_over_P": 9,
        "inclusion_real_Smith": sd,
        "theta_reduction_symplectic_form": sym.tolist(),
        "isotropic_plane_columns": av.tolist(),
        "plane_orthogonal_constraint_rows": constraints.tolist(),
        "D_P_basis": ["u/theta", "z/theta", "B/theta", "C/theta"],
        "D_P_normalized_quadratic_matrix": q.tolist(),
        "DM_over_P_isotropic_plane_in_D_P": iso.tolist(),
        "O_D_P_order": len(orth),
        "DM_over_P_stabilizer_order": len(par),
        "stabilizer_action_on_glue_order": len(w_actions),
        "stabilizer_action_kernel_order": len(ker),
        "maximal_isotropic_overlattice_count": len(q_orbits),
        "isotropic_planes_in_F3_10": plane_count,
        "line_in_plane_flags": 4 * plane_count,
        "ordered_distinct_line_pairs": 12 * plane_count,
        "possible_full_discriminant_frame_count_per_plane_mod_global_sign": 72,
        "conditional_full_projective_frame_orbit_size_if_parabolic_is_surjective": 72 * plane_count,
    }
    (HERE / "baby_4l1_dm_embedding.json").write_text(json.dumps(out, indent=2) + "\n")
    print("PASS P -> 2L4+H integral index 9; Smith 1^18,3,3; determinants 81 and 1.")
    print("PASS P is exactly the lift of W-perp for the displayed isotropic 2-plane in F3^10.")
    print("PASS |O(D(P))|=1152; glue-plane parabolic=144, GL2 image=48, kernel=3.")
    print("Arithmetic plane count:", plane_count, "; line flags:", 4 * plane_count)


if __name__ == "__main__":
    main()
