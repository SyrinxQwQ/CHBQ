#!/usr/bin/env python3
"""Exact 12-point S3 Hurwitz action for the trigonal genus-4 chart.

Only arithmetic of the complete Hurwitz marking is certified here. This does
not supply a Baby Monster geometric monodromy representation.
"""

from pathlib import Path
import json
import numpy as np

OUT = Path(__file__).resolve().parent
Q = 3
N = 10


def colours(v):
    a = np.zeros(v.shape[:-1] + (12,), dtype=np.int16)
    a[..., 1:11] = v
    a[..., 11] = (a[..., :11] * np.array([1, -1] * 6, dtype=np.int16)[:11]).sum(axis=-1) % 3
    return a


def act_colour(v, i):
    a = colours(v)
    x = a[..., i].copy()
    y = a[..., i + 1].copy()
    a[..., i] = y
    a[..., i + 1] = (2 * y - x) % 3
    a = (a - a[..., :1]) % 3
    assert np.all((a * np.array([1, -1] * 6, dtype=np.int16)).sum(axis=-1) % 3 == 0)
    return a[..., 1:11]


def canon(v):
    v = v % 3
    nz = v != 0
    assert np.all(nz.any(axis=-1))
    first = np.argmax(nz, axis=-1)
    scale = np.take_along_axis(v, first[..., None], axis=-1)[..., 0]
    return (v * scale[..., None]) % 3


def compose(ps, word):
    z = np.arange(len(ps[0]), dtype=np.int32)
    for j in word:
        z = ps[j][z]
    return z


def nullspace_mod3(a):
    a = a.copy() % 3
    rows, cols = a.shape
    piv = []
    k = 0
    for j in range(cols):
        choices = np.flatnonzero(a[k:, j])
        if len(choices) == 0:
            continue
        u = k + int(choices[0])
        a[[k, u]] = a[[u, k]]
        a[k] = a[k] * a[k, j] % 3
        coeff = a[:, j].copy()
        coeff[k] = 0
        a = (a - coeff[:, None] * a[k][None, :]) % 3
        piv.append(j)
        k += 1
        if k == rows:
            break
    free = [j for j in range(cols) if j not in piv]
    basis = []
    for f in free:
        v = np.zeros(cols, dtype=np.int16)
        v[f] = 1
        for row, col in enumerate(piv):
            v[col] = -a[row, f] % 3
        basis.append(v)
    return np.array(basis, dtype=np.int16), len(piv)


def main():
    mats = np.array([act_colour(np.eye(N, dtype=np.int16), i).T for i in range(11)], dtype=np.int16)
    ident = np.eye(N, dtype=np.int16)
    assert all(np.array_equal(m @ m @ m % 3, ident) for m in mats)
    assert all(nullspace_mod3((m - ident) % 3)[1] == 1 for m in mats)
    pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
    basis = []
    for i, j in pairs:
        b = np.zeros((N, N), dtype=np.int16)
        b[i, j] = 1
        b[j, i] = 2
        basis.append(b)
    constraints = []
    for m in mats:
        diffs = np.array([(m.T @ b @ m - b) % 3 for b in basis])
        constraints.append(np.array([diffs[:, i, j] for i, j in pairs]))
    ns, _ = nullspace_mod3(np.concatenate(constraints))
    assert len(ns) == 1
    symplectic = np.einsum("i,ijk->jk", ns[0], np.array(basis)) % 3
    assert nullspace_mod3(symplectic)[1] == 10
    assert all(np.array_equal(m.T @ symplectic @ m % 3, symplectic) for m in mats)
    nums = np.arange(1, 3**N, dtype=np.int64)
    powers = 3 ** np.arange(N, dtype=np.int64)
    vectors = ((nums[:, None] // powers) % 3).astype(np.int16)
    vectors = canon(vectors)
    codes = vectors @ powers
    codes = np.unique(codes)
    points = ((codes[:, None] // powers) % 3).astype(np.int16)
    assert len(points) == 29524
    code_to_idx = np.full(3**N, -1, dtype=np.int32)
    code_to_idx[codes] = np.arange(len(points), dtype=np.int32)
    perms = []
    for i, m in enumerate(mats):
        out = canon(points @ m.T)
        p = code_to_idx[out @ powers]
        assert np.all(p >= 0) and len(np.unique(p)) == len(points)
        assert np.array_equal(out, canon(act_colour(points, i)))
        perms.append(p)
    perms = np.array(perms)
    identity = np.arange(len(points), dtype=np.int32)
    checks = 0
    for i in range(11):
        assert np.array_equal(compose(perms, [i, i, i]), identity)
        checks += 1
        for j in range(i):
            if i - j == 1:
                assert np.array_equal(compose(perms, [i, j, i]), compose(perms, [j, i, j]))
                checks += 1
            else:
                assert np.array_equal(compose(perms, [i, j]), compose(perms, [j, i]))
                checks += 1
    spherical = list(range(11)) + list(range(10, -1, -1))
    assert np.array_equal(compose(perms, spherical), identity)
    checks += 1
    full_twist = list(range(11)) * 12
    assert np.array_equal(compose(perms, full_twist), identity)
    checks += 1

    def matrix_word(word):
        r = ident.copy()
        for i in word:
            r = mats[i] @ r % 3
        return r

    sph = matrix_word(spherical)
    full = matrix_word(full_twist)
    assert np.array_equal(sph, 2 * ident)
    assert np.array_equal(full, ident)
    seen = np.zeros(len(points), bool)
    seen[0] = True
    q = [0]
    for a in q:
        for p in perms:
            b = int(p[a])
            if not seen[b]:
                seen[b] = True
                q.append(b)
    assert len(q) == len(points)
    stats = []
    for i, p in enumerate(perms):
        fixed = int(np.count_nonzero(p == identity))
        stats.append(
            {"generator": i + 1, "fixed": fixed, "three_cycles": (len(points) - fixed) // 3}
        )
    np.savez_compressed(
        OUT / "hurwitz_trigonal_29524.npz",
        matrices=mats,
        points=points,
        permutations=perms,
        symplectic_form=symplectic,
    )
    report = {
        "status": "PASS",
        "scope": "S3 Hurwitz marking of 12 branch points; not Baby Monster monodromy",
        "point_count": len(points),
        "generator_count": len(perms),
        "unique_invariant_alternating_form_rank": 10,
        "exact_pointwise_relation_checks": checks * len(points),
        "relation_families": checks,
        "transitive_orbit": len(q),
        "spherical_word": {
            "length": len(spherical),
            "linear_value": "-I_10",
            "projective_value": "I",
        },
        "full_twist": {"length": len(full_twist), "linear_value": "I_10"},
        "fixed_cycle_statistics": stats,
        "isotropic_two_plane_count": 29524 * 3280 // 4,
        "ordered_line_plane_flag_count": 29524 * 3280,
        "ordered_isotropic_vector_frame_count": 29524 * 3280 * 12,
        "canonical_colour_formula": "c0=0, c1..c10=v, c11=sum_i=0^10 (-1)^i c_i; quotient v~ -v",
        "hurwitz_generator_formula": "(c_i,c_(i+1)) -> (c_(i+1),2*c_(i+1)-c_i) modulo 3",
        "source_completeness": "All nonconstant S3-transposition tuples of length12 with product1, modulo simultaneous S3-conjugation; vector quotient F3^10 nonzero modulo sign",
        "missing_geometric_gate": "Assignments from the two inherited cubic parents to this common source and every full normal/relative marking remain to be constructed.",
    }
    (OUT / "hurwitz_trigonal_29524.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
