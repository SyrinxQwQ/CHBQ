#!/usr/bin/env python3
"""Exact divisibility and finite congruence orbits for N=3L3+H_theta.

This distinguishes root conjugacy from generation of the whole reflection
group.  No orbit-of-roots computation is misreported as a group membership test.
"""

from pathlib import Path
from itertools import product, combinations
import contextlib
import io
import json
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
with contextlib.redirect_stdout(io.StringIO()):
    from q10_eisenstein_sections import E, ZERO, ONE, w, th, G, ee, A, B, C, e, f, h, vadd, scale


def inv(a):
    n = len(a)
    a = [row[:] + [ONE if i == j else ZERO for j in range(n)] for i, row in enumerate(a)]
    for j in range(n):
        k = next(i for i in range(j, n) if a[i][j])
        a[j], a[k] = a[k], a[j]
        d = a[j][j]
        a[j] = [x / d for x in a[j]]
        for i in range(n):
            if i != j:
                d = a[i][j]
                a[i] = [x - d * y for x, y in zip(a[i], a[j])]
    return [row[n:] for row in a]


def encode(z):
    assert z.integral()
    return [int(z.a), int(z.b)]


def pairs(a):
    return np.array([[encode(x) for x in row] for row in a], dtype=np.int64)


def emul(a, b):
    a0, a1 = a[..., 0], a[..., 1]
    b0, b1 = b[..., 0], b[..., 1]
    return np.stack([a0 @ b0 - a1 @ b1, a0 @ b1 + a1 @ b0 - a1 @ b1], axis=-1)


def estar(a):
    return np.stack([a[..., 0].T - a[..., 1].T, -a[..., 1].T], axis=-1)


def rank3(a):
    a = np.array(a, dtype=np.int64) % 3
    r = 0
    for j in range(a.shape[1]):
        nz = np.flatnonzero(a[r:, j])
        if not len(nz):
            continue
        k = r + int(nz[0])
        a[[r, k]] = a[[k, r]]
        a[r] = a[r] * int(a[r, j]) % 3
        a = (a - a[:, j, None] * a[r]) % 3 + np.eye(len(a), dtype=np.int64)[:, r, None] * a[r]
        a %= 3
        r += 1
        if r == len(a):
            break
    return r


def modtheta(z):
    assert z.integral()
    return int(z.a + z.b) % 3


def reflection(root):
    values = [h(root, x, G) for x in ee]
    return [
        [(ONE if i == j else ZERO) + (w - 1) / 3 * root[i] * values[j] for j in range(11)]
        for i in range(11)
    ]


def finite_orbit(u, rows, constants, start):
    """Exact orbit in F3^11; each map is x -> x+u*(row*x)+constant."""
    powers = 3 ** np.arange(11, dtype=np.int64)
    universe = 3**11
    digits = (np.arange(universe, dtype=np.int64)[:, None] // powers) % 3
    key = int(np.array(start) @ powers)
    seen = np.zeros(universe, dtype=bool)
    seen[key] = True
    front = np.array([key], dtype=np.int64)
    level_sizes = [1]
    while len(front):
        x = digits[front]
        collected = []
        for v, row, constant in zip(u, rows, constants):
            y = (x + ((x @ row) % 3)[:, None] * v + constant) % 3
            candidates = y @ powers
            new = candidates[~seen[candidates]]
            if len(new):
                new = np.unique(new)
                seen[new] = True
                collected.append(new)
        if not collected:
            break
        front = np.concatenate(collected)
        level_sizes.append(len(front))
    return seen, level_sizes, powers


def main():
    started = time.monotonic()
    incidence = json.loads((ROOT.parent / "roots/incidence_slice.json").read_text())
    ambient = [[E(*z) for z in r] for r in incidence["root_columns"]]
    columns = [[E(*z) for z in r] for r in incidence["N_to_Allcock_columns"]]
    change = [list(row) for row in zip(*columns)]
    kept = [i for i, row in enumerate(change) if any(row)]
    assert len(kept) == 11
    inverse = inv([change[i] for i in kept])
    roots = [
        [sum((inverse[i][k] * r[kept[k]] for k in range(11)), ZERO) for i in range(11)]
        for r in ambient
    ]
    assert all(x.integral() for r in roots for x in r)
    assert all(h(r, r, G) == E(3) for r in roots)
    root_mod = np.array([[modtheta(z) for z in r] for r in roots], dtype=np.int64)
    assert rank3(root_mod) == 11
    alternating = np.array([[modtheta(x / th) for x in row] for row in G], dtype=np.int64)
    assert not np.any((alternating + alternating.T) % 3) and rank3(alternating) == 8
    radical = np.array([[modtheta(z) for z in r] for r in [A, B, C]], dtype=np.int64)
    assert rank3(radical) == 3 and not np.any(radical @ alternating % 3)
    ordinary_rows = np.array([[modtheta(h(r, x, G) / th) for x in ee] for r in roots])
    assert all(np.any(row) for row in ordinary_rows)
    assert all(any(not (h(r, x, G) / 3).integral() for x in ee) for r in roots)
    print(
        "Fourteen roots: all ordinary; rank mod theta 11. Alternating rank8, radical rank3.",
        flush=True,
    )

    # Six explicitly realized special root/discriminant lines.
    special = []
    special_records = []
    block = [A, B, C]
    for i, j in combinations(range(3), 2):
        for sign in [1, -1]:
            r = vadd(block[i], scale(sign, block[j]), scale(th, vadd(e, scale(w, f))))
            assert h(r, r, G) == E(3)
            assert all((h(r, x, G) / 3).integral() for x in ee)
            assert h(r, f, G) == E(3)
            d = [0] * 3
            d[i], d[j] = 1, sign % 3
            assert -sum(x * x for x in d) % 3 == 1
            special.append(r)
            special_records.append(
                dict(
                    blocks=[i, j],
                    sign=sign,
                    discriminant_line=d,
                    coordinates=[encode(x) for x in r],
                    pairing_ideal="3E",
                )
            )
    matrices = np.array([pairs(reflection(r)) for r in roots])
    special_matrices = np.array([pairs(reflection(r)) for r in special])
    identity = np.zeros((11, 11, 2), dtype=np.int64)
    identity[:, :, 0] = np.eye(11, dtype=np.int64)
    gram = pairs(G)
    for t in list(matrices) + list(special_matrices):
        assert np.array_equal(emul(emul(t, t), t), identity)
        assert np.array_equal(emul(emul(estar(t), gram), t), gram)
    t0 = (matrices[:, :, :, 0] + matrices[:, :, :, 1]) % 3
    t1 = -matrices[:, :, :, 1] % 3
    for i in range(14):
        assert np.array_equal(
            t0[i], (np.eye(11, dtype=np.int64) + np.outer(root_mod[i], ordinary_rows[i])) % 3
        )
        assert np.array_equal((t0[i] @ radical.T) % 3, radical.T)
    assert np.array_equal(
        (special_matrices[:, :, :, 0] + special_matrices[:, :, :, 1]) % 3,
        np.tile(np.eye(11, dtype=np.int64), (6, 1, 1)),
    )

    seen, levels, powers = finite_orbit(
        root_mod, ordinary_rows, np.zeros((14, 11), dtype=np.int64), root_mod[0]
    )
    ordinary_size = int(np.count_nonzero(seen))
    all_vectors = (np.arange(3**11)[:, None] // powers) % 3
    is_radical = np.all(all_vectors @ alternating % 3 == 0, axis=1)
    assert not np.any(seen & is_radical)
    print(
        "Ordinary mod-theta vector orbit:",
        ordinary_size,
        "of",
        3**11 - 3**3,
        "possible nonradical vectors.",
        flush=True,
    )
    congruence = []
    for r, record in zip(special, special_records):
        x = np.array([encode(z) for z in r])
        x0 = (x[:, 0] + x[:, 1]) % 3
        x1 = -x[:, 1] % 3
        constants = np.array([(a @ x0) % 3 for a in t1])
        orbit, layers, powers = finite_orbit(root_mod, ordinary_rows, constants, x1)
        targets = [int(((x1 - k * x0) % 3) @ powers) for k in [1, 2]]
        item = dict(
            discriminant_line=record["discriminant_line"],
            mod3_orbit_size=int(np.count_nonzero(orbit)),
            contains_omega_times_root=bool(orbit[targets[0]]),
            contains_omega_squared_times_root=bool(orbit[targets[1]]),
            breadth_level_sizes=layers,
        )
        congruence.append(item)
        print(
            "Special class",
            item["discriminant_line"],
            "mod3 orbit",
            item["mod3_orbit_size"],
            "omega phases",
            item["contains_omega_times_root"],
            item["contains_omega_squared_times_root"],
            flush=True,
        )

    # The four deep-hole cusp lines are explicit primitive isotropic vectors
    # of divisibility 3E; the standard cusp f has divisibility theta E.
    cusps = []
    for signs in product([1, -1], repeat=2):
        r = vadd(A, scale(signs[0], B), scale(signs[1], C), scale(th, e), scale(-3, f))
        assert h(r, r, G) == ZERO and h(r, f, G) == E(3)
        assert all((h(r, x, G) / 3).integral() for x in ee)
        cusps.append(
            dict(
                signs=[1, *signs],
                coordinates=[encode(z) for z in r],
                discriminant_line=[1, signs[0] % 3, signs[1] % 3],
                pairing_ideal="3E",
            )
        )
    result = {
        "conventions": "h=bar(x)^T G y; theta=1+2omega; D=theta N^*/N, where N^* is the ordinary Hermitian dual",
        "root_labels": incidence["root_labels"],
        "N_coordinates_of_14_roots": [[[int(a), int(b)] for a, b in map(encode, r)] for r in roots],
        "divisibility_classification": "Every norm3 root has pairing ideal theta E or 3E; all fourteen are of the first type.",
        "special_representatives": special_records,
        "discriminant_form": "-x1^2-x2^2-x3^2 over F3 in [A/theta,B/theta,C/theta]",
        "all_norm3_reflections_fix_discriminant_pointwise": True,
        "modtheta_alternating_rank": 8,
        "modtheta_radical_basis": radical.tolist(),
        "ordinary_modtheta_orbit_size": ordinary_size,
        "all_nonradical_modtheta_vectors_reached": bool(np.array_equal(seen, ~is_radical)),
        "ordinary_modtheta_breadth_level_sizes": levels,
        "special_mod3_vector_orbits": congruence,
        "four_deep_hole_cusps": cusps,
        "scope": "Root divisibility and discriminant classes obstruct conjugacy. "
        "A special triflection may still be a product of ordinary triflections; "
        "the orbit tests only give the precise necessary membership information recorded here.",
        "seconds": time.monotonic() - started,
    }
    (ROOT / "root_invariants.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(
        ROOT / "root_congruence_matrices.npz",
        gram=gram,
        ordinary_reflections=matrices,
        special_reflections=special_matrices,
        T0=t0,
        T1=t1,
        ordinary_root_residues=root_mod,
        ordinary_transvection_rows=ordinary_rows,
    )
    print(
        "Saved exact congruence matrices and invariant certificate; seconds",
        round(result["seconds"], 3),
        flush=True,
    )


if __name__ == "__main__":
    main()
