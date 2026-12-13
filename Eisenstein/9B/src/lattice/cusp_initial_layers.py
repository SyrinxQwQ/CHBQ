#!/usr/bin/env python3
"""Exact standard-cusp arithmetic consequences of the eleven roots.

Certificates: G25^2 x G4, full Heisenberg translations, all norm-three
reflections of cusp heights zero/one. No braid-group generation is claimed.
"""

from pathlib import Path
from itertools import product, combinations
from collections import deque
from math import gcd
import json
import time
import numpy as np
import lattice_basics as m
import cusp_seed_search as c

D = Path(__file__).resolve().parent


def eye(n):
    I = np.zeros((n, n, 2), dtype=np.int64)
    I[:, :, 0] = np.eye(n, dtype=np.int64)
    return I


def reflection(r, H):
    row = m.mul(m.bar(r[:, None, :]), H).sum(axis=0)
    num = m.mul(m.mul(r[:, None, :], row[None, :, :]), np.array([-1, 1]))
    assert not np.any(num % 3)
    out = eye(len(r)) + num // 3
    assert np.array_equal(m.mm(m.mm(out, out), out), eye(len(r)))
    return out


def group(gens):
    I = eye(len(gens[0]))
    seen = {I.tobytes(): I}
    todo = deque([I])
    while todo:
        g = todo.popleft()
        for s in gens:
            u = m.mm(g, s)
            key = u.tobytes()
            if key not in seen:
                seen[key] = u
                todo.append(u)
    return list(seen.values())


def heis(lam, z):
    assert not lam[8:].any()
    assert np.array_equal(m.hp(lam, lam, c.H) + m.mul(np.array([1, 2]), z - m.bar(z)), [0, 0])
    out = eye(10)
    out[:, 8] += lam
    row = m.mul(m.bar(lam[:, None, :]), c.H).sum(axis=0)
    quotient = m.mul(row, np.array([-1, -2]))
    assert not np.any(quotient % 3)
    out[9] -= quotient // 3
    out[9, 8] += z
    assert np.array_equal(m.mm(m.mm(m.bar(out).transpose(1, 0, 2), c.H), out), c.H)
    return out


def main():
    started = time.monotonic()
    words = json.loads((D / "cusp_seed_search.json").read_text())["roots"]
    for name, rec in words.items():
        assert rec["found"]
        x = np.array(rec["start"], dtype=np.int64)
        for tag, k in rec["successive_reflections"]:
            x = c.reflect(x, c.tags.index(tag), k)
        assert c.canonical(x) == c.canonical(c.R[c.tags.index(rec["terminal_nearest_mirror"])])
    g3 = m.chain(3)
    r1 = np.array([[-1, 0], [0, 0], [0, 0]], dtype=np.int64)
    r2 = np.array([[0, 0], [1, 0], [0, 0]], dtype=np.int64)
    r3 = np.array([[1, 0], [-1, -2], [-1, 0]], dtype=np.int64)
    G25 = group([reflection(r, g3) for r in [r1, r2, r3]])
    g2 = m.chain(2)
    G4 = group(
        [reflection(np.array([[1, 0], [0, 0]]), g2), reflection(np.array([[0, 0], [1, 0]]), g2)]
    )
    assert len(G25) == 648 and len(G4) == 24
    from ab_nearest_test import positive_roots

    P3 = positive_roots(3)
    P2 = positive_roots(2)
    for gg, roots, start in [(G25, P3, r2), (G4, P2, np.array([[1, 0], [0, 0]]))]:
        orbit = {m.mul(g, start[None]).sum(axis=1).tobytes() for g in gg}
        assert orbit == {r.tobytes() for r in roots}
    positive = []
    for offset, rr in [(0, P3), (3, P3), (6, P2)]:
        for r in rr:
            v = np.zeros((10, 2), dtype=np.int64)
            v[offset : offset + len(r)] = r
            positive.append(v)
    assert len(positive) == 168
    for r in positive:
        row = m.mul(m.bar(r[:, None, :]), c.H).sum(axis=0)[:8]
        q = m.mul(row, np.array([-1, -2]))
        assert not np.any(q % 3)
        q //= 3
        cols = []
        for a, b in q:
            cols.extend([(int(a), int(b)), (-int(b), int(a - b))])
        ideal_index = 0
        for (a, b), (x, y) in combinations(cols, 2):
            ideal_index = gcd(ideal_index, abs(a * y - b * x))
        assert ideal_index == 1
    unit = np.array([1, 1], dtype=np.int64)  # -omega^2
    rho = np.zeros((10, 2), dtype=np.int64)
    rho[2] = [1, 0]
    sigma = np.zeros((10, 2), dtype=np.int64)
    sigma[1] = [0, 1]
    f = np.zeros((10, 2), dtype=np.int64)
    f[9] = [1, 0]
    trans = []
    for r in [rho, sigma]:
        a = reflection(r, c.H)
        b = reflection(r + f, c.H)
        tr = m.mm(b, m.mm(a, a))
        assert np.array_equal(tr, heis(m.mul(unit, r), unit))
        trans.append(tr)
    inv = []
    for r in [rho, sigma]:
        inv.append(heis(-m.mul(unit, r), -m.bar(unit)))
    comm = m.mm(m.mm(m.mm(trans[0], trans[1]), inv[0]), inv[1])
    primitive = heis(np.zeros((10, 2), dtype=np.int64), np.array([1, 0]))
    assert np.array_equal(comm, primitive)
    # Elementary packing calculation: a root-free rank16 even lattice of
    # determinant36 would have minimum>=4 and covolume6. The Blichfeldt
    # weight max(1-|x|^2/2,0) has integral256*pi^8/(9*8!), larger than6.
    assert 256 * 31**8 > 6 * 9 * 40320 * 10**8  # use pi>31/10, no floating arithmetic
    out = {
        "verified": True,
        "all_saved_root_words_exactly_replayed": True,
        "positive_reflection_group_orders": [648, 648, 24],
        "positive_root_counts": [72, 72, 24],
        "complete_positive_norm3_orbits": True,
        "all168_positive_roots_have_pairing_ideal_theta_E": True,
        "translation_identity": "t_(rho+f)*t_rho^-1=T_(-omega^2*rho,-omega^2)",
        "primitive_central_commutator": {"rho": "a13", "sigma": "omega*a12", "vertical_shift": 1},
        "Heisenberg_horizontal_lattice": "2L3+L2",
        "Heisenberg_vertical_lattice": "Z (no index defect)",
        "all_height0_and_height1_norm3_triflections_in_R11": True,
        "height1_normal_form": "(sigma;1,a+(h(sigma,sigma)/3-1)*omega), a in Z",
        "all_cusps_have_roots": {
            "discriminant_input": "lattice_basics.json: no nonzero isotropic class",
            "argument": "Every primitive isotropic E-line has pairing ideal theta E, splits off H_theta, and has positive rank16 even complement of determinant36. If root-free, its minimum is at least4. The packing weight max(1-r^2/2,0) has total at most1 at every point, but its integral is256*pi^8/(9*8!)>6=covolume, contradiction.",
            "exact_integer_bound_using_pi_gt_31_over_10": True,
        },
        "scope": "Arithmetic reflection generation at heights0/1 only. All-cusp root existence rules out a mirror-free horoball of the type used at the Leech cusp. No full arithmetic or orbifold meridian generation follows.",
        "seconds": time.monotonic() - started,
    }
    (D / "cusp_initial_layers.json").write_text(json.dumps(out, indent=2) + "\n")
    print("PASS positive root groups G25^2 x G4; orders648,648,24; all168 roots.", flush=True)
    print(
        "PASS full standard Heisenberg horizontal lattice and primitive vertical commutator.",
        flush=True,
    )
    print("Consequently every norm3 triflection of cusp height0 or1 lies in R11.", flush=True)
    print(
        "Exact packing obstruction: every cusp has a root mirror; no mirror-free horoball.",
        flush=True,
    )
    print("Seconds", round(out["seconds"], 3), flush=True)


if __name__ == "__main__":
    main()
