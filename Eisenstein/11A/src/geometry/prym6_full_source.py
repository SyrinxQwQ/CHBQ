#!/usr/bin/env python3
"""All 223040 actual Prym arrows, pulled back to the full 59040-state source.

Columns are cohomology coordinates. For arrows read left to right, compose
matrices by left multiplication. The exterior cube is over F4; on the
full relative stabilizer it is V20 tensor_F2 F4, so scalar extension can
be used for exact H1 elimination without selecting a binary real form.
"""

from pathlib import Path
from itertools import combinations, permutations
import json, time
import numpy as np
import prym6_source as p

HERE = Path(__file__).resolve().parent
MUL = p.MUL
POW = p.POW
mm = p.mm


def wedge_batch(A):
    triples = np.array(list(combinations(range(6), 3)), dtype=np.int64)
    out = np.zeros((len(A), 20, 20), dtype=np.uint8)
    for i, r in enumerate(triples):
        for perm in permutations(range(3)):
            out[:, i, :] ^= MUL[
                MUL[A[:, r[0], triples[:, perm[0]]], A[:, r[1], triples[:, perm[1]]]],
                A[:, r[2], triples[:, perm[2]]],
            ]
    return out


def main():
    start = time.time()
    seed = np.load(HERE / "prym6_source.npz")
    seedj = json.loads((HERE / "prym6_source.json").read_text())
    native = json.loads((HERE / "kondo_relative_actions.json").read_text())
    rel = np.load(HERE / "kondo_relative_actions.npz")
    a = np.array(seedj["a_colors"], dtype=np.int64)
    states = seed["absolute_b_states"].astype(np.int64)
    ids = seed["relative_to_absolute"]
    n = len(states)
    assert n == 6560
    powers = 3 ** np.arange(12, dtype=np.int64)
    lookup = np.full(3**12, -1, dtype=np.int32)
    lookup[states @ powers] = np.arange(n)
    models = [p.model(a, b) for b in states]
    cochains = np.array([m["cochains"] for m in models], dtype=np.uint8)
    projections = np.array([m["projection"] for m in models], dtype=np.uint8)
    vectors = np.array([m["vectors"] for m in models], dtype=np.uint8)
    pivots = np.array([m["pivots"] for m in models], dtype=np.int64)
    products = np.array([m["d1"] for m in models], dtype=np.uint8)
    del models
    print(
        "Built all 6560 exact parabolic cohomology fibers.",
        round(time.time() - start, 3),
        flush=True,
    )
    q = np.arange(3, dtype=np.int64)
    ai = int(np.flatnonzero(a)[0])
    rows = np.arange(n)[:, None]
    branches = np.arange(12)[None, :]

    def apply(x, b, F):
        perm = (x - q) % 3
        phase = POW[(b[:, None] * (2 * perm[None, :] - x)) % 3]
        return MUL[phase[:, :, None], F[:, perm, :]]

    def arrow_batch(word):
        aa = a.copy()
        bb = states.copy()
        f = cochains.copy()
        for letter in word:
            i = abs(letter) - 1
            x, y = int(aa[i]), int(aa[i + 1])
            s, t = bb[:, i].copy(), bb[:, i + 1].copy()
            u, v = f[:, i].copy(), f[:, i + 1].copy()
            if letter > 0:
                f[:, i], f[:, i + 1] = v, v ^ apply(y, t, u) ^ apply(y, t, apply(x, s, v))
                aa[i], aa[i + 1] = y, (2 * y - x) % 3
                bb[:, i], bb[:, i + 1] = t, (2 * t - s) % 3
            else:
                f[:, i], f[:, i + 1] = u ^ apply(x, s, v) ^ apply(x, s, apply(y, t, u)), u
                aa[i], aa[i + 1] = (2 * x - y) % 3, x
                bb[:, i], bb[:, i + 1] = (2 * s - t) % 3, s
        shift = int((aa[0] - a[0]) * 2) % 3
        assert np.array_equal(aa, (a + 2 * shift) % 3)
        c = bb[:, 0].copy()
        mu = (bb[:, ai] - c) * int(a[ai]) % 3
        target = (bb - c[:, None] - mu[:, None] * a[None, :]) % 3
        dest = lookup[target @ powers]
        assert np.all(dest >= 0) and len(np.unique(dest)) == n
        gauge = POW[(c[:, None] * q[None, :] + mu[:, None] * q[None, :] ** 2) % 3]
        f = MUL[gauge[:, None, :, None], f[:, :, (q + shift) % 3, :]]
        coeff = f[rows, branches, pivots[dest]]
        assert np.array_equal(f, MUL[vectors[dest, :, :, None], coeff[:, :, None, :]])
        assert not mm(products[dest], coeff).any()
        return dest, mm(projections[dest], coeff)

    eye6 = np.eye(6, dtype=np.uint8)
    eye20 = np.eye(20, dtype=np.uint8)
    mats = []
    perms = []
    checks = []
    for j, rec in enumerate(native["node_actions"]):
        word = rec["based_B12_word"]
        dest, A = arrow_batch(word)
        assert np.array_equal(ids[rel["permutations"][j]], dest[ids])
        back, inv = arrow_batch([-x for x in word[::-1]])
        assert np.array_equal(back[dest], np.arange(n)) and np.all(mm(inv[dest], A) == eye6)
        fixed = dest == np.arange(n)
        assert np.array_equal(fixed[ids], rel["permutations"][j] == np.arange(59040))
        assert np.all(mm(A[fixed], A[fixed]) == eye6)
        triple = mm(A[dest[dest]], mm(A[dest], A))
        assert np.array_equal(dest[dest[dest]], np.arange(n))
        nf = triple[~fixed]
        sc = nf[:, 0, 0]
        assert np.all(sc != 0) and np.all(nf == MUL[sc[:, None, None], eye6])
        mats.append(A)
        perms.append(dest)
        checks.append(
            {
                "node": j,
                "fixed_absolute_marks": int(fixed.sum()),
                "inverse_checks": n,
                "fixed_squares_checked": int(fixed.sum()),
                "three_cycle_arrows_checked": int((~fixed).sum()),
            }
        )
        if j % 6 == 0:
            print(
                "Actual node arrows through",
                j,
                "seconds",
                round(time.time() - start, 3),
                flush=True,
            )
    mats = np.array(mats, dtype=np.uint8)
    perms = np.array(perms, dtype=np.int32)
    # The full pencil sphere word has no source movement; its projective
    # coefficient lift must be scalar. This is an independent global check.
    sphere = [
        1,
        0,
        5,
        7,
        2,
        4,
        6,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        25,
        27,
        29,
        19,
        21,
        20,
        22,
        23,
        24,
        32,
        31,
        33,
        30,
        28,
        26,
        3,
    ]
    at = np.arange(n)
    total = np.broadcast_to(eye6, (n, 6, 6)).copy()
    for j in sphere:
        total = mm(mats[j, at], total)
        at = perms[j, at]
    assert np.array_equal(at, np.arange(n))
    scales = total[:, 0, 0]
    assert np.all(scales != 0) and np.all(total == MUL[scales[:, None, None], eye6])
    # Smooth caustic arrows are actual fillings in the trigonal curve family.
    caustics = []
    for fn in sorted(HERE.glob("kondo_branch_caustic_[0-9][0-9].json")):
        rec = json.loads(fn.read_text())
        dest, A = arrow_batch(rec["based_braid"])
        sc = A[:, 0, 0]
        assert (
            np.array_equal(dest, np.arange(n))
            and np.all(sc != 0)
            and np.all(A == MUL[sc[:, None, None], eye6])
        )
        caustics.append(rec["index"])
    assert len(caustics) == 18
    print(
        "All 18 full-source caustic fillings and the pencil sphere passed.",
        round(time.time() - start, 3),
        flush=True,
    )
    exterior = np.array([wedge_batch(A) for A in mats], dtype=np.uint8)
    for j, perm in enumerate(perms):
        fixed = perm == np.arange(n)
        assert np.all(mm(exterior[j, fixed], exterior[j, fixed]) == eye20)
        cube = mm(exterior[j, perm[perm]], mm(exterior[j, perm], exterior[j]))
        assert np.all(cube[~fixed] == eye20)
    base = np.array(seedj["base_relative_vector"], dtype=np.int64)
    oldbase = int(np.flatnonzero(np.all(rel["vectors"] == base, axis=1))[0])
    swap = np.arange(59040)
    swap[0], swap[oldbase] = swap[oldbase], swap[0]
    groupoid_ids = ids[swap]
    baseabs = int(groupoid_ids[0])
    assert np.array_equal(mats[:, baseabs], seed["base_matrices6"])
    np.savez_compressed(
        HERE / "prym6_full_source.npz",
        absolute_b_states=states,
        absolute_actions=perms,
        matrices6_F4=mats,
        matrices20_F4=exterior,
        relative_to_absolute_original=ids,
        relative_to_absolute_groupoid=groupoid_ids,
        parabolic_cochain_bases=cochains,
        parabolic_quotients=projections,
    )
    out = {
        "verified": True,
        "source": "Actual 34 certified node B12 paths on the marked genus-four/etale-C3 family, with literal Artin cochain transport.",
        "field": "F4, omega=2",
        "absolute_states": 6560,
        "full_relative_states": 59040,
        "relative_lifts_retained": 9,
        "positive_arrows_over_absolute_states": 34 * n,
        "positive_arrows_after_relative_pullback": 34 * 59040,
        "base_original_relative_index": oldbase,
        "base_absolute_index": baseabs,
        "matrix_convention": "Column vectors; chronological arrows compose by left multiplication. Each matrix maps the source canonical parabolic-cohomology basis to the target basis.",
        "binary_coefficient_meaning": "On the full relative stabilizer, Lambda^3 Prym6 is V20 tensor_F2 F4. Faithful scalar extension permits H1 elimination over F4 without selecting a real form separately at every relative lift.",
        "node_checks": checks,
        "all_18_caustic_fillings_verified": caustics,
        "pencil_sphere_checked_at_every_absolute_state": True,
        "seconds": time.time() - start,
    }
    (HERE / "prym6_full_source.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        "PASS all 223040 actual rank6 and exterior20 arrows; exact pullback keeps all 2007360 relative arrows."
    )
    print("seconds", out["seconds"])


if __name__ == "__main__":
    main()
