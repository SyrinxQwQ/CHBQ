#!/usr/bin/env python3
"""Exact local G25 x G4 x C3 tube and its reflection-square quotient.

The G25 mirror section is XY(Y^3-X^3); the independent G4 section
is Z=0.  Three labelled normal meridians are retained.  Integer
Eisenstein matrices, explicit positive braid rewrites, and finite
permutation enumeration are used throughout.
"""

from pathlib import Path
from collections import deque
from itertools import product
import json, time
import numpy as np

ROOT = Path(__file__).parent


def ei(n):
    x = np.zeros((n, n, 2), dtype=np.int64)
    x[:, :, 0] = np.eye(n, dtype=np.int64)
    return x


def em(a, b):
    x, y = a[..., 0], a[..., 1]
    z, t = b[..., 0], b[..., 1]
    return np.stack([x @ z - y @ t, x @ t + y @ z - y @ t], -1)


def ep(a, n):
    x = ei(len(a))
    while n:
        if n & 1:
            x = em(x, a)
        a = em(a, a)
        n >>= 1
    return x


def generators(n):
    gs = []
    for i in range(n):
        g = ei(n)
        g[i, i] = [0, 1]
        if i:
            g[i, i - 1] = [-1, -1]
        if i + 1 < n:
            g[i, i + 1] = [1, 1]
        gs.append(g)
    return gs


def egroup(gs):
    ident = ei(len(gs[0]))
    out = {ident.tobytes(): ident}
    todo = deque([ident])
    while todo:
        x = todo.popleft()
        for g in gs:
            y = em(x, g)
            key = y.tobytes()
            if key not in out:
                out[key] = y
                todo.append(y)
    return list(out.values())


def positive_braid_proof(source, target):
    """Explicit proof using only ac=ca, aba=bab, bcb=cbc."""
    source = tuple(source)
    target = tuple(target)
    seen = {source: None}
    todo = deque([source])
    while todo:
        w = todo.popleft()
        if w == target:
            proof = []
            while seen[w] is not None:
                old, move = seen[w]
                proof.append(move)
                w = old
            proof = proof[::-1]
            w = list(source)
            for move in proof:
                i = move["at"]
                if move["kind"] == "commute":
                    assert abs(w[i] - w[i + 1]) > 1
                    w[i : i + 2] = w[i : i + 2][::-1]
                else:
                    a, b, c = w[i : i + 3]
                    assert a == c and abs(a - b) == 1
                    w[i : i + 3] = [b, a, b]
            assert tuple(w) == target
            return {"source": list(source), "target": list(target), "moves": proof}
        candidates = []
        for i in range(len(w) - 1):
            a, b = w[i : i + 2]
            if abs(a - b) > 1:
                candidates.append((w[:i] + (b, a) + w[i + 2 :], {"at": i, "kind": "commute"}))
        for i in range(len(w) - 2):
            a, b, c = w[i : i + 3]
            if a == c and abs(a - b) == 1:
                candidates.append((w[:i] + (b, a, b) + w[i + 3 :], {"at": i, "kind": "braid3"}))
        for y, move in candidates:
            if y not in seen:
                seen[y] = (w, move)
                todo.append(y)
    raise AssertionError("Positive braid words not equivalent")


def pm(a, b):
    return tuple(a[b[i]] for i in range(len(a)))


def pp(a, n):
    x = tuple(range(len(a)))
    while n:
        if n & 1:
            x = pm(x, a)
        a = pm(a, a)
        n >>= 1
    return x


def trans(n, i, j):
    a = list(range(n))
    a[i], a[j] = a[j], a[i]
    return tuple(a)


def pgroup(gs):
    ident = tuple(range(len(gs[0])))
    out = {ident}
    todo = deque([ident])
    while todo:
        x = todo.popleft()
        for g in gs:
            y = pm(x, g)
            if y not in out:
                out.add(y)
                todo.append(y)
    return out


def actual_normal_families():
    """Match B_i and the three diagonal traces to the actual PG2(3) normals."""
    inc = json.loads((ROOT.parent / "roots/incidence_slice.json").read_text())
    AM = np.array(inc["N_to_Allcock_columns"], dtype=np.int64).transpose(1, 0, 2)
    points = inc["projective_points_and_line_covectors"]
    normals = [1 + points.index(x) for x in inc["normal_points"]]
    assert not np.any(AM[normals])
    rows = (
        np.array(
            [
                [1] + [int(sum(x * y for x, y in zip(p, l)) % 3 == 0) for p in points]
                for l in points
            ],
            dtype=np.int64,
        )
        % 3
    )
    rank = 0
    for j in range(14):
        choices = np.flatnonzero(rows[rank:, j])
        if not len(choices):
            continue
        i = rank + int(choices[0])
        rows[[rank, i]] = rows[[i, rank]]
        rows[rank] = (rows[rank] * int(rows[rank, j])) % 3
        for k in range(13):
            if k != rank:
                rows[k] = (rows[k] - rows[k, j] * rows[rank]) % 3
        rank += 1
    assert rank == 7
    code = {tuple((np.array(x) @ rows[:rank]) % 3) for x in product(range(3), repeat=rank)}
    units = [(1, 0), (0, 1), (-1, -1), (-1, 0), (0, -1), (1, 1)]

    def lifts(root):
        amb = em(AM, root[:, None, :])[:, 0]
        pr = np.stack([-amb[:, 0] + 2 * amb[:, 1], -2 * amb[:, 0] + amb[:, 1]], -1)
        assert not np.any(pr % 3)
        pr //= 3
        ans = []
        for j in normals:
            for u in units:
                z = pr.copy()
                z[j] = u
                if tuple((z[:, 0] + z[:, 1]) % 3) in code:
                    norms = z[:, 0] ** 2 - z[:, 0] * z[:, 1] + z[:, 1] ** 2
                    assert int(sum(norms[1:]) - norms[0]) == 3
                    ans.append({"normal_index": j, "normal_unit": list(u)})
        assert len(ans) == 3 and len({a["normal_index"] for a in ans}) == 1
        return ans

    Bs = []
    for i in range(3):
        r = np.zeros((11, 2), dtype=np.int64)
        r[3 * i : 3 * i + 3] = [[2, 0], [-1, -2], [-1, 0]]
        Bs.append(lifts(r))
    assert len({x[0]["normal_index"] for x in Bs}) == 3
    ds = []
    for u in [(1, 0), (0, 1), (-1, -1)]:
        r = np.zeros((11, 2), dtype=np.int64)
        r[6] = [1 + u[0], u[1]]
        r[7] = [-1, -2]
        r[8] = [-1, 0]
        ll = lifts(r)
        assert ll[0]["normal_index"] == Bs[2][0]["normal_index"]
        ds.append(ll)
    fan = json.loads((ROOT.parent / "roots/central_word_fan_inherited_exact.json").read_text())
    assert fan["denominator_ninth_power_winding"] == -1
    return {
        "B1_B2_B3_ambient_lifts": Bs,
        "three_plane_diagonal_lifts": ds,
        "normal_indices_in_arm_order": [x[0]["normal_index"] for x in Bs],
        "fan_denominator_winding": -1,
        "resulting_three_normal_windings": [1, 1, 1],
    }


def main():
    started = time.monotonic()
    normal_families = actual_normal_families()
    print(
        "Actual B1,B2,B3 normal coordinates:",
        normal_families["normal_indices_in_arm_order"],
        flush=True,
    )
    two = generators(2)
    three = generators(3)
    g4 = egroup(two)
    g25 = egroup(three)
    assert len(g4) == 24 and len(g25) == 648
    a, b = two
    z3 = ep(em(a, b), 3)
    assert np.array_equal(z3, -ei(2))
    v2 = em(em(b, ep(a, 2)), b)
    assert np.array_equal(ep(v2, 2), ep(a, 2))
    assert len(egroup([a, v2])) == 6
    a, b, c = three
    z4 = ep(em(em(a, b), c), 4)
    omegaI = np.zeros_like(a)
    omegaI[:, :, 1] = np.eye(3, dtype=np.int64)
    assert np.array_equal(z4, omegaI)
    v = em(em(b, ep(a, 2)), b)
    assert np.array_equal(em(a, v), em(v, a))
    assert np.array_equal(ep(v, 2), ep(a, 2))
    normalizer = egroup([a, c, v])
    assert len(normalizer) == 54
    assert len([g for g in g25 if np.array_equal(em(g, a), em(a, g))]) == 54
    # In the a-mirror, orthogonal roots d=e3, t=(-1,theta,1)
    # make c=diag(omega,1), v=swap(d,t).
    basis = np.zeros((3, 2, 2), dtype=np.int64)
    basis[2, 0] = [1, 0]
    basis[:, 1] = [[-1, 0], [1, 2], [1, 0]]
    restricted = []
    for g in [a, c, v]:
        y = em(g, basis)
        h = np.stack([y[2] + y[0], -y[0]], axis=0)
        assert np.array_equal(em(basis, h), y)
        restricted.append(h)
    assert np.array_equal(restricted[0], ei(2))
    assert np.array_equal(restricted[2], np.array([[[0, 0], [1, 0]], [[1, 0], [0, 0]]]))
    assert len(egroup(restricted[1:])) == 18
    vw = [2, 1, 1, 2]
    proofs = {
        "z3_equals_a2_v": positive_braid_proof([1, 2] * 3, [1, 1] + vw),
        "a_commutes_v": positive_braid_proof([1] + vw, vw + [1]),
        "z4_equals_a2_vcvc": positive_braid_proof([1, 2, 3] * 4, [1, 1] + (vw + [3]) * 2),
        "B2_braid": positive_braid_proof((vw + [3]) * 2, ([3] + vw) * 2),
    }
    print("G4 order24, G25 order648; normalizers6,54; five-plane group18.", flush=True)
    print(
        "Exact positive braid proof lengths:",
        {k: len(p["moves"]) for k, p in proofs.items()},
        flush=True,
    )
    # Reflection-square quotient on nine points: S4 x S3 x C2.
    n = 9
    I = tuple(range(n))
    A = trans(n, 0, 1)
    B = trans(n, 1, 2)
    C = trans(n, 2, 3)
    P = trans(n, 4, 5)
    Q = trans(n, 5, 6)
    R = trans(n, 7, 8)
    group = pgroup([A, B, C, P, Q, R])
    assert len(group) == 288
    normals = [R, P, A]  # arm1,arm2,arm3
    centralizer = {g for g in group if all(pm(g, x) == pm(x, g) for x in normals)}
    assert len(centralizer) == 16 and len(pgroup(normals)) == 8
    diag = pm(pm(R, P), A)
    quotient = {min(g, pm(g, diag)) for g in centralizer}
    assert len(quotient) == 8
    V = pm(pm(B, pp(A, 2)), B)
    assert V == I
    Z4 = pp(pm(pm(A, B), C), 4)
    Z3 = pp(pm(P, Q), 3)
    assert Z4 == Z3 == I
    longM = [R, P, A]
    Delta3 = A
    # Fixed-normal relative loops vs actual ambient affine-chart transport.
    relative = [pm(P, A), pm(R, A), pm(R, P)]
    ambient = [pm(diag, x) for x in relative]
    assert ambient == normals
    assert pm(pm(ambient[0], ambient[1]), ambient[2]) == diag
    assert pm(pm(relative[0], relative[1]), relative[2]) == I
    assert pm(Delta3, longM[1]) == relative[0]
    assert pm(Delta3, longM[0]) == relative[1]
    assert all(min(x, pm(x, diag)) == min(y, pm(y, diag)) for x, y in zip(ambient, relative))
    assert all(min(x, pm(x, diag)) != min(I, diag) for x in normals)
    assert len({min(x, pm(x, diag)) for x in normals}) == 3
    print("Ambient reflection-square group S4 x S3 x C2: order288.", flush=True)
    print("Three-normal centralizer order16; diagonal quotient order8.", flush=True)
    print("Relative f bits: 011,101,110; ambient f bits:100,010,001; difference111.", flush=True)
    # Add the known scalar order-nine fixed-point isotropy. Its central
    # braid lift satisfies w^9=untouched normal, hence order18 after squares.
    n = 25
    AA = trans(n, 0, 1)
    BB = trans(n, 1, 2)
    CC = trans(n, 2, 3)
    PP = trans(n, 4, 5)
    QQ = trans(n, 5, 6)
    W = list(range(n))
    for i in range(7, 25):
        W[i] = 7 + (i - 7 + 1) % 18
    W = tuple(W)
    RR = pp(W, 9)
    extended = pgroup([AA, BB, CC, PP, QQ, W])
    assert len(extended) == 2592 and pp(W, 18) == tuple(range(n)) and RR != tuple(range(n))
    cen = {g for g in extended if all(pm(g, x) == pm(x, g) for x in [RR, PP, AA])}
    assert len(cen) == 144
    DD = pm(pm(RR, PP), AA)
    quo = {min(g, pm(g, DD)) for g in cen}
    assert len(quo) == 72
    assert min(pp(W, 9), pm(pp(W, 9), DD)) != min(tuple(range(n)), DD)
    print(
        "Including scalar fan isotropy: S4 x S3 x C18 order2592; centralizer144; diagonal quotient72.",
        flush=True,
    )
    # In final centre coordinates f123=(1,0), f213=(0,1).
    images = [[1, 0], [0, 1], [1, 1]]
    output = {
        "G4_order": 24,
        "G25_order": 648,
        "G4_normalizer_order": 6,
        "G25_normalizer_order": 54,
        "actual_normal_family_matching": normal_families,
        "five_plane_reflection_group_order": 18,
        "five_plane_polynomial": "X*Y*(Y^3-X^3)",
        "G4_Eisenstein_generators": [x.tolist() for x in two],
        "G25_Eisenstein_generators": [x.tolist() for x in three],
        "normalizer_generators": [x.tolist() for x in [a, c, v]],
        "mirror_plane_basis": basis.tolist(),
        "mirror_plane_restrictions": [x.tolist() for x in restricted],
        "positive_braid_proofs": proofs,
        "exact_braid_words": {
            "v": [2, 1, 1, 2],
            "z3": [1, 2] * 3,
            "z4": [1, 2, 3] * 4,
            "long_full_meridian": [1, 2] * 6 + [-1] * 3,
            "long_full_equivalent": [1] + vw * 2,
            "five_plane_scalar": [1, 2, 3] * 12 + [-1] * 3,
        },
        "reflection_square_local_order": 288,
        "normal_cube_order": 8,
        "normal_centralizer_order": 16,
        "normal_diagonal_quotient_order": 8,
        "small_permutations": {
            "a": list(A),
            "b": list(B),
            "c": list(C),
            "p": list(P),
            "q": list(Q),
            "r": list(R),
        },
        "normal_bits_order": ["nu1", "nu2", "nu3"],
        "long_full_meridian_bits": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "relative_f_bits": [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
        "ambient_f_bits": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "normal_frame_difference": [1, 1, 1],
        "quotient_centre_f123_f213": {
            "M_B1": images[0],
            "M_B2": images[1],
            "M_B3": images[2],
            "Delta1": images[0],
            "Delta2": images[1],
            "Delta3": images[2],
        },
        "arm_actions_on_quotient_centre": {
            "(12)": [[0, 1], [1, 0]],
            "(23)": [[1, 1], [0, 1]],
            "(123)": [[0, 1], [1, 1]],
        },
        "scalar_isotropy_extension_order": 2592,
        "scalar_isotropy_centralizer_order": 144,
        "scalar_isotropy_diagonal_quotient_order": 72,
        "fan_word_order_after_squares": 18,
        "warning": "The ambient square quotient imposes b^2=1 as well as a^2=c^2=1, hence v=1. Merely imposing v^2=1 in the tube presentation would give the wrong C2 x D8 quotient.",
        "scope": "Exact finite local calculation. Identification of the actual based fan paths is input from the separate exact geometric fan certificate; no complete global finite presentation is asserted.",
        "sources": ["https://webusers.imj-prg.fr/~michel.broue/brmaro.pdf"],
        "seconds": time.monotonic() - started,
    }
    (ROOT / "local_five_line_tube.json").write_text(json.dumps(output, indent=2) + "\n")
    print(
        "Saved local finite certificate; seconds", round(time.monotonic() - started, 3), flush=True
    )


if __name__ == "__main__":
    main()
