#!/usr/bin/env python3
"""Strict endpoint local folds for all ten Q-changing wall paths.

Certifies a complete local critical scheme (16 points), the sole retained
factor lambda(z)-s^3 near s=0, and all three origin-based point-push words.
All coefficient/parameter arithmetic is outward Arb or exact rational.
"""

from pathlib import Path
import flint, json, itertools, time, math, sys, argparse
import numpy as np
import scipy.linalg
import sympy as sy
import determinantal_mu3_star_certified as pl

P = Path(__file__).resolve().parent
t0 = time.monotonic()
flint.ctx.prec = 256
A = flint.arb
C = flint.acb
eps = A(2) ** -15
omega = C(-A(1) / 2, A(3).sqrt() / 2)
preview = json.loads((P / "determinantal_seventh_wall_preview.json").read_text())
rad = json.loads((P / "determinantal_mu3_radialization_certified.json").read_text())
ap = argparse.ArgumentParser()
ap.add_argument("--input", default="determinantal_seventh_wall_transport_0_10.json")
ap.add_argument("--output", default="determinantal_seventh_wall_local.json")
ap.add_argument("--partial", action="store_true")
args = ap.parse_args()
raw = (P / args.input).read_text()
try:
    transport = json.loads(raw)
except json.JSONDecodeError:
    assert args.partial
    tail = raw.split('"walls":[', 1)[1]
    rr = []
    dec = json.JSONDecoder()
    while True:
        tail = tail.lstrip(" \r\n,")
        if not tail.startswith("{"):
            break
        try:
            z, n = dec.raw_decode(tail)
        except json.JSONDecodeError:
            break
        rr.append(z)
        tail = tail[n:]
    transport = {"verified_transport": True, "walls": rr}
assert transport["verified_transport"] and (len(transport["walls"]) == 10 or args.partial)
triples = [
    tuple(t)
    for t in json.loads((P / "six_node_chart_pencil.json").read_text())[
        "squarefree_monomial_triples"
    ]
]
c0 = [20, 16, -25, -14, 1, 2, -22, 4, 7, 11]
perm = pl.perm
seen = set()
orbs = []
for i in range(30):
    if i in seen:
        continue
    o = [i, perm[i], perm[perm[i]]]
    orbs.append(o)
    seen.update(o)


def Y(xx):
    return list(xx) + [1 - sum(xx)]


def cubic(y, cc):
    return sum(c * y[i] * y[j] * y[k] for c, (i, j, k) in zip(cc, triples))


def crit(xx, cc):
    y = Y(xx)
    g = [C(0) for _ in range(5)]
    for cf, js in zip(cc, triples):
        for a in range(3):
            g[js[a]] += cf * y[js[(a + 1) % 3]] * y[js[(a + 2) % 3]]
    return [g[i] - g[4] for i in range(4)]


def jac(xx, cc):
    y = Y(xx)
    H = [[C(0) for _ in range(5)] for _ in range(5)]
    for cf, js in zip(cc, triples):
        for a in range(3):
            for b in range(3):
                if a != b:
                    H[js[a]][js[b]] += cf * y[js[3 - a - b]]
    return flint.acb_mat(
        [[H[i][j] - H[i][4] - H[4][j] + H[4][4] for j in range(4)] for i in range(4)]
    )


def kraw(x, ct, dc, zbox):
    ctC = [C(c) for c in ct]
    dcC = [C(c) for c in dc]
    delta = zbox - 1
    J0 = jac(x, ctC)
    J1 = jac(x, dcC)
    ji = J0.inv()
    inv = flint.acb_mat([[pl.mid(ji[i, j]) for j in range(4)] for i in range(4)])
    r0 = inv * flint.acb_mat([[v] for v in crit(x, ctC)])
    r1 = inv * flint.acb_mat([[v] for v in crit(x, dcC)])
    resid = [pl.ahi(r0[i, 0] + delta * r1[i, 0]) for i in range(4)]
    E0 = flint.acb_mat(4, 4)
    for i in range(4):
        E0[i, i] = 1
    E0 -= inv * J0
    E1 = -inv * J1
    L0 = []
    L1 = []
    for k in range(4):
        shifted = list(x)
        shifted[k] += 1
        L0.append(-inv * (jac(shifted, ctC) - J0))
        L1.append(-inv * (jac(shifted, dcC) - J1))
    rr = [4 * r + A("1e-60") for r in resid]
    for retry in range(8):
        bound = [
            [
                pl.ahi(E0[i, j] + delta * E1[i, j])
                + sum(pl.ahi(L0[k][i, j] + delta * L1[k][i, j]) * rr[k] for k in range(4))
                for j in range(4)
            ]
            for i in range(4)
        ]
        kr = [sum(bound[i][j] * rr[j] for j in range(4)) for i in range(4)]
        kk = max(kr[i] / rr[i] for i in range(4))
        needed = [resid[i] + kr[i] for i in range(4)]
        if kk < A(7) / 8 and all(needed[i] < rr[i] for i in range(4)):
            return [v + C(A(0, r), A(0, r)) for v, r in zip(x, rr)], rr, kk
        rr = [max(rr[i], 2 * needed[i]) for i in range(4)]
    raise AssertionError(("uniform Krawczyk failed", rr, kk))


def newton(xx, ct):
    x = [pl.mid(z) for z in xx]
    for _ in range(6):
        d = jac(x, [C(c) for c in ct]).inv() * flint.acb_mat(
            [[v] for v in crit(x, [C(c) for c in ct])]
        )
        x = [pl.mid(x[i] - d[i, 0]) for i in range(4)]
    return x


def mons(d):
    return [a for a in itertools.product(range(d + 1), repeat=4) if sum(a) == d]


m3, m5 = mons(3), mons(5)
where = {m: i for i, m in enumerate(m5)}
xx = sy.symbols("v0:4")
yy = list(xx) + [-sum(xx)]


def macaulay(cc):
    f = sy.expand(sum(c * yy[i] * yy[j] * yy[k] for c, (i, j, k) in zip(cc, triples)))
    gg = [sy.Poly(sy.diff(f, z), *xx).terms() for z in xx]
    M = np.zeros((56, 80), dtype=np.int64)
    for i, g in enumerate(gg):
        for j, mm in enumerate(m3):
            for nn, c in g:
                M[where[tuple(a + b for a, b in zip(mm, nn))], i * 20 + j] = int(c)
    return M


M0 = macaulay(c0)


def infinity(ct, dc):
    M1 = macaulay(ct)
    MD = M1 - M0
    # Numerical QR only chooses a minor. All invertibility and bounds below
    # are recomputed over QQ/Arb and do not trust the numerical rank.
    _, _, permutation = scipy.linalg.qr(M1.astype(float), pivoting=True, mode="economic")
    piv = [int(i) for i in permutation[:56]]
    mat = flint.fmpq_mat(M1[:, piv].tolist())
    assert mat.det() != 0
    err = mat.inv() * flint.fmpq_mat(MD[:, piv].tolist())
    norm = max(sum(abs(err[i, j]) for j in range(56)) for i in range(56))
    bound = A(norm) * eps * A(2).sqrt()
    assert bound < 1, ("infinity bound", bound)

    return {
        "macaulay_rank": 56,
        "pivot_columns": piv,
        "exact_row_norm": str(norm),
        "Neumann_bound_upper": str(bound.upper()),
        "minor_determinant": str(mat.det()),
    }


records = []
for rec in transport["walls"]:
    w = preview["wall_records"][rec["wall"]]
    wall = rec["wall"]
    assert wall == w["wall"]
    ct = w["target_cubic_coefficients"]
    dc = [a - b for a, b in zip(ct, c0)]
    I = w["triple"]
    target = [C(A(1) / 3) if i in I else C(0) for i in range(4)]
    assert ct[wall] == 0
    xs = [[C(A(re), A(im)) for re, im in row] for row in rec["end_x"]]
    rs = [A(v) for v in rec["end_radii"]]
    ktarget = next(k for k, o in enumerate(orbs) if o == w["radial_critical_orbit_zero_based"])
    zbox = C(A(1, eps), A(0, eps))
    centres = []
    boxes = []
    rads = []
    values = []
    maxk = A(0)
    for k in range(10):
        centre = target if k == ktarget else newton(xs[k][:4], ct)
        print("Local box", wall, k, flush=True)
        box, rr, kk = kraw(centre, ct, dc, zbox)
        pb, pr, pk = kraw(centre, ct, dc, C(1))
        serialization = A("1e-33") * max([A(1)] + [pl.ahi(z) for z in xs[k]])
        assert serialization < rs[k] / 100
        assert all(
            pl.ahi(xs[k][i] - centre[i]) + 2 * rs[k] + serialization < rr[i] for i in range(4)
        ), ("end not in uniform box", wall, k)
        deriv = cubic(Y(box), [C(d) for d in dc])
        val0 = C(0) if k == ktarget else cubic(Y(pb), [C(c) for c in ct])
        values.append(val0 + (zbox - 1) * deriv)
        if k == ktarget:
            exact_derivative = A(dc[wall]) / 27
            assert pl.ahi(deriv - C(exact_derivative)) < abs(exact_derivative) / 2
            cluster_upper = eps * A(2).sqrt() * pl.ahi(deriv)
        centres.append(centre)
        boxes.append(box)
        rads.append(rr)
        maxk = max(maxk, kk)
    for i in range(10):
        for j in range(i):
            assert any(
                pl.alo(centres[i][k] - centres[j][k]) > rads[i][k] + rads[j][k] for k in range(4)
            )
    oldnodes = [[C(int(i == j)) for i in range(4)] for j in range(5)] + [[C(A(1) / 5)] * 4]
    # The six old critical points stay Morse on the full parameter disc.
    assert all(sum(ct[k] for k, I0 in enumerate(triples) if i in I0) == 0 for i in range(5))
    assert all(sum(dc[k] for k, I0 in enumerate(triples) if i in I0) == 0 for i in range(5))
    oldk = A(0)
    cf = [C(c) + d * (zbox - 1) for c, d in zip(ct, dc)]
    for old in oldnodes:
        ji = jac(old, [C(c) for c in ct]).inv()
        inv = flint.acb_mat([[pl.mid(ji[i, j]) for j in range(4)] for i in range(4)])
        ee = flint.acb_mat(4, 4)
        for i in range(4):
            ee[i, i] = 1
        ee -= inv * jac(old, cf)
        bound = max(sum(pl.ahi(ee[i, j]) for j in range(4)) for i in range(4))
        assert bound < 1
        oldk = max(oldk, bound)
    for i in range(10):
        for old in oldnodes:
            assert any(pl.alo(centres[i][k] - old[k]) > rads[i][k] for k in range(4))
    other_lower = min(pl.alo(values[k]) for k in range(10) if k != ktarget)
    choices = [A(2) ** (-j) for j in range(12) if cluster_upper < (A(2) ** (-j)) ** 3 < other_lower]
    assert choices
    radius = min(choices)
    inf = infinity(ct, dc)
    # Endpoint root balls, with the exact homogeneous C3 phases.
    S = [None] * 31
    for k, o in enumerate(orbs):
        ss = xs[k][4] + C(A(0, 2 * rs[k]), A(0, 2 * rs[k]))
        for phase, j in enumerate(o):
            S[j] = omega**phase * ss
    S[30] = C(0)
    # Identify the endpoint's standard cut basis with the polynomial-braid
    # endpoint. The exact root boxes strictly separate every real projection.
    printed = [C(A(re), A(im)) for re, im in rec["end_s"]] + [C(0)]
    assert pl.order(S) == pl.order(printed)
    assert max(pl.ahi(S[j]) for j in orbs[ktarget]) < radius
    assert min(pl.alo(S[j]) for j in range(30) if j not in orbs[ktarget]) > radius
    full = rad["radialization_braid"] + rec["braid"]
    back = [-a for a in full[::-1]]
    words = []
    localbraids = []
    for j in orbs[ktarget]:
        root = S[j]
        tail = root * A(999) / 1000
        circle = pl.ahi(root) / 1000
        assert pl.ahi(root) + circle < radius
        assert all(pl.alo(root - S[k]) > 4 * circle for k in range(31) if k != j)
        end = S.copy()
        end[30] = tail
        word = pl.segment(S, end)
        cur = end
        for step in range(1, 65):
            end = S.copy()
            end[30] = (
                tail if step == 64 else root + (tail - root) * C(0, 2 * A.pi() * step / 64).exp()
            )
            word += pl.segment(cur, end)
            cur = end

        try:
            word += pl.segment(cur, S)
        except AssertionError:
            print(
                "RETURN DEBUG",
                wall,
                j,
                "root",
                root,
                "tail",
                tail,
                "A",
                cur[30] - cur[j],
                "B",
                S[30] - S[j],
                flush=True,
            )
            raise
        localbraids.append(word)
        words.append(pl.baseword(full + word + back))
    assert set(words) == {tuple(v) for v in w["three_local_meridians"]}
    assert words[0] == tuple(w["meridian_word_old30"])
    records.append(
        {
            "wall": wall,
            "verified_transport_word_replay": True,
            "three_local_meridians": [list(v) for v in words],
            "origin_point_push_braids": localbraids,
            "target_critical_orbit": orbs[ktarget],
            "parameter_disk_radius": "2^-15",
            "target_lambda_derivative_at_wall": str(exact_derivative),
            "uniform_critical_Krawczyk_max": str(maxk.upper()),
            "small_s_disk_radius": str(radius),
            "cluster_lambda_upper": str(cluster_upper.upper()),
            "other_lambda_lower": str(other_lower.lower()),
            "sixteen_critical_points_complete": True,
            "six_fixed_old_Hessian_Neumann_bound": str(oldk.upper()),
            "infinity_Macaulay_certificate": inf,
            "local_factor": "lambda(z)-s^3, lambda(1)=0, lambda_prime(1)!=0",
            "candidate_words_exactly_confirmed": True,
        }
    )
    print(
        "PASS LOCAL FOLD WALL",
        wall,
        "wordlens",
        [len(v) for v in words],
        "seconds",
        time.monotonic() - t0,
        flush=True,
    )
out = {
    "verified": len(records) == 10 and not args.partial,
    "partial": args.partial,
    "rho_is_killed": False,
    "ten_walls": records,
    "all_20_candidate_relations_confirmed": len(records) == 10,
    "scope": "The actual local total complement identifies each transported C3 triple; it does not kill the meridian or rho.",
    "seconds": time.monotonic() - t0,
}
(P / args.output).write_text(json.dumps(out, indent=2) + "\n")
print("PASS STRICT LOCAL FOLDS", len(records), "partial", args.partial, out["seconds"], flush=True)
