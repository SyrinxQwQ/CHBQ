#!/usr/bin/env python3
"""Arb univariate fallback for certified transport of the D24 roots.

For every accepted segment, disjoint fixed root discs satisfy a uniform
Rouche inequality for the entire parameter disc containing that segment.
No Lagrange multiplier coordinates are used.
"""

import argparse, json, math, time
from pathlib import Path
import flint

P = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--branch", type=int, default=0)
ap.add_argument("--bits", type=int, default=384)
ap.add_argument("--max-steps", type=int, default=20000)
ap.add_argument("--rho-power", type=int, default=1)
ap.add_argument("--preview", action="store_true")
args = ap.parse_args()
flint.ctx.prec = args.bits
started = time.monotonic()
a = flint.arb
c = flint.acb
cp = flint.acb_poly
j = json.loads((P / "eight_dual_plane.json").read_text())
terms = {tuple(m): int(k) for m, k in j["terms"]}
n = 24
lc = terms[n, 0]
ps = [cp([flint.fmpq(terms.get((i, k), 0), lc) for k in range(n + 1 - i)]) for i in range(n + 1)]
pvs = [p.derivative() for p in ps]
rotate = c(1, 1.25)


def polynomial(v):
    return cp([p(v) for p in ps])


def vmax(z):
    return float(z.abs_upper())


def vmin(z):
    return float(z.abs_lower())


def dyad(x):
    return math.ldexp(1.0, math.floor(math.log2(x)))


def order(roots):
    return sorted(range(n), key=lambda k: float((rotate * roots[k]).real))


def shift_rows(v):
    pp = [p(cp([v, 1])) for p in ps]
    return [cp([pp[i][k] for i in range(n + 1 - k)]) for k in range(n + 1)]


def disc_data(roots, v):
    rows = shift_rows(v)
    data = []
    for i, z in enumerate(roots):
        sep = min(vmin(z - w) for k, w in enumerate(roots) if k != i)
        r = dyad(sep / 4)
        tt = [p(cp([z, 1])) for p in rows]
        for shrink in range(20):
            radii = [a(1)]
            for k in range(n):
                radii.append(radii[-1] * r)
            bounds = [
                sum((row[k].abs_upper() * radii[k] for k in range(len(row))), a(0)) for row in tt
            ]
            dom = tt[0][1].abs_lower() * r
            rem = tt[0][0].abs_upper() + sum(
                (tt[0][k].abs_upper() * radii[k] for k in range(2, len(tt[0]))), a(0)
            )
            if rem < a("0.45") * dom:
                break
            r /= 2
        else:
            raise RuntimeError("base root disc dominance")
        data.append((z, r, dom, rem, bounds))
    return data


def taylor_data(roots, v):
    rows = shift_rows(v)
    return [[p(cp([z, 1])) for p in rows] for z in roots]


def moving_tube(tt, du, dv):
    up = [c(1)]
    vp = [c(1)]
    for k in range(n):
        up.append(up[-1] * du)
        vp.append(vp[-1] * dv)
    residual = [c(0) for k in range(n + 1)]
    derivative = [c(0) for k in range(n)]
    for l, row in enumerate(tt):
        for k in range(len(row)):
            residual[k + l] += row[k] * up[k] * vp[l]
            if k:
                derivative[k + l - 1] += k * row[k] * up[k - 1] * vp[l]
    den = tt[0][1].abs_lower()
    m0 = sum((z.abs_upper() for z in residual), a(0)) / den
    m1 = sum((z.abs_upper() for z in derivative[1:]), a(0)) / den
    if not m1 < a("0.6"):
        return None
    r = max(float((4 * m0 / (1 - m1)).upper()), 1e-55)
    R = du.abs_upper() + r
    V = dv.abs_upper()
    rp = [a(1)]
    vp = [a(1)]
    for k in range(n):
        rp.append(rp[-1] * R)
        vp.append(vp[-1] * V)
    curvature = (
        sum(
            (
                k * (k - 1) * row[k].abs_upper() * rp[k - 2] * vp[l]
                for l, row in enumerate(tt)
                for k in range(2, len(row))
            ),
            a(0),
        )
        / den
    )
    bound = m0 / r + m1 + curvature * r / 2
    contraction = m1 + curvature * r
    if bound < a("0.8") and contraction < a("0.8"):
        return r, float(contraction.upper())
    return None


def segment_separation(p, q):
    # The center-chord difference p+s(q-p), 0<=s<=1.
    d = q - p
    den = (d * d.conjugate()).real
    if den.contains(0):
        return p.abs_lower() - d.abs_upper()
    num = -(p * d.conjugate()).real
    if num.upper() < 0:
        return p.abs_lower()
    if num.lower() > den.upper():
        return q.abs_lower()
    # Distance to the entire supporting line is a valid lower bound,
    # including the cases where the minimizing parameter straddles 0 or 1.
    cross = (p * d.conjugate()).imag
    return cross.abs_lower() / den.sqrt().upper()


def uniform_ok(data, dv):
    r = dv.abs_upper()
    worst = 0.0
    for z, ur, dom, rem, bs in data:
        val = a(0)
        for k in range(len(bs) - 1, 0, -1):
            val = (val + bs[k]) * r
        ratio = (rem + val) / dom
        if not ratio < a("0.8"):
            return False, 1.0
        worst = max(worst, float(ratio.upper()))
    return True, worst


def newton(f, z):
    fd = f.derivative()
    for k in range(25):
        w = (z - f(z) / fd(z)).mid()
        if vmax(w - z) < 1e-75:
            return w
        z = w
    return z


def point_enclosure(f, z):
    fd = f.derivative()
    der = fd(z)
    res = f(z)
    base = vmax(res / der)
    r = max(base * 8, 1e-65 * (1 + vmax(z)))
    for k in range(20):
        box = c(a(0, r), a(0, r))
        K = -res / der + (1 - fd(z + box) / der) * box
        if K.real.abs_upper() < r and K.imag.abs_upper() < r:
            return z + K
        r *= 2
    raise RuntimeError("endpoint Krawczyk failed")


def braid_step(old, new, old_order):
    events = []
    for i in range(n):
        for k in range(i):
            p = rotate * (old[i] - old[k])
            q = rotate * (new[i] - new[k])
            if p.real.contains(0) or q.real.contains(0):
                return None
            if (p.real > 0) != (q.real > 0):
                t = p.real / (p.real - q.real)
                im = p.imag + t * (q.imag - p.imag)
                if im.contains(0) or not (0 < t < 1):
                    return None
                left = i if p.real < 0 else k
                left_im = im if left == i else -im
                sign = 1 if left_im < 0 else -1
                events.append((t, i, k, sign))
    events.sort(key=lambda e: float(e[0].mid()))
    if any(not events[j][0] < events[j + 1][0] for j in range(len(events) - 1)):
        return None
    cur = old_order[:]
    word = []
    for t, i, k, sgn in events:
        pi = cur.index(i)
        pk = cur.index(k)
        if abs(pi - pk) != 1:
            return None
        ix = min(pi, pk)
        word.append(sgn * (ix + 1))
        cur[ix], cur[ix + 1] = cur[ix + 1], cur[ix]
    if cur != order(new):
        return None
    return word, cur


v = c(0, 1 / 64)
f = polynomial(v)
initial = f.roots(tol=a("1e-90"), maxprec=4096)
assert len(initial) == n
roots = [z.mid() for z in initial]
initial_order = order(roots)
roots = [roots[i] for i in initial_order]
current_enclosures = [initial[i] for i in initial_order]
ordering = list(range(n))
branches = json.loads((P / "eight_presentation/braid_local_discs.json").read_text())["local_discs"]
b = branches[args.branch]
bc = c(float.fromhex(b["v_real_hex"]), float.fromhex(b["v_imag_hex"]))
rho = float.fromhex(b["v_radius_hex"]) / 2**args.rho_power
target = bc + (v - bc) * (a(rho) / (v - bc).abs_upper())
origin = v
total = target - v
t = 0.0
h = 0.02
steps = 0
rejects = 0
word = []
records = []
maxratio = 0.0
print("START", args.branch, "target", target, "seconds", time.monotonic() - started, flush=True)
while t < 1:
    if steps >= args.max_steps:
        raise RuntimeError("max steps")
    h = min(h, 1 - t)
    data = None if args.preview else taylor_data(roots, v)
    while True:
        vend = (origin + total * a(t + h)).mid()
        dv = vend - v
        ok, ratio = True, 0.0
        if ok:
            fend = polynomial(vend)
            pv = cp([p(v) for p in pvs])
            fd = polynomial(v).derivative()
            new = [newton(fend, (z - pv(z) / fd(z) * dv).mid()) for z in roots]
            try:
                enclosures = [point_enclosure(fend, z) for z in new]
            except RuntimeError:
                rejects += 1
                h /= 2
                if h < 2**-50:
                    raise
                continue
            new_order = order(new)
            if not all(
                (rotate * enclosures[new_order[i]]).real
                < (rotate * enclosures[new_order[i + 1]]).real
                for i in range(n - 1)
            ):
                rejects += 1
                h /= 2
                continue
            if not args.preview:
                tube = [moving_tube(tt, w - z, dv) for tt, z, w in zip(data, roots, new)]
                ok = all(x is not None for x in tube)
                if ok:
                    radii = [x[0] for x in tube]
                    ratio = max(x[1] for x in tube)
                    ok = all(
                        segment_separation(roots[i] - roots[k], new[i] - new[k])
                        > radii[i] + radii[k]
                        for i in range(n)
                        for k in range(i)
                    )
                    if ok:
                        ok = all(
                            (e - z).abs_upper() < r
                            for e, z, r in zip(current_enclosures, roots, radii)
                        )
                    if ok:
                        ok = all((e - z).abs_upper() < r for e, z, r in zip(enclosures, new, radii))
            else:
                ok = all(
                    vmin(enclosures[i] - enclosures[k]) > 0 for i in range(n) for k in range(i)
                )
            if ok:
                br = braid_step(roots, new, ordering)
                if br is not None:
                    break
        rejects += 1
        h /= 2
        if h < 2**-50:
            raise RuntimeError(("tiny step", t))
    ww, ordering = br
    word.extend(ww)
    t = min(1.0, t + h)
    v = vend
    roots = new
    current_enclosures = enclosures
    steps += 1
    maxratio = max(maxratio, ratio)
    records.append([t, h, ratio])
    h = min(h * 1.6, 0.05)
    if steps % 25 == 0 or t == 1:
        print(
            "STEP",
            steps,
            "t",
            t,
            "h",
            h,
            "rejects",
            rejects,
            "word",
            len(word),
            "seconds",
            time.monotonic() - started,
            flush=True,
        )
uc = c(float.fromhex(b["u_real_hex"]), float.fromhex(b["u_imag_hex"]))
ur = float.fromhex(b["u_radius_hex"])
assert (v - bc).abs_upper() < float.fromhex(b["v_radius_hex"])
inside = [i for i, z in enumerate(enclosures) if (z - uc).abs_upper() < ur]
assert all(i in inside or (z - uc).abs_lower() > ur for i, z in enumerate(enclosures))
positions = sorted(ordering.index(i) + 1 for i in inside)
assert len(positions) == 2 and positions[1] == positions[0] + 1
out = {
    "algorithm_version": 3,
    "verified": not args.preview,
    "verified_tubes": not args.preview,
    "verified_braid": not args.preview,
    "scope": "Uniform moving Krawczyk discs, explicit endpoint identity checks, certified polygon separation and crossing signs/order",
    "branch": args.branch,
    "id": args.branch,
    "exponent": b["exponent"],
    "adjacent_pair": positions,
    "base_v": [0, 1 / 64],
    "projection_rotation": [1, 1.25],
    "steps": steps,
    "rejects": rejects,
    "seconds": time.monotonic() - started,
    "max_contraction": maxratio,
    "positions": positions,
    "braid": word,
    "records": records,
}
(P / f"eight_direct_transport_branch{args.branch}.json").write_text(
    json.dumps(out, indent=2) + "\n"
)
print("END", positions, "seconds", out["seconds"], flush=True)
