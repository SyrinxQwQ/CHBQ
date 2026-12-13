#!/usr/bin/env python3
"""Outward Arb certification of the C3-adapted origin-based star basis.

Starts with the independent strict polar radialization.  Tiny certified
root balls identify the exact C3 permutation; an equivariant affine
isotopy replaces the roots by explicit C3-symmetric points. Every polygonal
point-push loop is checked for separation and ALL shared-strand crossing
interval overlaps. Exact free-C2 replay gives the adapted basis and inverse.
"""

from pathlib import Path
import flint, json, time, math

P = Path(__file__).resolve().parent
t0 = time.monotonic()
flint.ctx.prec = 256
q = json.loads((P / "determinantal_mu3_radialization_certified.json").read_text())
cand = json.loads((P / "determinantal_mu3_star_basis_candidate.json").read_text())
A = flint.arb
C = flint.acb
rot = C(1, A(5) / 4)
omega = C(-A(1) / 2, A(3).sqrt() / 2)
idx = [
    (0, 1, 2),
    (0, 1, 3),
    (0, 1, 4),
    (0, 2, 3),
    (0, 2, 4),
    (0, 3, 4),
    (1, 2, 3),
    (1, 2, 4),
    (1, 3, 4),
    (2, 3, 4),
]
cc = [20, 16, -25, -14, 1, 2, -22, 4, 7, 11]


def grad(x):
    g = [C(0) for _ in range(5)]
    for js, c in zip(idx, cc):
        for a in range(3):
            g[js[a]] += c * x[js[(a + 1) % 3]] * x[js[(a + 2) % 3]]
    return g


def fun(x):
    g = grad(x)
    return [g[i] - g[4] for i in range(4)] + [
        sum(c * x[i] * x[j] * x[k] for (i, j, k), c in zip(idx, cc)) - 1
    ]


def jac(x):
    H = [[C(0) for _ in range(5)] for _ in range(5)]
    for js, c in zip(idx, cc):
        for a in range(3):
            for b in range(3):
                if a != b:
                    H[js[a]][js[b]] += c * x[js[3 - a - b]]
    return flint.acb_mat([[H[i][j] - H[4][j] for j in range(5)] for i in range(4)] + [grad(x)])


def mid(z):
    return C(z.real.mid(), z.imag.mid())


def ahi(z):
    return abs(z).upper()


def alo(z):
    return abs(z).lower()


X = []
small = []
U = []
for i, row in enumerate(q["radial_x"]):
    x = [C(A(re), A(im)) for re, im in row]
    oldrad = A(q["root_radius"][i])
    # 36 significant decimal digits enclose the original binary128 centre
    # to far better than this conservative relative serialization bound.
    serialization = A("1e-33") * max([A(1)] + [ahi(z) for z in x])
    assert serialization < oldrad / 100
    J = jac(x)
    Jinv = J.inv()
    Inv = flint.acb_mat([[mid(Jinv[a, b]) for b in range(5)] for a in range(5)])
    res = Inv * flint.acb_mat([[z] for z in fun(x)])
    rr = 4 * max(ahi(res[a, 0]) for a in range(5)) + A("1e-65")
    box = [z + C(A(0, rr), A(0, rr)) for z in x]
    E = flint.acb_mat(5, 5)
    for a in range(5):
        E[a, a] = 1
    E -= Inv * jac(box)
    kk = max(sum(ahi(E[a, b]) for b in range(5)) for a in range(5))
    assert kk < A(1) / 2
    assert max(ahi(res[a, 0]) for a in range(5)) + kk * rr < rr
    assert rr < oldrad / 4
    X.append(x)
    small.append(rr)
    U.append(grad(box)[4] / 3)
# Exact homogeneous scaling x -> omega^2 x and s -> omega s.
perm = []
for i in range(30):
    candidates = []
    for j in range(30):
        bound = max(ahi(omega**2 * X[i][k] - X[j][k]) for k in range(5)) + small[i]
        if bound < A(q["root_radius"][j]) / 2:
            candidates.append(j)
    assert len(candidates) == 1, (i, candidates)
    perm.append(candidates[0])
assert sorted(perm) == list(range(30)) and all(
    perm[perm[perm[i]]] == i and perm[i] != i for i in range(30)
)
S0 = U + [C(0)]
seen = set()
orbits = []
for i in range(30):
    if i in seen:
        continue
    o = [i, perm[i], perm[perm[i]]]
    orbits.append(o)
    seen.update(o)
# Rational representatives times exact omega. This isotopy is C3 equivariant.
S = [None] * 31
for k, o in enumerate(orbits):
    base = C(float(U[o[0]].real), float(U[o[0]].imag)) * C(1, A(k + 1) / 10000)
    for ell, j in enumerate(o):
        S[j] = omega**ell * base
S[30] = C(0)


def order(s):
    o = sorted(range(31), key=lambda i: float((rot * s[i]).real.mid()))
    assert all((rot * s[o[i]]).real.upper() < (rot * s[o[i + 1]]).real.lower() for i in range(30))
    return o


def dist_segment(a, b):
    d = b - a
    crude = alo(a) - ahi(d)
    if crude > 0:
        return crude
    dd = d.real * d.real + d.imag * d.imag
    if dd.lower() <= 0:
        return A(0)
    tt = -(a.real * d.real + a.imag * d.imag) / dd
    if tt.upper() < 0:
        return alo(a)
    if tt.lower() > 1:
        return alo(b)
    area = a.real * d.imag - a.imag * d.real
    return abs(area).lower() / dd.sqrt().upper()


minsep = A(1e10)
maxeventwidth = A(0)
segments = 0
crossingcount = 0


def segment(s, t):
    global minsep, maxeventwidth, segments, crossingcount
    ev = []
    os = order(s)
    ot = order(t)
    pos = {a: i for i, a in enumerate(os)}
    post = {a: i for i, a in enumerate(ot)}
    for i in range(31):
        for j in range(i):
            aa = s[i] - s[j]
            bb = t[i] - t[j]
            if s[i] is t[i] and s[j] is t[j]:
                d = alo(aa)
            else:
                d = dist_segment(aa, bb)
            assert d > 0, ("segment collision", i, j, d)
            minsep = min(minsep, d)
            a = rot * aa
            b = rot * bb
            sa = 1 if a.real.lower() > 0 else (-1 if a.real.upper() < 0 else 0)
            sb = 1 if b.real.lower() > 0 else (-1 if b.real.upper() < 0 else 0)
            assert sa and sb
            assert (sa > 0) == (pos[i] > pos[j]) and (sb > 0) == (post[i] > post[j])
            if sa == sb:
                continue
            ti = -a.real / (b.real - a.real)
            assert ti.lower() > 0 and ti.upper() < 1
            ev.append((ti, i, j))
            maxeventwidth = max(maxeventwidth, ti.rad() * 2)
    ev.sort(key=lambda e: e[0].lower())
    for k, (tt, i, j) in enumerate(ev):
        for uu, a, b in ev[k + 1 :]:
            if tt.overlaps(uu):
                assert len({i, j, a, b}) == 4, ("overlapping shared crossings", i, j, a, b)
    out = []
    o = os[:]
    for ti, i, j in ev:
        pi = o.index(i)
        pj = o.index(j)
        assert abs(pi - pj) == 1
        k = min(pi, pj)
        a, b = o[k : k + 2]
        d0 = rot * (s[a] - s[b])
        d1 = rot * (t[a] - t[b])
        at = d0 + (d1 - d0) * ti
        sign = 1 if at.imag.upper() < 0 else (-1 if at.imag.lower() > 0 else 0)
        assert sign
        out.append(sign * (k + 1))
        o[k : k + 2] = b, a
    assert o == ot
    segments += 1
    crossingcount += len(out)
    return out


E = segment(S0, S)
B = q["radialization_braid"] + E
Bi = [-a for a in B[::-1]]
fixed = q["fixed_strand_position_one_based"]


def red(*ps):
    a = []
    for p in ps:
        for x in p:
            if a and a[-1] == x:
                a.pop()
            else:
                a.append(x)
    return tuple(a)


def artin(word):
    T = [(i + 1,) for i in range(31)]
    for a in word:
        j = abs(a) - 1
        x, y = T[j : j + 2]
        T[j : j + 2] = (red(x, y, x), x) if a > 0 else (y, red(y, x, y))
    return T


def baseword(w):
    a = artin(w)[fixed - 1]
    assert a == a[::-1] and a[len(a) // 2] == fixed
    return red([x - (x > fixed) for x in a[: len(a) // 2] if x != fixed])


Gs = []
pushwords = []
for j in range(30):
    target = S[j]
    tail = target * A(999) / 1000
    rr = ahi(target) / 1000
    assert all(alo(target - S[k]) > 4 * rr for k in range(31) if k != j)
    cur = S
    end = S.copy()
    end[30] = tail
    w = segment(cur, end)
    cur = end
    # A regular 64-gon encloses the target once and stays in its isolated disc.
    for k in range(1, 65):
        end = S.copy()
        end[30] = tail if k == 64 else target + (tail - target) * (C(0, 2 * A.pi() * k / 64)).exp()
        w += segment(cur, end)
        cur = end
    w += segment(cur, S)
    g = baseword(B + w + Bi)
    assert len(g) % 2 == 1 and g == g[::-1]
    Gs.append(g)
    pushwords.append(w)
    print(
        "Certified origin noose", j, "wordlen", len(g), "seconds", time.monotonic() - t0, flush=True
    )
# Use the same candidate sector representatives, but check exact angular order
# indirectly: one representative from every exact C3 orbit is sufficient.
reps = cand["ten_representatives_zero_based"]
assert len(reps) == 10
assert {min([j, perm[j], perm[perm[j]]]) for j in reps} == {min(o) for o in orbits}
# Pullback action is inverse positive rotation.
adapted = []
ids = []
for j in reps:
    for k in (0, 2, 1):
        ids.append(j if k == 0 else (perm[j] if k == 1 else perm[perm[j]]))
        adapted.append(Gs[ids[-1]])
assert set(adapted) == set(Gs)
GG = adapted[:]
LL = [(j + 1,) for j in range(30)]
reduction = []
while max(map(len, GG)) > 1:
    best = (0, None)
    for i, g in enumerate(GG):
        for j, h in enumerate(GG):
            if i == j:
                continue
            word = red(h, g, h)
            d = len(g) - len(word)
            if d > best[0]:
                best = (d, (i, j, word))
    assert best[0]
    i, j, w = best[1]
    GG[i] = w
    LL[i] = red(LL[j], LL[i], LL[j])
    reduction.append([i, j])
Inv = [None] * 30
for g, w in zip(GG, LL):
    Inv[g[0] - 1] = w
sub = lambda w, aa: red(*(aa[j - 1] for j in w))
for i, w in enumerate(Inv):
    assert sub(w, adapted) == (i + 1,)
for i, w in enumerate(adapted):
    assert sub(w, Inv) == (i + 1,)
Aact = []
for word in Inv:
    shifted = [3 * ((j - 1) // 3) + ((j - 1) % 3 + 1) % 3 + 1 for j in word]
    Aact.append(sub(shifted, adapted))
preview = json.loads((P / "determinantal_mu3_action_candidate.json").read_text())
assert Aact == [tuple(w) for w in preview["action"]]
assert adapted == [tuple(w) for w in cand["adapted_basis_words"]]
out = {
    "verified": True,
    "rho_is_killed": False,
    "rho_order": 3,
    "precision_bits": 256,
    "exact_C3_root_permutation_zero_based": perm,
    "root_radius_upper": [str(r) for r in small],
    "equivariant_perturbation_braid": E,
    "radialization_braid": q["radialization_braid"],
    "all_origin_point_push_braids": pushwords,
    "adapted_basis_words": [list(w) for w in adapted],
    "old_generators_in_adapted_basis": [list(w) for w in Inv],
    "adapted_radial_ids": ids,
    "basis_reduction_partial_conjugations": reduction,
    "action": [list(w) for w in Aact],
    "candidate_action_exactly_confirmed": True,
    "candidate_adapted_basis_exactly_confirmed": True,
    "certified_polygon_segments": segments,
    "certified_crossings": crossingcount,
    "minimum_separation_lower": str(minsep.lower()),
    "maximum_crossing_interval_width": str(maxeventwidth.upper()),
    "seconds": time.monotonic() - t0,
    "scope": "Actual C3 action and origin-based free-C2 basis; no assertion that rho=1 in Q9.",
}
(P / "determinantal_mu3_star_certified.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS CERTIFIED C3 STAR BASIS AND EXACT ACTION", out["seconds"], flush=True)
