#!/usr/bin/env python3
"""Exact cyclotomic tests of the E7 order-nine meridian fan.

All zero tests and polynomial operations are in Q[zeta_36].  Signs use
outward-rounded mpmath interval arithmetic, after exact zero removal.
The quadratic cone-intersection criterion uses no sampled path points.
"""

import argparse, json, math, time
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import numpy as np
import sympy as sp
from mpmath import iv

D = Path(__file__).parent
iv.dps = 75


class K:
    __slots__ = ("a", "d")

    def __init__(self, a=0, d=1):
        if isinstance(a, K):
            self.a, self.d = a.a, a.d
            return
        if isinstance(a, (Fraction, sp.Rational)):
            n, q = int(a.numerator), int(a.denominator)
            a = n
            d *= q
        if isinstance(a, (int, np.integer)):
            a = (int(a),) + (0,) * 11
        a = tuple(map(int, a))
        assert len(a) == 12 and d
        d = int(d)
        if d < 0:
            a = tuple(-x for x in a)
            d = -d
        g = math.gcd(d, math.gcd(*a))
        self.a = tuple(x // g for x in a)
        self.d = d // g

    def __bool__(self):
        return any(self.a)

    def __add__(self, b):
        b = K(b)
        g = math.gcd(self.d, b.d)
        s = b.d // g
        t = self.d // g
        return K(tuple(x * s + y * t for x, y in zip(self.a, b.a)), self.d * s)

    __radd__ = __add__

    def __neg__(self):
        return K(tuple(-x for x in self.a), self.d)

    def __sub__(self, b):
        return self + -K(b)

    def __rsub__(self, b):
        return K(b) + -self

    def __mul__(self, b):
        b = K(b)
        if not self or not b:
            return K()
        v = [0] * 23
        for i, x in enumerate(self.a):
            if x:
                for j, y in enumerate(b.a):
                    if y:
                        v[i + j] += x * y
        for k in range(22, 11, -1):
            v[k - 6] += v[k]
            v[k - 12] -= v[k]
        return K(v[:12], self.d * b.d)

    __rmul__ = __mul__

    def __truediv__(self, b):
        assert isinstance(b, (int, np.integer)) and b
        return K(self.a, self.d * int(b))

    def __eq__(self, b):
        b = K(b)
        return self.a == b.a and self.d == b.d

    def __hash__(self):
        return hash((self.a, self.d))

    def conj(self):
        return sum((q * Z[(-k) % 36] for k, q in enumerate(self.a)), K()) / self.d

    def re(self):
        return (self + self.conj()) / 2

    def im(self):
        return (self - self.conj()) * (-Z[9]) / 2

    def encoded(self):
        return {"numerator": self.a, "denominator": self.d}

    def approx(self):
        import cmath

        z = cmath.exp(2j * math.pi / 36)
        return sum(x * z**i for i, x in enumerate(self.a)) / self.d


Z = [K(1)]
z = K((0, 1) + (0,) * 10)
for _ in range(35):
    Z.append(Z[-1] * z)
assert Z[35] * z == 1 and Z[12] * Z[12] + Z[12] + 1 == 0
omega = Z[12]
sqrt3 = Z[3] + Z[33]
lam = Z[32]
assert sqrt3 * sqrt3 == 3
ziv = iv.mpc(iv.cos(iv.pi / 18), iv.sin(iv.pi / 18))
zivs = [ziv**k for k in range(12)]
sign_count = 0


@lru_cache(maxsize=None)
def sign(a):
    global sign_count
    a = K(a)
    if not a:
        return 0
    assert a == a.conj()
    val = sum((iv.mpf(x) * zz for x, zz in zip(a.a, zivs)), iv.mpc(0)) / a.d
    sign_count += 1
    if val.real.a > 0:
        return 1
    if val.real.b < 0:
        return -1
    raise ArithmeticError(("Unresolved interval sign", a.encoded(), str(val)))


def norm(a):
    return a * a.conj()


def e(a):
    return K(a[0]) + int(a[1]) * omega


def vadd(x, y):
    return [a + b for a, b in zip(x, y)]


def vsub(x, y):
    return [a - b for a, b in zip(x, y)]


def scale(c, x):
    return [c * a for a in x]


def matvec(M, x):
    return [sum((a * b for a, b in zip(row, x)), K()) for row in M]


def h(x, y):
    return sum((a.conj() * b for a, b in zip(x, matvec(G, y))), K())


def reflect(r, x):
    return vadd(x, scale((omega - 1) * h(r, x) / 3, r))


base = json.loads((D / "y333_in_N.json").read_text())
inc = json.loads((D / "incidence_slice.json").read_text())
cw = json.loads((D / "central_words_linear.json").read_text())


def read_fan(long_only):
    file = (
        "central_word_fan_long_candidates.json" if long_only else "central_word_fan_candidates.json"
    )
    return json.loads((D / file).read_bytes())


fan = read_fan(False)
G = [[e(a) for a in row] for row in base["N_hermitian_gram"]]
W = [[e(a) for a in row] for row in cw["f123"]["base_word_matrix"]]
T = np.array(inc["N_to_Allcock_columns"], dtype=object).transpose(1, 0, 2)
T = T[[i for i in range(14) if T[i].any()]]
TR = sp.zeros(22)
for i in range(11):
    for j in range(11):
        a, b = map(int, T[i, j])
        TR[2 * i, 2 * j] = a
        TR[2 * i, 2 * j + 1] = -b
        TR[2 * i + 1, 2 * j] = b
        TR[2 * i + 1, 2 * j + 1] = a - b
ta = sp.Matrix([4 if i == 0 else 1 if i % 2 == 0 else 0 for i in range(22)])
tb = sp.eye(22)[:, 0]
aa = TR.inv() * ta
bb = TR.inv() * tb
tau = [
    K(aa[2 * i]) + K(aa[2 * i + 1]) * omega + (K(bb[2 * i]) + K(bb[2 * i + 1]) * omega) * sqrt3
    for i in range(11)
]
assert tau[0:3] == tau[3:6] == tau[6:9]  # all arm permutations fix the basepoint
p = [K() for _ in range(11)]
wp = tau
for k in range(9):
    p = vadd(p, scale(Z[(4 * k) % 36], wp))
    wp = matvec(W, wp)
p = [a / 9 for a in p]
assert matvec(W, p) == scale(lam, p)
pp = h(p, p)
assert sign(pp) < 0 and h(p, tau) == pp
assert h(tau, tau) == -9 - 8 * sqrt3
roots = {n: [e(a) for a in v] for n, v in zip(base["Y333_labels"], base["Y333_root_columns"])}


def check_fan(long_only, project=None):
    fan = read_fan(long_only)
    candidates = [[e(a) for a in v] for v in fan["union_root_columns"]]
    Au = [h(u, p) for u in candidates]
    fixed = [k for k, a in enumerate(Au) if not a]
    assert len(fixed) == (4 if long_only else 2)
    d3 = roots["d3"]
    t3 = [K() for _ in range(11)]
    t3[6] = K(1)
    t3[7] = -1 - 2 * omega
    t3[8] = K(-1)
    B2 = [K() for _ in range(11)]
    B2[3] = K(2)
    B2[4] = -1 - 2 * omega
    B2[5] = K(-1)
    assert not h(d3, p) and not h(t3, p) and not h(d3, t3)
    assert h(d3, tau) == 1 + 2 * omega
    assert h(t3, tau) == (1 + 2 * omega) * (2 + sqrt3)
    assert h(B2, tau) == (1 + 2 * omega) * (1 + sqrt3)
    assert h(B2, B2) == 6 and not h(B2, p) and not h(B2, d3) and not h(B2, t3)
    qB2 = vsub(tau, scale(h(B2, tau) / 6, B2))
    qplane = vsub(tau, vadd(scale(h(d3, tau) / 3, d3), scale(h(t3, tau) / 3, t3)))
    start_point = project(B2, d3, t3, candidates, fixed, long_only) if project else tau
    word = cw["f123"]["base_word"]
    prefix_roots = []
    ends = [start_point]
    feet = []
    segments = []
    # Apply the prefix in the correct left-to-right matrix order.
    prefix = []

    def pref(v):
        for tag in reversed(prefix):
            v = reflect(roots[tag], v)
        return v

    for j, tag in enumerate(word):
        r = roots[tag]
        q = vsub(start_point, scale(h(r, start_point) / 3, r))
        y0 = pref(start_point)
        yq = pref(q)
        y1 = pref(reflect(r, start_point))
        ur = pref(r)
        assert y0 == ends[-1]
        feet.append(yq)
        ends.append(y1)
        prefix_roots.append(ur)
        segments.extend([(j, 0, y0, vsub(yq, y0)), (j, 1, yq, vsub(y1, yq))])
        prefix.append(tag)
    assert ends[-1] == matvec(W, start_point)

    # Rational ball centres, exact algebraic enclosure of every vertex.
    radius_records = []
    for k, ball in enumerate(fan["balls"]):
        c = [e(a) for a in ball["center_E_N"]]
        cc = h(c, c)
        assert sign(cc) < 0
        verts = [p, ends[k]] + ([feet[k - 1]] if k else []) + ([feet[k]] if k < 7 else [])
        if k == 0 and not project:
            verts.extend([vsub(start_point, scale(h(r, start_point) / 3, r)) for r in [d3, t3]])
            verts.extend([qB2, qplane])
        values = []
        for v in verts:
            vv = h(v, v)
            assert sign(vv) < 0
            margin = 31 * cc * vv - 20 * norm(h(c, v))
            assert sign(margin) > 0
            values.append(margin.encoded())
        radius_records.append({"ball": k, "strict_radius_margin_polynomials": values})
    print("Exact ball enclosures PASS; candidate mirrors", len(candidates), flush=True)

    def radical_sign(a, b, d):
        """Sign(a+b*sqrt(d)) for real a,b and d>0, using field operations."""
        sa, sb = sign(a), sign(b)
        if not sb:
            return sa
        if not sa:
            return sb
        if sa == sb:
            return sa
        return sa * sign(a * a - b * b * d)

    def positive_at_roots(F, H):
        """Return bad real roots in open(0,1) with F=0,H<=0."""
        f0, f1, f2 = F
        h0, h1, h2 = H
        bad = []
        tested = 0
        if not f2:
            if not f1:
                assert f0  # no identically-real image occurs in these data
                return bad, tested
            if sign(-f0) * sign(f1) > 0 and sign(f1 + f0) * sign(f1) > 0:
                tested += 1
                hh = h2 * f0 * f0 - h1 * f0 * f1 + h0 * f1 * f1
                if sign(hh) <= 0:
                    bad.append("linear")
            return bad, tested
        dis = f1 * f1 - 4 * f2 * f0
        sd = sign(dis)
        if sd < 0:
            return bad, tested
        if sd == 0:
            if sign(-f1) * sign(f2) > 0 and sign(2 * f2 + f1) * sign(f2) > 0:
                tested += 1
                hh = h2 * f1 * f1 - 2 * h1 * f1 * f2 + 4 * h0 * f2 * f2
                if sign(hh) <= 0:
                    bad.append("double")
            return bad, tested
        for s in [-1, 1]:
            if radical_sign(-f1, K(s), dis) * sign(f2) <= 0:
                continue
            if radical_sign(2 * f2 + f1, K(-s), dis) * sign(f2) <= 0:
                continue
            tested += 1
            B = h1 * f2 - h2 * f1
            A = -f1 * B + 2 * f2 * (h0 * f2 - h2 * f0)
            if radical_sign(A, s * B, dis) <= 0:
                bad.append("quadratic " + str(s))
        return bad, tested

    records = []
    bad = []
    boundary_bad = []
    tested_total = 0
    if not project:
        # Also transport the two endpoint-root meridians from the usual start_point paths.
        if not long_only:
            for j, r in enumerate([d3, t3], 7):
                q = vsub(start_point, scale(h(r, start_point) / 3, r))
                segments.append((j, 0, start_point, vsub(q, start_point)))
        segments.extend(
            [
                (9, 0, start_point, vsub(qB2, start_point)),
                (10, 0, start_point, vsub(qplane, start_point)),
            ]
        )
    start = time.time()
    for it, (j, side, y0, dy) in enumerate(segments):
        c0, c1 = h(p, y0), h(p, dy)
        count = 0
        end_roots = []
        for k, u in enumerate(candidates):
            A = Au[k]
            if not A:
                continue
            b0, b1 = h(u, y0), h(u, dy)
            aconj = A.conj()
            C = [
                pp * b0 * c0.conj() * aconj,
                pp * (b1 * c0.conj() + b0 * c1.conj()) * aconj,
                pp * b1 * c1.conj() * aconj,
            ]
            F = [v.im() for v in C]
            H = [v.re() for v in C]
            failures, nt = positive_at_roots(F, H)
            count += nt
            if failures:
                bad.append({"segment": [j, side], "root": k, "failures": failures})
            for end in [0, 1]:
                ff = F[0] if not end else sum(F, K())
                hh = H[0] if not end else sum(H, K())
                if not ff:
                    sh = sign(hh)
                    if sh < 0:
                        boundary_bad.append({"segment": [j, side], "root": k, "endpoint": end})
                    if sh == 0:
                        end_roots.append([end, k])
        records.append(
            {
                "segment": [j, side],
                "real_axis_crossings_in_open_segment": count,
                "boundary_root_incidence": end_roots,
            }
        )
        tested_total += count
        print(
            "Segment",
            j,
            side,
            "all roots PASS" if not bad and not boundary_bad else "FAIL",
            "axis crossings",
            count,
            "seconds",
            round(time.time() - start, 1),
            flush=True,
        )
    assert not bad and not boundary_bad
    if long_only:
        assert all(not r["boundary_root_incidence"] for r in records)
    else:
        for r in records:
            j, side = r["segment"]
            if j < 7:
                assert len(r["boundary_root_incidence"]) == 1
                end, k = r["boundary_root_incidence"][0]
                assert end == 1 - side
                ur = prefix_roots[j]
                assert any(
                    candidates[k] == scale(v, ur)
                    for v in [K(1), omega, omega * omega, K(-1), -omega, -omega * omega]
                )
            else:
                assert not r["boundary_root_incidence"]

    # The positive 1/3-circle detours at each of the seven mirror feet.  The
    # limiting normal ratio K has arg in (-120deg,0); its positive 120deg
    # arc therefore cannot hit the negative real ray of the radial cone.
    detours = []
    for j, (u, q) in enumerate(zip(prefix_roots, feet)):
        n = vsub(ends[j], q)
        C = pp * h(u, n) * (h(u, p) * h(p, q)).conj()
        assert sign(C.im()) < 0 and sign((omega * C).im()) > 0
        detours.append(
            {
                "tag": word[j],
                "initial_imaginary_sign": -1,
                "final_imaginary_sign": 1,
                "unnormalized_ratio": C.encoded(),
            }
        )
    # The denominator h(p,y) stays in the open left half-plane over the
    # whole standard meridian word (including sufficiently small detours).
    # Its net change is arg(lambda)=-2pi/9, with no full extra turn.
    for v in ends + feet:
        assert sign(h(p, v).re()) < 0
    assert h(p, ends[-1]) == lam * h(p, ends[0])
    if project:
        assert len(records) == 14 and len(detours) == 7
        return len(candidates), tested_total
    for r in [d3, t3]:
        assert all(not h(r, roots[tag]) for tag in word)
        assert h(r, start_point)
    for k in fixed:
        assert all(not h(candidates[k], roots[tag]) for tag in word)
        assert h(candidates[k], start_point)
        # On each of the two extra transport segments a fixed-root pairing is
        # either constant or (1-s) times its initial value; no interior zero.
        for q in [qB2, qplane]:
            assert h(candidates[k], q) in [K(), h(candidates[k], start_point)]
    out = {
        "field": "Q[zeta_36], zeta_36^12-zeta_36^6+1=0",
        "sign_method": "Exact-zero tests, then outward-rounded 75-digit interval signs",
        "candidate_count": len(candidates),
        "fixed_root_indices": fixed,
        "fixed_root_columns": [fan["union_root_columns"][k] for k in fixed],
        "ball_enclosures": radius_records,
        "cone_segments": records,
        "bad_intersections": bad,
        "bad_boundary_intersections": boundary_bad,
        "detour_sector_checks": detours,
        "real_axis_crossings_tested": tested_total,
        "interval_signs_checked": sign_count,
        "negative_eigenvalue": "zeta_9^(-1)",
        "denominator_stays_in_left_halfplane": True,
        "denominator_word_argument_change": "-2*pi/9",
        "denominator_ninth_power_winding": -1,
        "all_fixed_normal_coordinate_windings": 1,
        "root_meridian_transport_checks": [] if long_only else ["d3", "t3=a31-theta*a32-a33"],
        "additional_full_loop_transports": ["B2=2*a21-theta*a22-a23", "plane span(d3,t3)"],
        "inherited_factorization": "W^9=Delta_3 * M_B2, where Delta_3 is the full scalar loop about the five-line plane and M_B2 the full positive long-mirror meridian; both use tau and perpendicular-foot paths.",
        "local_braid_identity": (
            "The word ninth power is the positive scalar radial loop of the six-line local inherited arrangement."
            if long_only
            else "(a b1 c1 d1 b2 c2 b3)^9 = meridian(d3)^3 meridian(t3)^3"
        ),
        "square_quotient_identity": (
            None if long_only else "(a b1 c1 d1 b2 c2 b3)^9 = meridian(d3) meridian(t3)"
        ),
    }
    (
        D
        / ("central_word_fan_inherited_exact.json" if long_only else "central_word_fan_exact.json")
    ).write_text(json.dumps(out, indent=2) + "\n")
    print("PASS; exact sign checks", sign_count, "axis crossings", tested_total, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--long-only", action="store_true")
    check_fan(parser.parse_args().long_only)
