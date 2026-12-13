#!/usr/bin/env python3
"""Exact spider radial fan in Q[zeta_60]; complete candidate roots, no sampled cone proof.
The final local S3 calculation uses the discriminant winding, not an asserted B3 lift.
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
            a = (int(a),) + (0,) * 15
        a = tuple(map(int, a))
        assert len(a) == 16 and d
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
        if isinstance(b, (int, np.integer)):
            return K(tuple(x * int(b) for x in self.a), self.d)
        b = K(b)
        if not self or not b:
            return K()
        v = [0] * 31
        for i, x in enumerate(self.a):
            if x:
                for j, y in enumerate(b.a):
                    if y:
                        v[i + j] += x * y
        for k in range(30, 15, -1):
            c = v[k]
            v[k - 2] -= c
            v[k - 6] += c
            v[k - 8] += c
            v[k - 10] += c
            v[k - 14] -= c
            v[k - 16] -= c
        return K(v[:16], self.d * b.d)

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
        return sum((q * Z[(-k) % 60] for k, q in enumerate(self.a)), K()) / self.d

    def re(self):
        return (self + self.conj()) / 2

    def im(self):
        return (self - self.conj()) * (-Z[15]) / 2

    def encoded(self):
        return {"numerator": self.a, "denominator": self.d}

    def approx(self):
        import cmath

        z = cmath.exp(2j * math.pi / 60)
        return sum(x * z**i for i, x in enumerate(self.a)) / self.d


Z = [K(1)]
z = K((0, 1) + (0,) * 14)
for _ in range(59):
    Z.append(Z[-1] * z)
assert Z[59] * z == 1 and Z[20] * Z[20] + Z[20] + 1 == 0
omega = Z[20]
sqrt3 = Z[5] + Z[55]
lam = Z[48]
assert sqrt3 * sqrt3 == 3
ziv = iv.mpc(iv.cos(iv.pi / 30), iv.sin(iv.pi / 30))
zivs = [ziv**k for k in range(16)]
sign_count = 0


@lru_cache(maxsize=60000)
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
sj = json.loads((D / "spider_support.json").read_text())
fan = json.loads((D / "spider_fan_candidates.json").read_text())
G = [[e(a) for a in row] for row in base["N_hermitian_gram"]]
SM = np.array(sj["S_real_matrix"], dtype=object)
S = [
    [K(SM[2 * i, 2 * j]) + int(SM[2 * i + 1, 2 * j]) * omega for j in range(11)] for i in range(11)
]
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
p = [K() for _ in range(11)]
wp = tau
for k in range(20):
    p = vadd(p, scale(Z[(12 * k) % 60], wp))
    wp = matvec(S, wp)
p = [a / 20 for a in p]
assert matvec(S, p) == scale(lam, p)
pp = h(p, p)
assert sign(pp) < 0 and h(p, tau) == pp
assert h(tau, tau) == -9 - 8 * sqrt3
roots = {n: [e(a) for a in v] for n, v in zip(base["Y333_labels"], base["Y333_root_columns"])}

if __name__ == "__main__":
    # Candidate-root covectors are Eisenstein integral.  Batch their pairings
    # with an algebraic vector, with an exactly common integer denominator.
    UC = np.array(fan["union_root_columns"], dtype=object)
    GE = np.array(base["N_hermitian_gram"], dtype=object)
    Q0 = (UC[:, :, 0] - UC[:, :, 1]) @ GE[:, :, 0] + UC[:, :, 1] @ GE[:, :, 1]
    Q1 = UC[:, :, 0] @ GE[:, :, 1] - UC[:, :, 1] @ GE[:, :, 0]

    def pairings(y):
        wy = [omega * a for a in y]
        dd = math.lcm(*(a.d for a in y + wy))
        A = np.array([[v * (dd // a.d) for v in a.a] for a in y], dtype=object)
        B = np.array([[v * (dd // a.d) for v in a.a] for a in wy], dtype=object)
        C = Q0 @ A + Q1 @ B
        return [K(tuple(row), dd) for row in C]

    Au = pairings(p)
    fixed = [k for k, a in enumerate(Au) if not a]
    Abar = [a.conj() for a in Au]
    root_index = {
        tuple(int(z) for row in v for z in row): k for k, v in enumerate(fan["union_root_columns"])
    }
    ball_indices = [
        sorted(root_index[tuple(v)] for v in b["root_mirrors_real_N"]) for b in fan["balls"]
    ]
    r = [e(a) for a in sj["primitive_support_roots"]["r"]]
    s = [e(a) for a in sj["primitive_support_roots"]["s"]]
    local_roots = [r, s, reflect(r, s), reflect(r, reflect(r, s))]
    units = [K(1), omega, omega * omega, K(-1), -omega, -omega * omega]
    assert len(fixed) == 4
    for k in fixed:
        u = [e(a) for a in fan["union_root_columns"][k]]
        assert any(u == scale(t, v) for t in units for v in local_roots)
    for u in local_roots:
        assert not h(u, p)
    for u in [r, s]:
        su = matvec(S, u)
        s5u = u
        for _ in range(5):
            s5u = matvec(S, s5u)
        assert su == s5u
        # S on its two-dimensional normal space is r^-1 s in G4.
        assert su == reflect(r, reflect(r, reflect(s, u)))

    word = sj["word"]
    prefix_roots = []
    ends = [tau]
    feet = []
    segments = []
    prefix = []

    def pref(v):
        for tag in reversed(prefix):
            v = reflect(roots[tag], v)
        return v

    for j, tag in enumerate(word):
        rr = roots[tag]
        q = vsub(tau, scale(h(rr, tau) / 3, rr))
        y0 = pref(tau)
        yq = pref(q)
        y1 = pref(reflect(rr, tau))
        ur = pref(rr)
        assert y0 == ends[-1]
        feet.append(yq)
        ends.append(y1)
        prefix_roots.append(ur)
        segments.extend([(j, 0, y0, vsub(yq, y0)), (j, 1, yq, vsub(y1, yq))])
        prefix.append(tag)
    assert ends[-1] == matvec(S, tau)

    radius_records = []
    for k, ball in enumerate(fan["balls"]):
        c = [e(a) for a in ball["center_E_N"]]
        cc = h(c, c)
        assert sign(cc) < 0
        verts = [p, ends[k]] + ([feet[k - 1]] if k else []) + ([feet[k]] if k < 9 else [])
        values = []
        for v in verts:
            vv = h(v, v)
            assert sign(vv) < 0
            margin = 2 * cc * vv - norm(h(c, v))
            assert sign(margin) > 0
            values.append(margin.encoded())
        radius_records.append({"ball": k, "strict_radius_margin_polynomials": values})
    print("Exact ball enclosures PASS; candidate mirrors", len(Au), "fixed", fixed, flush=True)

    def radical_sign(a, b, d):
        sa, sb = sign(a), sign(b)
        if not sb:
            return sa
        if not sa:
            return sb
        if sa == sb:
            return sa
        return sa * sign(a * a - b * b * d)

    def positive_at_roots(F, H):
        f0, f1, f2 = F
        h0, h1, h2 = H
        bad = []
        tested = 0
        if not f2:
            if not f1:
                if f0:
                    return bad, tested
                tested = 1
                if sign(h0) < 0 or sign(h0 + h1 + h2) < 0:
                    bad.append("identically real boundary")
                if not h2:
                    if not h1 and sign(h0) <= 0:
                        bad.append("identically nonpositive")
                elif sign(h2) > 0 and sign(h1) < 0 and sign(2 * h2 + h1) > 0:
                    if sign(4 * h0 * h2 - h1 * h1) <= 0:
                        bad.append("identically real minimum")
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
        for ss in [-1, 1]:
            if radical_sign(-f1, K(ss), dis) * sign(f2) <= 0:
                continue
            if radical_sign(2 * f2 + f1, K(-ss), dis) * sign(f2) <= 0:
                continue
            tested += 1
            B = h1 * f2 - h2 * f1
            A = -f1 * B + 2 * f2 * (h0 * f2 - h2 * f0)
            if radical_sign(A, ss * B, dis) <= 0:
                bad.append("quadratic " + str(ss))
        return bad, tested

    records = []
    bad = []
    boundary_bad = []
    tested_total = 0
    start = time.time()
    for it, (j, side, y0, dy) in enumerate(segments):
        c0, c1 = h(p, y0), h(p, dy)
        count = 0
        end_roots = []
        c0b, c1b = c0.conj(), c1.conj()
        B0, B1 = pairings(y0), pairings(dy)
        active = ball_indices[j + side]
        for k in active:
            A, b0, b1 = Au[k], B0[k], B1[k]
            if not A:
                # A fixed mirror can meet its cone only where it meets the word path.
                assert b0 and b0 + b1
                cr = b0 * b1.conj()
                assert cr.im() or sign(cr.re()) >= 0 or sign(norm(b1) - norm(b0)) <= 0
                continue
            # pp<0, so multiplying by (-1/pp)>0 preserves every sign and zero.
            # Removing pp significantly reduces exact coefficient sizes.
            f0, f1 = -c0b * Abar[k], -c1b * Abar[k]
            C = [f0 * b0, f0 * b1 + f1 * b0, f1 * b1]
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
                "covering_ball": j + side,
                "candidate_mirrors_in_this_ball": len(active),
                "boundary_root_incidence": end_roots,
            }
        )
        tested_total += count
        print(
            "Segment",
            j,
            side,
            "PASS" if not bad and not boundary_bad else "FAIL",
            "axis crossings",
            count,
            "seconds",
            round(time.time() - start, 1),
            flush=True,
        )
    assert not bad and not boundary_bad, (bad[:10], boundary_bad[:10])
    for row in records:
        j, side = row["segment"]
        assert len(row["boundary_root_incidence"]) == 1
        end, k = row["boundary_root_incidence"][0]
        assert end == 1 - side
        ur = prefix_roots[j]
        u = [e(a) for a in fan["union_root_columns"][k]]
        assert any(u == scale(t, ur) for t in units)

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
    for v in ends + feet:
        assert sign(h(p, v).re()) < 0
    assert h(p, ends[-1]) == lam * h(p, ends[0])

    # The G4 discriminant is a constant times the cube of the product of its
    # four linear mirror equations.  Its winding is the B3 exponent map.
    # All fixed-root linear pairings are nonzero on the eighteen segments;
    # collapsed small arcs therefore do not change this winding.
    def interval(a):
        return sum((iv.mpf(x) * zz for x, zz in zip(a.a, zivs)), iv.mpc(0)) / a.d

    total_angle = iv.mpf(0)
    line_angles = []
    vertices = [tau]
    for j in range(9):
        vertices.extend([feet[j], ends[j + 1]])
    for u in local_roots:
        vals = [h(u, v) for v in vertices]
        ang = iv.mpf(0)
        for b, c in zip(vals, vals[1:]):
            ratio_num = c * b.conj()
            assert ratio_num.im() or sign(ratio_num.re()) > 0
            zval = interval(ratio_num)
            ang += iv.atan2(zval.imag, zval.real)
        total_angle += 3 * ang
        line_angles.append(str(ang / (2 * iv.pi)))
    delta0 = K(1)
    delta1 = K(1)
    for u in local_roots:
        x, y = h(u, tau), h(u, ends[-1])
        delta0 *= x * x * x
        delta1 *= y * y * y
    assert delta0 == delta1
    winding = total_angle / (2 * iv.pi)
    assert winding.a > iv.mpf("-3.000000000000000000001")
    assert winding.b < iv.mpf("-2.999999999999999999999")
    out = {
        "field": "Q[zeta_60], Phi60=x16+x14-x10-x8-x6+x2+1",
        "sign_method": "exact polynomial field and outward 75-digit interval signs",
        "candidate_count": len(Au),
        "fixed_root_indices": fixed,
        "fixed_root_columns": [fan["union_root_columns"][k] for k in fixed],
        "ball_enclosures": radius_records,
        "cone_segments": records,
        "bad_intersections": bad,
        "bad_boundary_intersections": boundary_bad,
        "detour_sector_checks": detours,
        "real_axis_crossings_tested": tested_total,
        "interval_signs_checked": sign_count,
        "negative_eigenvalue": "exp(-2*pi*i/5)",
        "denominator_word_argument_change": "-2*pi/5",
        "normal_G4_action": "S|L2 = S^5|L2 = r^-1 s",
        "unscaled_one_word_discriminant_winding": -3,
        "winding_enclosure": str(winding),
        "five_word_denominator_winding": -1,
        "projective_discriminant_winding_for_S5": -3,
        "individual_line_argument_changes_in_turns": line_angles,
        "local_S3_image_of_S5": "transposition: 5*(-3)+12=-3 is odd",
        "square_quotient_conclusion": "(a b1 c1 a b2 c2 a b3 c3)^10=1 in intrinsic norm3 square quotient",
        "scope": "No generation theorem and no global upper bound asserted.",
    }
    (D / "spider_fan_exact.json").write_text(json.dumps(out, indent=2) + "\n")
    print("PASS: spider tenth power; local discriminant winding -3; signs", sign_count, flush=True)
