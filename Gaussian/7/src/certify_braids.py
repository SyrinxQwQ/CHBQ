"""Certified braid tracking by fixed-point ball arithmetic and Rouche.

All acceptance inequalities are integer inequalities. The floating roots choose
centres for Rouche disks; the certificate never assumes those roots are exact.
"""

import argparse
from fractions import Fraction
import json
from math import comb, isqrt
from pathlib import Path
from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment
import sympy as sp

from braid_monodromy import free_reduce, artin_action, evaluate_permutation

BITS = 80
S = 1 << BITS
ZERO = (0, 0, 0)
ONE = (S, 0, 0)


def ceildiv(a, b):
    return (a + b - 1) // b


def point(z):
    xr, xd = float(z.real).as_integer_ratio()
    yr, yd = float(z.imag).as_integer_ratio()
    x, ex = divmod(xr * S, xd)
    y, ey = divmod(yr * S, yd)
    return x, y, int(bool(ex)) + int(bool(ey))


def add(a, b):
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


def neg(a):
    return -a[0], -a[1], a[2]


def scale(a, n):
    return a[0] * n, a[1] * n, a[2] * abs(n)


def mul(a, b):
    x, rx = divmod(a[0] * b[0] - a[1] * b[1], S)
    y, ry = divmod(a[0] * b[1] + a[1] * b[0], S)
    e = (abs(a[0]) + abs(a[1])) * b[2] + (abs(b[0]) + abs(b[1])) * a[2] + a[2] * b[2]
    return x, y, ceildiv(e, S) + int(bool(rx)) + int(bool(ry))


def midpoint(a, b):
    x, ex = divmod(a[0] + b[0], 2)
    y, ey = divmod(a[1] + b[1], 2)
    return x, y, ceildiv(a[2] + b[2], 2) + ex + ey


def high(a):
    return isqrt(a[0] * a[0] + a[1] * a[1]) + 1 + a[2]


def low(a):
    return max(0, isqrt(a[0] * a[0] + a[1] * a[1]) - a[2])


def powers(r, n):
    w = [S]
    for i in range(n):
        w.append(ceildiv(w[-1] * r, S))
    return w


class Polynomial:
    def __init__(self, expr, t, u):
        p = sp.Poly(expr, t, u)
        self.a = []
        for (i, j), k in p.terms():
            re, im = k.as_real_imag()
            assert re.is_Integer and im.is_Integer
            re, im = int(re), int(im)
            self.a.append((i, j, re, im))
        self.dt = int(p.degree(t))
        self.du = int(p.degree(u))
        self.derivative = sp.lambdify(u, sp.Poly(expr, t).all_coeffs(), "numpy")

    def centre_Taylor(self, c, m):
        """Taylor coefficients of P(c+T,m+U), exact interval bounds."""
        pt = [ONE]
        pu = [ONE]
        for i in range(self.dt):
            pt.append(mul(pt[-1], c))
        for j in range(self.du):
            pu.append(mul(pu[-1], m))
        terms = [[ZERO for _ in range(self.du + 1)] for _ in range(self.dt + 1)]
        for i, j, re, im in self.a:
            for a in range(i + 1):
                for b in range(j + 1):
                    factors = mul(pt[i - a], pu[j - b])
                    if im:
                        rotated = (-factors[1], factors[0], factors[2])
                        factors = add(scale(factors, re), scale(rotated, im))
                    else:
                        factors = scale(factors, re)
                    v = scale(factors, comb(i, a) * comb(j, b))
                    terms[a][b] = add(terms[a][b], v)
        return terms

    def first_u(self, u):
        return np.asarray(self.derivative(u), dtype=np.complex128)

    def roots_at(self, u):
        coeff = self.first_u(u)
        return np.roots(np.polyder(coeff))


def derv_coeff(terms, i, j):
    return [
        [scale(terms[a][b], comb(a, i) * comb(b, j)) for b in range(j, len(terms[0]))]
        for a in range(i, len(terms))
    ]


def tderv(terms):
    return [[scale(c, a) for c in terms[a]] for a in range(1, len(terms))]


def bound(terms, R, H, skip=()):
    xr = powers(R, len(terms))
    yr = powers(H, len(terms[0]))
    return sum(
        ceildiv(high(c) * xr[i] * yr[j], S * S)
        for i, t in enumerate(terms)
        for j, c in enumerate(t)
        if (i, j) not in skip and c != ZERO and xr[i] and yr[j]
    )


def rouche(terms, H, minimum=0):
    """Disk enclosing one simple root throughout |u-u_mid| <= H."""
    L = low(terms[1][0])
    if not L:
        return None
    size = max(512, minimum, ceildiv(3 * bound(terms, 0, H) * S, L))
    for i in range(3):
        if bound(terms, size, H, skip=((1, 0),)) * S < L * size:
            return size
        size *= 2
    return None


def chord_excludes(z, w, r):
    """True if the distance from the origin to chord (z,w) exceeds r."""
    x, y = z[:2]
    dx, dy = w[0] - x, w[1] - y
    d2 = dx * dx + dy * dy
    j = -(x * dx + y * dy)
    if j <= 0 or d2 == 0:
        return x * x + y * y > r * r
    if j >= d2:
        return w[0] * w[0] + w[1] * w[1] > r * r
    return (x * dy - y * dx) ** 2 > r * r * d2


def reliable_root(terms):
    return rouche(terms, 0)


def value_at_endpoint(terms, R, sign):
    x, y, e = scale(terms[0][0], sign)
    return x, y, e + bound(terms, R, 0, skip=((0, 0),))


def confirm_segment(a, b, vertices1, vertices2, vertices_mid, families, extra=()):
    """Enclose the branch values, then certify straight-strand homotopy."""
    pa, pb = point(a), point(b)
    m = midpoint(pa, pb)
    radius = ceildiv(high(add(pb, neg(pa))), 2) + m[2]
    start = []
    end = []
    errors = []
    centres = []
    for i, (polynomial, sign) in enumerate(families):
        x, y, z = map(point, (vertices1[i], vertices2[i], vertices_mid[i]))
        mid = polynomial.centre_Taylor(z, m)
        c0 = polynomial.centre_Taylor(x, pa)
        c1 = polynomial.centre_Taylor(y, pb)
        r0 = reliable_root(tderv(c0))
        r1 = reliable_root(tderv(c1))
        if r0 is None or r1 is None:
            return None
        required = max(high(add(x, neg(z))) + r0, high(add(y, neg(z))) + r1) + 1
        r = rouche(tderv(mid), radius, minimum=required)
        if r is None:
            return None
        for family, centre, rr in centres:
            if family is polynomial and low(add(centre, neg(z))) <= rr + r:
                return None
        centres.append((polynomial, z, r))
        first = derv_coeff(mid, 1, 1)
        first_bound = bound(first, r, radius)
        second = derv_coeff(mid, 2, 0)
        lower = low(second[0][0]) - bound(second, r, radius, skip=((0, 0),))
        if lower <= 0:
            return None
        upper = bound(derv_coeff(mid, 0, 2), r, radius) * 2 + ceildiv(first_bound**2, lower)
        errors.append(ceildiv(upper * radius * radius, 2 * S * S))
        start.append(value_at_endpoint(c0, r0, sign))
        end.append(value_at_endpoint(c1, r1, sign))
    for constant, slope in extra:
        start.append(add(constant, mul(slope, point(a))))
        end.append(add(constant, mul(slope, point(b))))
        errors.append(0)
    for i, j in combinations(range(len(start)), 2):
        u = add(start[i], neg(start[j]))
        v = add(end[i], neg(end[j]))
        if not chord_excludes(u, v, max(u[2], v[2]) + errors[i] + errors[j] + 16):
            return None
    return start, end


def initial_match(u, polynomials, axis):
    rows = []
    for polynomial, sign in polynomials:
        cc = polynomial.first_u(u)
        for root in polynomial.roots_at(u):
            val = sign * np.polyval(cc, root)
            rows.append((val, root, polynomial, sign))
    rows.sort(key=lambda r: (r[0] * axis).real)
    return (np.array([r[1] for r in rows]), [(r[2], r[3]) for r in rows])


def match_roots(roots, u, families, groups):
    matched = roots.copy()
    for polynomial, indices in groups:
        target = polynomial.roots_at(u)
        _, ix = linear_sum_assignment(abs(roots[indices, None] - target[None, :]))
        matched[indices] = target[ix]
    return matched


def exact_crossings(start, end, axis):
    ax, ay, _ = point(axis)

    def project(x):
        return x[0] * ax - x[1] * ay, x[0] * ay + x[1] * ax

    start = [project(x) for x in start]
    end = [project(x) for x in end]
    assert len({x[0] for x in start}) == len(start)
    assert len({x[0] for x in end}) == len(end)
    order = sorted(range(len(start)), key=lambda j: start[j][0])
    final = sorted(range(len(end)), key=lambda j: end[j][0])
    if order == final:
        return []
    events = []
    for i, j in combinations(order, 2):
        x0 = start[i][0] - start[j][0]
        x1 = end[i][0] - end[j][0]
        if x0 * x1 >= 0:
            continue
        frac = Fraction(-x0, x1 - x0)
        y0 = start[i][1] - start[j][1]
        y1 = end[i][1] - end[j][1]
        y = y0 * frac.denominator + (y1 - y0) * frac.numerator
        assert y
        events.append((frac, i, j, 1 if y > 0 else -1))
    out = []
    for _, i, j, sign in sorted(events):
        ix = order.index(i)
        assert order[ix + 1] == j
        order[ix : ix + 2] = j, i
        out.append(sign * (ix + 1))
    assert order == final
    return out


def braid(path, polynomials, axis, extra=()):
    roots, families = initial_match(path[0], polynomials, axis)
    groups = [
        (poly, np.array([j for j, t in enumerate(families) if t[0] is poly]))
        for poly, _ in polynomials
    ]
    initial = roots.copy()
    position = path[0]
    word = []
    totals = [0, 0]

    def step(a, b, start, depth=0):
        mid = (a + b) / 2
        rm = match_roots(start, mid, families, groups)
        rb = match_roots(rm, b, families, groups)
        data = confirm_segment(a, b, start, rb, rm, families, extra)
        if data is not None:
            word.extend(exact_crossings(*data, axis))
            totals[0] += 1
            return rb
        totals[1] += 1
        if depth > 40 or abs(b - a) < 1e-14:
            raise ArithmeticError("interval subdivision exhausted", a, b)
        return step(mid, b, step(a, mid, start, depth + 1), depth + 1)

    for b in path[1:]:
        if position == b:
            continue
        roots = step(position, b, roots)
        position = b
    return free_reduce(word), totals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("paths", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=97)
    parser.add_argument("--macro", action="store_true")
    opt = parser.parse_args()
    data = json.loads(opt.data.read_text())
    paths = json.loads(opt.paths.read_text())
    t, u = sp.symbols("t u")
    a = t**3 + t**2 + (2 + 2 * u) * t + u
    d = t**6 - t**5 - t - 1 + u * (t**4 + 2 * t**3 + t**2 + 3 * t)
    f = sp.expand(a * a - d)
    polynomials = [(Polynomial(d, t, u), -1), (Polynomial(f, t, u), 1)]
    axis = complex(np.exp(0.326j))
    results = []
    for i in range(opt.start, min(opt.end, len(paths))):
        points = paths[i]["path" if opt.macro else "mesh"]
        word, counts = braid([complex(*z) for z in points], polynomials, axis)
        # Distinct braid spellings can give the same Artin automorphism.
        prior = data["braids"][i]
        assert artin_action(9, word) == artin_action(9, prior), (i, word, prior)
        results.append({"event": i, "braid": word, "accepted": counts[0], "splits": counts[1]})
        print("Certified", i, "cuts", counts, "length", len(word), flush=True)
        opt.output.write_text(json.dumps(results))


if __name__ == "__main__":
    main()
