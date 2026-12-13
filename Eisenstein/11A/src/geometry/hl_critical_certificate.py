#!/usr/bin/env python3
"""Certified critical-point/critical-value transport from the actual HL base.

Uniform complex Krawczyk polydiscs certify all sixteen critical points.
The critical-value second-derivative formula bounds their deviation from
straight endpoint motion; disjoint moving tubes then certify the braid.
The leading-cubic Macaulay-rank gate is supplied separately and is named
explicitly in the output scope.
"""

from pathlib import Path
import itertools, json, math, sys, time
import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "runtime_flint"))
from flint import acb, arb, acb_mat, ctx
import hl_critical_transport as md

ctx.prec = 224
STARTED = time.time()
ROT = acb(1, arb("1/7"))


def scalar(c):
    a, b = sp.expand_complex(c).as_real_imag()
    return acb(arb(str(a)), arb(str(b)))


def mid(z):
    return acb(z.real.mid(), z.imag.mid())


def dyadic(z):
    return [[int(v) for v in z.real.man_exp()], [int(v) for v in z.imag.man_exp()]]


def zfloat(z):
    return complex(float(z.real.mid()), float(z.imag.mid()))


def lower_float(z):
    return math.nextafter(float(z.lower()), -math.inf)


def compile_poly(expr, parameter):
    out = []
    for powers, c in sp.Poly(expr, *md.z).terms():
        p = sp.Poly(c, parameter)
        assert p.degree() <= 1
        out.append((powers, scalar(p.nth(0)), scalar(p.nth(1))))
    return out


def evaluate(terms, Z, T):
    ans = acb(0)
    for powers, a, b in terms:
        term = a + b * T
        for z, e in zip(Z, powers):
            if e:
                term *= z**e
        ans += term
    return ans


class Family:
    def __init__(self, M):
        self.model = M
        T = M["parameter"]
        self.f = compile_poly(M["expr"], T)
        self.g = [compile_poly(a, T) for a in M["grad"]]
        self.h = [[compile_poly(a, T) for a in row] for row in M["hess"]]
        self.dg = [compile_poly(a, T) for a in M["dsgrad"]]
        self.hs = [[compile_poly(sp.diff(a, T), T) for a in row] for row in M["hess"]]
        self.hz = [
            [[compile_poly(sp.diff(a, w), T) for a in row] for row in M["hess"]] for w in md.z
        ]
        self.hzs = [
            [[compile_poly(sp.diff(a, w, T), T) for a in row] for row in M["hess"]] for w in md.z
        ]

    def grad(self, Z, T):
        return [evaluate(a, Z, T) for a in self.g]

    def hess(self, Z, T):
        return acb_mat([[evaluate(a, Z, T) for a in row] for row in self.h])

    def matrix(self, terms, Z, T):
        return acb_mat([[evaluate(a, Z, T) for a in row] for row in terms])

    def refine(self, guess, T):
        Z = [acb(v.real, v.imag) for v in guess]
        for iteration in range(10):
            gg = acb_mat([[a] for a in self.grad(Z, T)])
            try:
                step = self.hess(Z, T).inv() * gg
            except ZeroDivisionError:
                return None
            Z = [mid(z - step[i, 0]) for i, z in enumerate(Z)]
            if max(float(abs(step[i, 0]).upper()) for i in range(4)) < 2.0**-170:
                return Z
        return None

    def numerical(self, start, T0, T1):
        out = []
        t0 = zfloat(T0)
        t1 = zfloat(T1)
        for zz in start:
            Z = np.array([zfloat(a) for a in zz], dtype=complex)
            _, g, H, dg = md.numeric_data(self.model, Z, t0)
            try:
                guess = Z - (t1 - t0) * np.linalg.solve(H, dg)
            except np.linalg.LinAlgError:
                return None
            sol = md.newton(self.model, guess, t1)
            if sol is None or not np.isfinite(sol).all() or np.max(np.abs(sol)) > 1e12:
                return None
            out.append(sol)
        if min(np.max(np.abs(out[i] - out[j])) for i in range(16) for j in range(i)) < 1e-12:
            return None
        refined = [self.refine(zz, T1) for zz in out]
        if any(zz is None for zz in refined):
            return None
        return refined


FAMILY = Family(md.CONNECTION)
OBSERVER = acb(1)
EXACT_ORIGIN = None
IDENT = acb_mat([[int(i == j) for j in range(4)] for i in range(4)])
POINT_RADIUS = arb(2) ** -170


def box(Z, r):
    return [acb(arb(v.real.mid(), r), arb(v.imag.mid(), r)) for v in Z]


def matrix_norm(A):
    return max(sum(abs(A[i, j]) for j in range(4)).upper() for i in range(4))


def certificate(T0, T1, start):
    Tm = (T0 + T1) / 2
    tau = abs((T1 - T0) / 2).upper()
    centers = FAMILY.numerical(start, T0, Tm)
    if centers is None:
        return None
    end = FAMILY.numerical(centers, Tm, T1)
    if end is None:
        return None
    Sbox = acb(
        arb(Tm.real.mid(), abs((T1 - T0).real / 2).upper()),
        arb(Tm.imag.mid(), abs((T1 - T0).imag / 2).upper()),
    )
    beta2 = []
    beta2_centers = []
    beta2_errors = []
    rad = []
    minimum_gap = 1.0
    for i, Z in enumerate(centers):
        sep = min(
            max(float(abs(Z[k] - ZZ[k]).lower()) for k in range(4))
            for j, ZZ in enumerate(centers)
            if i != j
        )
        r = arb(sep / 5)
        try:
            A = FAMILY.hess(Z, Tm).inv()
        except ZeroDivisionError:
            return None
        R0 = matrix_norm(IDENT - A * FAMILY.hess(Z, Tm))
        Bz = [A * FAMILY.matrix(v, Z, Tm) for v in FAMILY.hz]
        Bzs = [A * FAMILY.matrix(v, Z, Tm) for v in FAMILY.hzs]
        Bs = A * FAMILY.matrix(FAMILY.hs, Z, Tm)
        nz = sum(matrix_norm(v) for v in Bz)
        nzs = sum(matrix_norm(v) for v in Bzs)
        nbs = matrix_norm(Bs)
        for trial in range(20):
            if R0 + r * nz < arb("1/3"):
                break
            r /= 2
        else:
            return None
        # Endpoint displacement is only a proposal for a smaller polydisc.
        # The uniform Krawczyk inequality below remains the actual proof.
        proposed = 4 * max(
            [POINT_RADIUS]
            + [
                abs(ZZ[k] - Z[k]).upper() + POINT_RADIUS
                for ZZ in (start[i], end[i])
                for k in range(4)
            ]
        )
        if proposed < r:
            r = proposed.upper()
        Zbox = box(Z, r)
        kappa = R0 + r * nz + tau * nbs + r * tau * nzs
        correction = A * acb_mat([[v] for v in FAMILY.grad(Z, Tm)])
        dg0 = [evaluate(v, Z, Tm) for v in FAMILY.dg]
        dmove = A * acb_mat([[v] for v in dg0])
        ndmove = max(abs(dmove[j, 0]).upper() for j in range(4))
        move = max(abs(correction[j, 0]).upper() for j in range(4)) + tau * ndmove
        if not move + kappa * r < r:
            return None
        if not all(
            abs(start[i][k] - Z[k]) + POINT_RADIUS < r and abs(end[i][k] - Z[k]) + POINT_RADIUS < r
            for k in range(4)
        ):
            return None
        # Certify the refined endpoint itself, not only its numerical fit.
        E = end[i]
        Ae = FAMILY.hess(E, T1).inv()
        Re = IDENT - Ae * FAMILY.hess(box(E, POINT_RADIUS), T1)
        ce = Ae * acb_mat([[v] for v in FAMILY.grad(E, T1)])
        if (
            not max(abs(ce[k, 0]).upper() for k in range(4)) + matrix_norm(Re) * POINT_RADIUS
            < POINT_RADIUS
        ):
            return None
        rad.append(r)
        minimum_gap = min(minimum_gap, lower_float((r - move - kappa * r) / r))
        dg = [evaluate(a, Zbox, Sbox) for a in FAMILY.dg]
        derivative_bound = (ndmove + r * nbs + r * r * nzs / 2) / (1 - kappa)
        beta2.append(
            arb(0) if i == EXACT_ORIGIN else (sum(abs(a) for a in dg) * derivative_bound).upper()
        )
        qcenter = -sum(dg0[k] * dmove[k, 0] for k in range(4))
        yerror = (r * nbs + r * r * nzs / 2 + kappa * ndmove) / (1 - kappa)
        qerror = (
            sum(abs(dg[k] - dg0[k]) for k in range(4)) * ndmove + sum(abs(v) for v in dg) * yerror
        ).upper()
        beta2_centers.append(acb(0) if i == EXACT_ORIGIN else qcenter)
        beta2_errors.append(arb(0) if i == EXACT_ORIGIN else qerror)
    for i in range(16):
        for j in range(i):
            assert any(abs(centers[i][k] - centers[j][k]) > rad[i] + rad[j] for k in range(4))
    values = []
    for Zs, T in ((start, T0), (end, T1)):
        vv = [evaluate(FAMILY.f, box(Z, POINT_RADIUS), T) for Z in Zs]
        if EXACT_ORIGIN is not None:
            assert all(v == 0 for v in FAMILY.grad([acb(0)] * 4, T))
            assert evaluate(FAMILY.f, [acb(0)] * 4, T) == 0
            vv[EXACT_ORIGIN] = acb(0)
        vv.append(OBSERVER)
        values.append(vv)
    beta2.append(arb(0))
    length2 = abs(T1 - T0) ** 2
    beta2_centers.append(acb(0))
    beta2_errors.append(arb(0))
    error = [b * length2 / 8 for b in beta2]
    for i in range(17):
        for j in range(i):
            z0 = values[0][i] - values[0][j]
            z1 = values[1][i] - values[1][j]
            delta = z1 - z0
            p0 = (z0 * delta.conjugate()).real
            p1 = (z1 * delta.conjugate()).real
            if p0 > 0:
                distance = abs(z0)
            elif p1 < 0:
                distance = abs(z1)
            elif abs(delta) > 0:
                distance = abs((z0 * delta.conjugate()).imag) / abs(delta)
            else:
                distance = abs(z0) - abs(delta)
            # Certify the difference directly.  Nearly equal critical
            # values often have nearly equal curvature; separate absolute
            # tubes would discard that cancellation and force tiny cells.
            pair_error = (
                (abs(beta2_centers[i] - beta2_centers[j]) + beta2_errors[i] + beta2_errors[j])
                * length2
                / 8
            )
            old_error = error[i] + error[j]
            if old_error < pair_error:
                pair_error = old_error
            if not distance > pair_error:
                return None
            if EXACT_ORIGIN is not None and EXACT_ORIGIN in (i, j) and 16 not in (i, j):
                # The whole normal smoothing band 0<|u|<=|OBSERVER|
                # avoids every other critical value along this segment.
                if not distance > pair_error + abs(OBSERVER):
                    return None
    return end, values, minimum_gap


def braid(values):
    Z0 = [ROT * z for z in values[0]]
    Z1 = [ROT * z for z in values[1]]
    orders = []
    for zs in (Z0, Z1):
        order = sorted(range(17), key=lambda i: zs[i].real.mid())
        if not all((zs[j] - zs[i]).real > 0 for i, j in zip(order, order[1:])):
            return None
        orders.append(order)
    ev = []
    for i in range(17):
        for j in range(i):
            a = (Z0[i] - Z0[j]).real
            b = (Z1[i] - Z1[j]).real
            if (a > 0 and b > 0) or (a < 0 and b < 0):
                continue
            u = a / (a - b)
            if not (u > 0 and u < 1):
                return None
            h = ((1 - u) * (Z0[i] - Z0[j]) + u * (Z1[i] - Z1[j])).imag
            if not (h > 0 or h < 0):
                return None
            lh = h if a < 0 else -h
            ev.append((u.mid(), u, i, j, 1 if lh < 0 else -1))
    ev.sort(key=lambda q: q[0])
    for i, p in enumerate(ev):
        for q in ev[i + 1 :]:
            if not p[1] < q[1] and not {p[2], p[3]}.isdisjoint({q[2], q[3]}):
                return None
    order = orders[0].copy()
    word = []
    for _, u, i, j, sign in ev:
        a, b = order.index(i), order.index(j)
        if abs(a - b) != 1:
            return None
        k = min(a, b)
        word.append(sign * (k + 1))
        order[k], order[k + 1] = order[k + 1], order[k]
    assert order == orders[1]
    return word


STATS = {"attempted_cells": 0, "accepted_cells": 0, "max_depth": 0, "minimum_Krawczyk_gap": 1.0}
CELLS = []
CHECKPOINT = None


def track(T0, T1, start, depth=0):
    STATS["attempted_cells"] += 1
    STATS["max_depth"] = max(STATS["max_depth"], depth)
    assert depth < 85, (T0, T1)
    c = certificate(T0, T1, start)
    word = braid(c[1]) if c is not None else None
    if depth == 65 and (c is None or word is None):
        print("DEEP FAILURE", "point-or-tube" if c is None else "braid", T0, T1, flush=True)
        dump = {
            "start": dyadic(T0),
            "end": dyadic(T1),
            "points": [[dyadic(v) for v in Z] for Z in start],
            "kind": "point-or-tube" if c is None else "braid",
            "values": None if c is None else [[str(z) for z in vv] for vv in c[1]],
        }
        (HERE / "hl_critical_failure_probe.json").write_text(json.dumps(dump, indent=2) + "\n")
        raise AssertionError("saved deep diagnostic")
    if c is None or word is None:
        tm = (T0 + T1) / 2
        middle, w0 = track(T0, tm, start, depth + 1)
        end, w1 = track(tm, T1, middle, depth + 1)
        return end, w0 + w1
    end, values, gap = c
    STATS["accepted_cells"] += 1
    STATS["minimum_Krawczyk_gap"] = min(STATS["minimum_Krawczyk_gap"], gap)
    CELLS.append(
        {
            "start": dyadic(T0),
            "end": dyadic(T1),
            "braid_B17": word,
            "relative_Krawczyk_gap_lower_bound": gap,
        }
    )
    if len(CELLS) % 100 == 0:
        print("CERT", len(CELLS), T1, "seconds", time.time() - STARTED, flush=True)
        if CHECKPOINT is not None:
            CHECKPOINT(T1, end)
    return end, word


def run_connection():
    initial = [
        [scalar((-1 if bit == 0 else 1) * di) for bit, di in zip(bits, md.d)]
        for bits in itertools.product(range(2), repeat=4)
    ]
    assert all(all(v == 0 for v in FAMILY.grad(Z, acb(0))) for Z in initial)
    end, word = track(acb(0), acb(1), initial)
    reduced = []
    for a in word:
        if reduced and reduced[-1] == -a:
            reduced.pop()
        else:
            reduced.append(a)
    out = {
        "verified": True,
        "scope": "Certified finite critical-point and critical-value braid along the "
        "literal Fermat-to-f_i coefficient path. The independent leading-cubic "
        "Macaulay-rank gate must be adjoined before asserting a projective source transport.",
        "parameter_path": "real s from0to1, (1-s) f_HL+s(q+c_i)",
        "Fermat_coordinates_d": [str(v) for v in md.d],
        "HL_label_to_critical_coordinate_sign": "lex bits; 0 -> negative, 1 -> positive",
        "level_observer": 1,
        "B17_word": reduced,
        "raw_B17_word_length": len(word),
        "cells": CELLS,
        "statistics": STATS,
        "target_critical_point_centers": [[dyadic(v) for v in Z] for Z in end],
        "target_critical_values": [
            str(evaluate(FAMILY.f, box(Z, POINT_RADIUS), acb(1))) for Z in end
        ],
        "seconds": time.time() - STARTED,
    }
    (HERE / "hl_critical_certificate.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        "PASS certified critical-point transport and critical-value B17 word:",
        len(reduced),
        flush=True,
    )
    print("Elapsed", out["seconds"], flush=True)


if __name__ == "__main__":
    run_connection()
