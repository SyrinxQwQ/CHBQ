#!/usr/bin/env python3
"""Independent, rational-only replay of both complete trace enumerations.

This uses Fraction recursion and no floating arithmetic, compiler, or saved
enumerator output. It reconstructs the positive root-bound form, proves the
search-lattice index, enumerates every bounded vector, and recomputes all
uniform triangle tests and all sign polynomials.
"""

from pathlib import Path
from fractions import Fraction
import json, itertools, math, time
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form
from cross_pair_certificate import (
    hp,
    mul,
    bar,
    ez,
    realgram,
    rational,
    clear,
    plane,
    contains_zero,
    scalar_tests,
    polynomial_coefficients,
    uniform_sign_margin,
)

HERE = Path(__file__).resolve().parent


def ceil_sqrt(x):
    z = math.isqrt(x.numerator // x.denominator)
    return z + int(z * z < x)


def enumerate_exact(U, D, M, B, bound, target):
    n = len(D)
    x = [0] * n
    answer = []
    nodes = 0

    def rec(i, budget):
        nonlocal nodes
        nodes += 1
        if i < 0:
            if sum(x[j] * B[j][k] * x[k] for j in range(n) for k in range(n)) == target:
                answer.append(x.copy())
            return
        off = sum((U[i][j] * x[j] for j in range(i + 1, n)), Fraction(0))
        rad = ceil_sqrt(budget / D[i])
        ct = (-off).__floor__()
        for z in range(max(-M[i], ct - rad - 1), min(M[i], ct + rad + 1) + 1):
            loss = D[i] * (z + off) ** 2
            if loss <= budget:
                x[i] = z
                rec(i - 1, budget - loss)

    rec(n - 1, bound)
    return answer, nodes


def main():
    started = time.monotonic()
    source = HERE / "cross_pair_input.json"
    data = json.loads(source.read_text())
    cert = json.loads((HERE / "cross_pair_certificate.json").read_text())

    G = np.array(data["N_Gram"], dtype=object)
    B0 = realgram(G)
    c = np.array(data["center"], dtype=object)
    nc = -hp(c, c, G)[0]
    roots = {
        s: np.array(data["root_columns"], dtype=object)[:, i]
        for i, s in enumerate(data["root_labels"])
    }
    eb = [np.eye(24, dtype=object)[:, i].reshape(12, 2) for i in range(24)]
    theta = np.array([1, 2], dtype=object)
    KZ = ez(mul(G, -theta) / sp.Integer(3))
    dd = smith_normal_form(KZ, domain=sp.ZZ)
    exact_long_index = math.prod(2 // math.gcd(abs(int(dd[i, i])), 2) for i in range(24))
    units = [
        np.array(z, dtype=object) for z in [[1, 0], [0, 1], [-1, -1], [-1, 0], [0, -1], [1, 1]]
    ]
    canonical = lambda v: min(tuple(map(int, mul(v, u).flat)) for u in units)
    b = rational(data["basepoint"])
    tau = rational(data["tau11_unperturbed"])

    def project_vertices(base):
        vv = []
        for tags in [[], ["e1"], ["e2"], ["e1", "e2"]]:
            v = base.copy()
            for s in tags:
                for k in range(2):
                    v[:, k] -= mul(roots[s], hp(roots[s], base[:, k], G) / sp.Integer(3))
            vv.append(v)
        return vv

    vr = project_vertices(b)
    v0 = project_vertices(tau)
    results = []
    for entry in cert["results"]:
        S = sp.Matrix(entry["search_basis"])
        U = sp.Matrix(entry["unimodular_reduction"])
        assert abs(U.det()) == 1
        if entry["type"] == "ordinary":
            assert S == sp.eye(24)
        else:
            assert abs(S.det()) == exact_long_index and all(int(a) % 2 == 0 for a in KZ * S)
        A = sp.Matrix([[hp(c, v, G)[i] for v in eb] for i in range(2)]) * S
        B = S.T * B0 * S
        F = (
            B
            + sp.Rational(4, 3 * nc)
            * A.T
            * sp.Matrix([[1, sp.Rational(-1, 2)], [sp.Rational(-1, 2), 1]])
            * A
        )
        FR = U * F * U.T
        BR = U * B * U.T
        upper = sp.Matrix(entry["LDL_upper"])
        D = list(map(sp.Rational, entry["LDL_diagonal"]))
        assert upper.T * sp.diag(*D) * upper == FR and all(v > 0 for v in D)
        bound = Fraction(entry["ellipsoid_bound"])
        inv = FR.inv()
        M = entry["coordinate_bounds"]
        assert all(
            M[i] * M[i] >= sp.Rational(bound.numerator, bound.denominator) * inv[i, i]
            for i in range(24)
        )
        exact, nodes = enumerate_exact(
            [[Fraction(x) for x in row] for row in upper.tolist()],
            list(map(Fraction, D)),
            M,
            [[int(x) for x in row] for row in BR.tolist()],
            bound,
            2 * entry["root_Hermitian_norm"] // 3,
        )
        T = S * U.T
        rr = set()
        for z in exact:
            r = np.array(list(T * sp.Matrix(z)), dtype=object).reshape(12, 2)
            assert np.array_equal(hp(r, r, G), [entry["root_Hermitian_norm"], 0])
            rr.add(canonical(r))
        expected = {canonical(np.array(r, dtype=object)) for r in entry["root_columns"]}
        assert rr == expected
        candidates = [np.array(r, dtype=object).reshape(12, 2) for r in sorted(rr)]
        polynomials = set()
        for mid in [1, 2]:
            vz = [v0[i] for i in [0, mid, 3]]
            vo = [vr[i] for i in [0, mid, 3]]
            den = math.lcm(*(int(sp.Rational(x).q) for v in vz + vo for x in v.flat))
            vz = [
                np.array([int(x * den) for x in v.flat], dtype=object).reshape(12, 2, 2) for v in vz
            ]
            vo = [
                np.array([int(x * den) for x in v.flat], dtype=object).reshape(12, 2, 2) for v in vo
            ]
            vm = [2 * x - y for x, y in zip(vz, vo)]
            for r in candidates:
                ev = [
                    scalar_tests(
                        [np.array([hp(r, v[:, k], G) for k in range(2)], dtype=object) for v in V]
                    )
                    for V in [vz, vo, vm]
                ]
                for cc in zip(*ev):
                    poly = polynomial_coefficients(*cc)
                    if poly is not None:
                        polynomials.add(poly)
            vals = [
                [np.array([hp(r, v[:, k], G) for k in range(2)], dtype=object) for v in vo]
                for r in candidates
            ]
            hit = {i for i, z in enumerate(vals) if contains_zero([plane(x) for x in z])}
            expected = {
                i
                for i, r in enumerate(candidates)
                if canonical(r) in [canonical(roots["e1"]), canonical(roots["e2"])]
            }
            assert hit == expected
        assert polynomials == {
            tuple(tuple(c) for c in co) for co in entry["constant_sign_polynomials"]
        }
        assert all(uniform_sign_margin(co, sp.Rational(1)) > 0 for co in polynomials)
        results.append(
            {
                "type": entry["type"],
                "exact_Fraction_enumeration_nodes": nodes,
                "exact_real_roots": len(exact),
                "mirror_count": len(rr),
                "uniform_sign_polynomials": len(polynomials),
            }
        )
        print("PASS EXACT", results[-1], flush=True)
    out = {
        "verified": True,
        "scope": "Rational-only complete root enumeration and uniform convex-hull replay; no floating arithmetic or C++ output trusted.",
        "results": results,
        "seconds": time.monotonic() - started,
    }
    (HERE / "cross_pair_exact_replay.json").write_text(json.dumps(out, indent=2) + "\n")
    print("PASS exact replay seconds", round(out["seconds"], 3))


if __name__ == "__main__":
    main()
