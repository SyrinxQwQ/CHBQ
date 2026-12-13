#!/usr/bin/env python3
"""All-ambient-root access triangles for the added e1 meridian in 11-A.

The enumeration is over the complete real unimodular Allcock lattice,
not only the intrinsic norm-three roots or a guessed trace list.
"""

from pathlib import Path
from fractions import Fraction
from itertools import combinations
from math import isqrt
import json, math, time, sys
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form
import eleven_a_lattice_exact as ar
from eleven_a_e1_pair_probe import prepare, prepare_a3
from exact_geometry_helpers import (
    hp,
    mul,
    bar,
    clear,
    qhp,
    qmul,
    sign,
    plane,
    contains_zero,
    scalar_tests,
    polynomial_coefficients,
    uniform_sign_margin,
    rational,
)

HERE = Path(__file__).resolve().parent


def enumerate_exact(upper, dd, limits, bform, bound, target):
    n = len(dd)
    x = [0] * n
    ans = []
    nodes = 0

    def rec(i, budget):
        nonlocal nodes
        nodes += 1
        if i < 0:
            if sum(x[j] * bform[j][k] * x[k] for j in range(n) for k in range(n)) == target:
                ans.append(x.copy())
            return
        off = sum((upper[i][j] * x[j] for j in range(i + 1, n)), Fraction(0))
        val = budget / dd[i]
        rad = isqrt(val.numerator // val.denominator) + 1
        ct = (-off).__floor__()
        for z in range(max(-limits[i], ct - rad - 1), min(limits[i], ct + rad + 1) + 1):
            loss = dd[i] * (z + off) ** 2
            if loss <= budget:
                x[i] = z
                rec(i - 1, budget - loss)

    rec(n - 1, bound)
    return ans, nodes


def main():
    started = time.monotonic()
    a3 = "--a3" in sys.argv
    j, g, roots, tau, base, cases = prepare_a3() if a3 else prepare()
    mids = [1] if a3 else [1, 2]
    emb = np.array(j["N_columns"], dtype=object)
    normal = np.array(j["M_columns"], dtype=object)
    ag = np.zeros((14, 14, 2), dtype=object)
    for o in [0, 4, 8]:
        ag[o : o + 4, o : o + 4] = ar.chain(4)
    ag[12, 13] = ar.TH
    ag[13, 12] = -ar.TH
    # Identify the local A3 phase with the already certified negative-phase
    # parent. The first L4 block is unchanged when restoring either short arm.
    phasepath = HERE / "fi23_local_phase_input.json"
    phase = json.loads(phasepath.read_text())
    local = [roots["f1"], -roots["e1"], roots["d1"]]
    lg = np.array([[hp(x, y, g) for y in local] for x in local], dtype=object)
    assert lg.tolist() == phase["local_Gram"]
    lgi = ar.ez(lg).inv()

    def local_coords(v):
        out = np.zeros((3, 2, 2), dtype=object)
        for k in range(2):
            hs = np.array([hp(x, v[:, k], g) for x in local], dtype=object)
            out[:, k] = np.array(list(lgi * sp.Matrix(list(hs.flat))), dtype=object).reshape(3, 2)
        return out

    lc0, lc1 = local_coords(tau), local_coords(base)
    assert np.array_equal(lc0, rational(phase["base_coordinates_without_epsilon"]))
    ld = lc1 - lc0
    assert not ld[1:].any()
    assert np.array_equal(ld[0], -rational(phase["normal_phase_reference"]) / 100)
    assert phase["records"][0]["epsilon_sign"] == -1 and phase["records"][0]["bad"] == []
    localambient = np.concatenate([normal, ar.mm(emb, np.stack(local, axis=1))], axis=1)
    ls = smith_normal_form(ar.ez(localambient), domain=sp.ZZ)
    localprim = [abs(int(ls[i, i])) for i in range(ls.cols)]
    assert localprim == [1] * 10
    probe = json.loads(
        (HERE / ("eleven_a_A3_probe.json" if a3 else "eleven_a_e1_pair_probe.json")).read_text()
    )
    cn = np.array(probe["center_N"], dtype=object)
    c = ar.mul(emb, cn[None, :, :]).sum(axis=1)
    nc = -hp(c, c, ag)[0]
    assert hp(c, c, ag)[1] == 0 and nc > 0
    radius = sp.Rational(3, 20) if a3 else sp.Rational(1, 8)
    margins = []
    numer = int((1 + radius).p)
    denom = int((1 + radius).q)

    def ambient(v):
        return np.stack([ar.mul(emb, v[:, k][None, :, :]).sum(axis=1) for k in range(2)], axis=1)

    ambient_cases = [(s, [ambient(v) for v in v0], [ambient(v) for v in v1]) for s, v0, v1 in cases]
    for s, v0, v1 in ambient_cases:
        for v in v0 + v1:
            v = clear(v)
            vv = qhp(v, v, ag)
            cv = np.array([hp(c, v[:, k], ag) for k in range(2)], dtype=object)
            margin = numer * (-nc) * vv - denom * qmul(cv, bar(cv))
            assert not margin[:, 1].any() and sign(margin[:, 0]) > 0
            margins.append(list(map(int, margin[:, 0])))
        for mid in mids:
            vv = [clear(z[i]) for z in [v0, v1] for i in [0, mid, 3]]
            for x, y in combinations(vv, 2):
                hh = qhp(x, y, ag)
                assert not hh[:, 1].any() and sign(hh[:, 0]) < 0, (s, mid, "non-real phase")
    print(
        "PASS all",
        len(cases) * len(mids),
        "triangles in exact sinh² radius<",
        radius,
        "uniformly 0<=s<=1.",
        flush=True,
    )
    q = ar.real_gram(ag)
    assert q.det() == 1
    eb = [np.eye(28, dtype=object)[:, i].reshape(14, 2) for i in range(28)]
    a = sp.Matrix([[hp(c, v, ag)[i] for v in eb] for i in range(2)])
    ff = (
        q
        + sp.Rational(4, 3 * nc)
        * a.T
        * sp.Matrix([[1, sp.Rational(-1, 2)], [sp.Rational(-1, 2), 1]])
        * a
    )
    ch = np.linalg.cholesky(np.array(ff, dtype=float))
    rounded = sp.Matrix(np.rint(1000000 * ch).astype(np.int64).tolist())
    _, u = rounded.lll_transform(delta=sp.Rational(3, 4))
    assert abs(u.det()) == 1
    fr = u * ff * u.T
    br = u * q * u.T
    l, dd = fr.LDLdecomposition(hermitian=False)
    upper = l.T
    assert upper.T * dd * upper == fr and all(dd[i, i] > 0 for i in range(28))
    bound = 2 * (1 + 2 * radius)
    inv = fr.inv()
    limits = []
    for i in range(28):
        val = bound * inv[i, i]
        r = isqrt(int(sp.floor(val)))
        limits.append(r + int(bool(r * r < val)))
    zz, nodes = enumerate_exact(
        [[Fraction(x) for x in row] for row in upper.tolist()],
        [Fraction(dd[i, i]) for i in range(28)],
        limits,
        [[int(x) for x in row] for row in br.tolist()],
        Fraction(bound),
        2,
    )
    units = [
        np.array(x, dtype=object) for x in [[1, 0], [0, 1], [-1, -1], [-1, 0], [0, -1], [1, 1]]
    ]
    canonical = lambda v: min(tuple(map(int, ar.mul(v, z).flat)) for z in units)
    rs = set()
    for z in zz:
        r = np.array(list(u.T * sp.Matrix(z)), dtype=object).reshape(14, 2)
        assert np.array_equal(hp(r, r, ag), [3, 0])
        rs.add(canonical(r))
    assert len(rs) * 6 == len(zz)
    rr = [np.array(x, dtype=object).reshape(14, 2) for x in sorted(rs)]
    fixed = {
        i
        for i, r in enumerate(rr)
        if not ar.mm(ar.mm(ar.bar(r[:, None, :]).transpose(1, 0, 2), ag), emb).any()
    }
    assert len(fixed) == 2
    print(
        "PASS complete ambient enumeration: roots",
        len(zz),
        "lines",
        len(rr),
        "nodes",
        nodes,
        flush=True,
    )
    results = []
    failures = []
    allpolys = set()
    for s, v0, v1 in ambient_cases:
        ar_s = ar.mul(emb, roots[s][None, :, :]).sum(axis=1)
        ar_e = ar.mul(emb, roots["e1"][None, :, :]).sum(axis=1)
        support = (
            localambient if a3 else np.concatenate([normal, np.stack([ar_e, ar_s], axis=1)], axis=1)
        )
        sn = smith_normal_form(ar.ez(support), domain=sp.ZZ)
        diag = [abs(int(sn[i, i])) for i in range(sn.cols)]
        assert diag == [1] * (10 if a3 else 8)
        pair_expected = 14 if a3 else (6 if s in ["d1", "f1"] else 4)
        for mid in mids:
            vz = [v0[i] for i in [0, mid, 3]]
            vo = [v1[i] for i in [0, mid, 3]]
            den = math.lcm(*(int(sp.Rational(x).q) for v in vz + vo for x in v.flat))
            vz = [
                np.array([int(x * den) for x in v.flat], dtype=object).reshape(14, 2, 2) for v in vz
            ]
            vo = [
                np.array([int(x * den) for x in v.flat], dtype=object).reshape(14, 2, 2) for v in vo
            ]
            vm = [2 * x - y for x, y in zip(vz, vo)]
            vals = [
                [np.array([hp(r, v[:, k], ag) for k in range(2)], dtype=object) for v in vo]
                for r in rr
            ]
            apex = {i for i, z in enumerate(vals) if not z[-1].any()}
            hits = {i for i, z in enumerate(vals) if contains_zero([plane(x) for x in z])}
            bad = sorted(hits - apex)
            basezero = {i for i, z in enumerate(vals) if not z[0].any()}
            footzero = {i for i, z in enumerate(vals) if not z[1].any()}
            target = ar_s if a3 else (ar_e if mid == 1 else ar_s)
            expectedfoot = fixed | {
                i for i, r in enumerate(rr) if canonical(r) == canonical(target)
            }
            assert len(apex) == pair_expected and basezero == fixed
            assert footzero == expectedfoot and len(footzero) == 3
            badboundary = []
            for i, z in enumerate(vals):
                if i in fixed:
                    continue
                if contains_zero([plane(z[0]), plane(z[1]), plane(z[1])]) and z[1].any():
                    badboundary.append(i)
            assert not badboundary, (s, mid, "non-target open base-to-foot crossing", badboundary)
            if bad:
                failures.append({"pair": ["e1", s], "mid": mid, "bad": bad})
            polys = set()
            for r in rr:
                ev = [
                    scalar_tests(
                        [np.array([hp(r, v[:, k], ag) for k in range(2)], dtype=object) for v in w]
                    )
                    for w in [vz, vo, vm]
                ]
                for cc in zip(*ev):
                    pp = polynomial_coefficients(*cc)
                    if pp is not None:
                        polys.add(pp)
            delta = sp.Rational(1)
            while not all(uniform_sign_margin(pp, delta) > 0 for pp in polys):
                delta /= 10
            allpolys |= polys
            w = [clear(v0[i] + delta * (v1[i] - v0[i])) for i in [0, mid, 3]]
            vv = [
                [np.array([hp(r, v[:, k], ag) for k in range(2)], dtype=object) for v in w]
                for r in rr
            ]
            hit2 = {i for i, z in enumerate(vv) if contains_zero([plane(x) for x in z])}
            apex2 = {i for i, z in enumerate(vv) if not z[-1].any()}
            if hit2 - apex2:
                failures.append(
                    {
                        "pair": ["e1", s],
                        "mid": mid,
                        "small_delta": str(delta),
                        "bad": sorted(hit2 - apex2),
                    }
                )
            results.append(
                {
                    "pair": ["e1", s],
                    "triangle_mid": mid,
                    "support": sorted(apex),
                    "hits": sorted(hits),
                    "bad": bad,
                    "fixed_M_lines": sorted(fixed),
                    "simple_foot_lines": sorted(footzero),
                    "open_base_to_foot_extra_crossings": badboundary,
                    "ambient_normal_primitive_Smith": diag,
                    "uniform_parameter_upper": str(delta),
                    "sign_polynomial_count": len(polys),
                }
            )
        print(
            "PAIR", s, "bad", sum(len(x["bad"]) for x in results if x["pair"][1] == s), flush=True
        )
    out = {
        "verified": not failures,
        "scope": (
            "Complete exact all-ambient-mirror access to one actual A3 chart with simple f1,e1,d1 and certified inherited local phase."
            if a3
            else "Complete exact all-ambient-mirror transport triangles for added e1 and every Y533 root; local Coxeter phase is bound to the preceding certificate."
        ),
        "basepoint": "tau333-s*(1+sqrt3)*theta*f1/600; 0<s<=1",
        "basepoint_zero": np.vectorize(str)(tau).tolist(),
        "basepoint_one": np.vectorize(str)(base).tolist(),
        "center_N": ar.arr(cn),
        "center_Allcock": ar.arr(c),
        "local_A3_phase": {
            "basis": ["f1", "-e1", "d1"],
            "Gram": ar.arr(lg),
            "unperturbed_local_coordinates": np.vectorize(str)(lc0).tolist(),
            "parameter_match": "old negative t=s/100; 0<s<=1",
            "same_certified_simple_Coxeter_generators": True,
            "ambient_support_primitive_Smith": localprim,
        },
        "uniform_radius_sinh_squared": str(radius),
        "exact_vertex_margins": margins,
        "search_lattice": "full real Allcock unimodular lattice 3E8+II(2,2), 28 real coordinates",
        "search_reduction": [[int(x) for x in row] for row in u.tolist()],
        "positive_LDL_upper": [[str(x) for x in row] for row in upper.tolist()],
        "positive_LDL_diagonal": [str(dd[i, i]) for i in range(28)],
        "coordinate_bounds": limits,
        "ellipsoid_bound": str(bound),
        "exact_enumeration_nodes": nodes,
        "real_root_count": len(zz),
        "mirror_count": len(rr),
        "all_root_lines": [ar.arr(r) for r in rr],
        "triangles": results,
        "failures": failures,
        "all_sign_polynomials": [[list(c) for c in pp] for pp in sorted(allpolys)],
        "seconds": time.monotonic() - started,
    }
    (HERE / ("eleven_a_A3_access.json" if a3 else "eleven_a_e1_pair_access.json")).write_text(
        json.dumps(out, indent=2) + "\n"
    )
    print(
        "DONE verified",
        not failures,
        "polynomials",
        len(allpolys),
        "seconds",
        out["seconds"],
        flush=True,
    )


if __name__ == "__main__":
    main()
