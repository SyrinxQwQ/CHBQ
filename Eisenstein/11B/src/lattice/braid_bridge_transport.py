#!/usr/bin/env python3
"""New complete trace transport of e2 into the (f1,e1) braid stratum.

This supplies an actual odd bridge beyond the mixed-source image with
isolated f2. Together those images force the braid-source double
centralizer to be S3; full monodromy of the entire braid source is not
presupposed. Enumeration is exact Fraction recursion.
"""

from pathlib import Path
from fractions import Fraction
import itertools, json, math, time
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_decomp
from cross_pair_certificate import (
    hp,
    mul,
    bar,
    ez,
    realgram,
    rational,
    clear,
    qhp,
    qmul,
    sign,
    plane,
    contains_zero,
    scalar_tests,
    polynomial_coefficients,
    uniform_sign_margin,
    encmat,
)
from cross_pair_exact_replay import enumerate_exact

HERE = Path(__file__).resolve().parent


def main():
    started = time.monotonic()
    inputpath = HERE / "cross_pair_input.json"
    data = json.loads(inputpath.read_text())
    G = np.array(data["N_Gram"], dtype=object)
    B = np.array(data["root_columns"], dtype=object)
    r = {s: B[:, i] for i, s in enumerate(data["root_labels"])}
    b = rational(data["basepoint"])
    tau = rational(data["tau11_unperturbed"])
    for s in ["f1", "e1"]:
        assert not hp(r[s], r["e2"], G).any()
    assert np.array_equal(mul(bar(hp(r["f2"], r["e2"], G)), hp(r["f2"], r["e2"], G)), [3, 0])

    def project(v, tags):
        R = np.stack([r[s] for s in tags], axis=1)
        GG = np.array([[hp(r[s], r[t], G) for t in tags] for s in tags], dtype=object)
        gi = ez(GG).inv()
        out = v.copy()
        for k in range(2):
            hs = np.array([hp(r[s], v[:, k], G) for s in tags], dtype=object)
            co = np.array(list(gi * sp.Matrix(list(hs.flat))), dtype=object).reshape(len(tags), 2)
            out[:, k] -= mul(R, co[None, :, :]).sum(axis=1)
        return out

    def vertices(v):
        return [v, project(v, ["f1", "e1"]), project(v, ["e2"]), project(v, ["f1", "e1", "e2"])]

    v0, v1 = vertices(tau), vertices(b)
    c = np.array(
        [
            [-3, 0],
            [178, 357],
            [1140, 0],
            [-1174, -2348],
            [-163, 0],
            [339, 678],
            [1381, 0],
            [-1254, -2509],
            [872, 0],
            [-1085, -2170],
            [-2751, 0],
            [-213, -3177],
        ],
        dtype=object,
    )
    nc = -hp(c, c, G)[0]
    assert hp(c, c, G)[1] == 0 and nc > 0
    radius = sp.Rational(3, 50)
    margins = []
    V = [clear(v) for v in v0 + v1]
    for v in V:
        vv = qhp(v, v, G)
        cv = np.array([hp(c, v[:, k], G) for k in range(2)], dtype=object)
        margin = 53 * (-nc) * vv - 50 * qmul(cv, bar(cv))
        assert not margin[:, 1].any() and sign(margin[:, 0]) > 0
        margins.append(list(map(int, margin[:, 0])))
    for v, w in itertools.combinations(V, 2):
        hh = qhp(v, w, G)
        assert not hh[:, 1].any() and sign(hh[:, 0]) < 0
    Q = realgram(G)
    theta = np.array([1, 2], dtype=object)
    K = ez(mul(G, -theta) / sp.Integer(3))
    sd, su, sv = smith_normal_decomp(K, domain=sp.ZZ)
    assert sd == su * K * sv and abs(sv.det()) == 1
    Slong = sv * sp.diag(*[2 // math.gcd(abs(int(sd[i, i])), 2) for i in range(24)])
    assert all(int(x) % 2 == 0 for x in K * Slong)
    eb = [np.eye(24, dtype=object)[:, i].reshape(12, 2) for i in range(24)]
    units = [
        np.array(z, dtype=object) for z in [[1, 0], [0, 1], [-1, -1], [-1, 0], [0, -1], [1, 1]]
    ]
    canonical = lambda v: min(tuple(map(int, mul(v, u).flat)) for u in units)
    results = []
    for typ, S, target in [("ordinary", sp.eye(24), 2), ("long", Slong, 4)]:
        bound = target * (1 + 2 * radius)
        A = sp.Matrix([[hp(c, v, G)[i] for v in eb] for i in range(2)]) * S
        B0 = S.T * Q * S
        F = (
            B0
            + sp.Rational(4, 3 * nc)
            * A.T
            * sp.Matrix([[1, sp.Rational(-1, 2)], [sp.Rational(-1, 2), 1]])
            * A
        )
        ch = np.linalg.cholesky(np.array(F, dtype=float))
        rounded = sp.Matrix(np.rint(1000000 * ch).astype(np.int64).tolist())
        _, U = rounded.lll_transform(delta=sp.Rational(3, 4))
        assert abs(U.det()) == 1
        FR = U * F * U.T
        BR = U * B0 * U.T
        L, DD = FR.LDLdecomposition(hermitian=False)
        upper = L.T
        dd = [DD[i, i] for i in range(24)]
        assert upper.T * DD * upper == FR and all(x > 0 for x in dd)
        inv = FR.inv()
        M = []
        for i in range(24):
            val = bound * inv[i, i]
            m = math.isqrt(int(sp.floor(val)))
            M.append(m + int(bool(m * m < val)))
        zz, nodes = enumerate_exact(
            [[Fraction(x) for x in row] for row in upper.tolist()],
            list(map(Fraction, dd)),
            M,
            [[int(x) for x in row] for row in BR.tolist()],
            Fraction(bound),
            target,
        )
        rr = set()
        T = S * U.T
        for z in zz:
            root = np.array(list(T * sp.Matrix(z)), dtype=object).reshape(12, 2)
            assert np.array_equal(hp(root, root, G), [3 * target // 2, 0])
            rr.add(canonical(root))
        assert len(rr) * 6 == len(zz)
        R = [np.array(root, dtype=object).reshape(12, 2) for root in sorted(rr)]
        tests = []
        polys = set()
        for mid in [1, 2]:
            vz = [v0[i] for i in [0, mid, 3]]
            vo = [v1[i] for i in [0, mid, 3]]
            den = math.lcm(*(int(sp.Rational(x).q) for v in vz + vo for x in v.flat))
            vz = [
                np.array([int(x * den) for x in v.flat], dtype=object).reshape(12, 2, 2) for v in vz
            ]
            vo = [
                np.array([int(x * den) for x in v.flat], dtype=object).reshape(12, 2, 2) for v in vo
            ]
            vm = [2 * x - y for x, y in zip(vz, vo)]
            vals = [
                [np.array([hp(root, v[:, k], G) for k in range(2)], dtype=object) for v in vo]
                for root in R
            ]
            support = [i for i, z in enumerate(vals) if not z[-1].any()]
            hits = [i for i, z in enumerate(vals) if contains_zero([plane(x) for x in z])]
            assert not set(hits) - set(support), (typ, mid, hits, support)
            assert len(support) == (5 if typ == "ordinary" else 0)
            for root in R:
                ev = [
                    scalar_tests(
                        [
                            np.array([hp(root, v[:, k], G) for k in range(2)], dtype=object)
                            for v in W
                        ]
                    )
                    for W in [vz, vo, vm]
                ]
                for cc in zip(*ev):
                    pp = polynomial_coefficients(*cc)
                    if pp is not None:
                        polys.add(pp)
            tests.append({"triangle": [0, mid, 3], "support": support, "hits": hits, "bad": []})
        delta = sp.Rational(1)
        while not all(uniform_sign_margin(pp, delta) > 0 for pp in polys):
            delta /= 10
        # Recheck once within the interval whose complete predicate signs are fixed.
        for mid in [1, 2]:
            W = [clear(v0[i] + delta * (v1[i] - v0[i])) for i in [0, mid, 3]]
            vals = [
                [np.array([hp(root, v[:, k], G) for k in range(2)], dtype=object) for v in W]
                for root in R
            ]
            sup = {i for i, z in enumerate(vals) if not z[-1].any()}
            hit = {i for i, z in enumerate(vals) if contains_zero([plane(x) for x in z])}
            assert not hit - sup
        results.append(
            {
                "type": typ,
                "search_basis": S.tolist(),
                "search_index": int(abs(S.det())),
                "ellipsoid_bound": str(bound),
                "unimodular_reduction": U.tolist(),
                "LDL_upper": encmat(upper),
                "LDL_diagonal": list(map(str, dd)),
                "coordinate_bounds": M,
                "exact_recursion_nodes": nodes,
                "real_roots": len(zz),
                "mirror_count": len(rr),
                "root_columns": [x.tolist() for x in R],
                "triangles": tests,
                "uniform_s_upper": str(delta),
                "sign_polynomial_count": len(polys),
                "sign_polynomials": [[list(c) for c in pp] for pp in sorted(polys)],
            }
        )
        print(
            "PASS",
            typ,
            "mirrors",
            len(rr),
            "nodes",
            nodes,
            "support",
            tests[0]["support"],
            "uniforms<=",
            delta,
            "polynomials",
            len(polys),
            flush=True,
        )
    # The five support lines have the exact L2(f1,e1)+L1(e2) Gram support.
    out = {
        "verified": True,
        "scope": "Actual e2 meridian transport into (f1,e1) full braid stratum at the common basepoint, for all sufficiently small double-normal perturbations.",
        "basepoint": "tau9-s*(1+sqrt(3))*theta*(f1+f2)/600",
        "full_support": "M + L2(f1,e1) + L1(e2)",
        "braid_stratum_normals": ["f1", "e1"],
        "bridge_meridian": "e2",
        "bridge_braids_with_isolated_normal": "f2",
        "center": c.tolist(),
        "uniform_radius_sinh_squared": "3/50",
        "exact_vertex_margins": margins,
        "results": results,
        "seconds": time.monotonic() - started,
    }
    (HERE / "braid_bridge_transport.json").write_text(
        json.dumps(out, indent=2, default=lambda x: int(x)) + "\n"
    )
    print("PASS exact bridge transport seconds", round(out["seconds"], 3))


if __name__ == "__main__":
    main()
