#!/usr/bin/env python3
"""Exact A3 branch-switch access inside the actual (f1,e1) braid source.

The three triangles identify the f2,e2,d2 based meridians at the same
L3 Coxeter chart, while retaining the marked L2(f1,e1).  Every possible
ambient trace is exhausted through the ordinary/long lists for N11.
"""

from pathlib import Path
from fractions import Fraction
import itertools, json, math, time
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_decomp, smith_normal_form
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
    fixed = ["f1", "e1"]
    added = ["f2", "e2", "d2"]
    for s in fixed:
        for t in added:
            assert not hp(r[s], r[t], G).any()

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
        return (
            [project(v, fixed)]
            + [project(v, fixed + [s]) for s in added]
            + [project(v, fixed + added)]
        )

    v0, v1 = vertices(tau), vertices(b)
    assert all(
        all(not hp(r[s], v[:, k], G).any() for k in range(2)) for s in fixed for v in v0 + v1
    )
    # The normal projections of these source basepoints are literally the
    # old negative-phase L3 coordinates, with arm1 renamed arm2.
    phasepath = HERE / "inherited_inputs/restored_e1_local_phase.json"
    phase = json.loads(phasepath.read_text())
    local_basis = [r["f2"], -r["e2"], r["d2"]]
    LG = np.array([[hp(x, y, G) for y in local_basis] for x in local_basis], dtype=object)
    assert LG.tolist() == phase["local_Gram"]
    LGi = ez(LG).inv()

    def local_coords(v):
        out = np.zeros((3, 2, 2), dtype=object)
        for k in range(2):
            hh = np.array([hp(x, v[:, k], G) for x in local_basis], dtype=object)
            out[:, k] = np.array(list(LGi * sp.Matrix(list(hh.flat))), dtype=object).reshape(3, 2)
        return out

    lc0, lc1 = local_coords(v0[0]), local_coords(v1[0])
    assert np.array_equal(lc0, rational(phase["base_coordinates_without_epsilon"]))
    ld = lc1 - lc0
    assert not ld[1:].any()
    assert np.array_equal(ld[0], -rational(phase["normal_phase_reference"]) / 100)
    assert phase["records"][0]["epsilon_sign"] == -1 and phase["records"][0]["bad"] == []
    # Verify the entire seven-dimensional Eisenstein normal support is
    # primitive in the actual Allcock lattice, so its root hull is the
    # stated 2L2+L3, with no folded branch in this prototype.
    lat = json.loads((HERE / "fi24_lattice_exact.json").read_text())
    AE = np.array(lat["N_to_Allcock_columns"], dtype=object)
    MM = np.array(lat["M_to_Allcock_columns"], dtype=object)
    AZ = sp.Matrix(
        json.loads((HERE / "ordered_pair_input.json").read_text())["Allcock_basis_real_columns"]
    )
    new = np.stack([r[s] for s in fixed + added], axis=1)
    ambient = np.concatenate([MM, mul(AE[:, :, None, :], new[None, :, :, :]).sum(axis=1)], axis=1)
    integral = AZ.inv() * ez(ambient)
    assert all(x.q == 1 for x in integral)
    sd = smith_normal_form(integral, domain=sp.ZZ)
    prim = [abs(int(sd[i, i])) for i in range(integral.cols)]
    assert prim == [1] * 14
    # A numerical optimizer suggested this integral center.  Only the
    # following exact radius inequalities are trusted.
    c = np.array(
        [
            [35, 36],
            [1, 34],
            [4358, 18],
            [-5376, -10772],
            [-37, -2],
            [958, 1880],
            [3784, -6],
            [-5198, -10399],
            [4310, -32],
            [-5374, -10758],
            [-13660, -45],
            [-1054, -15727],
        ],
        dtype=object,
    )
    nc = -hp(c, c, G)[0]
    assert hp(c, c, G)[1] == 0 and nc > 0
    radius = sp.Rational(3, 25)
    margins = []
    V = [clear(v) for v in v0 + v1]
    for v in V:
        vv = qhp(v, v, G)
        cv = np.array([hp(c, v[:, k], G) for k in range(2)], dtype=object)
        margin = 28 * (-nc) * vv - 25 * qmul(cv, bar(cv))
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
        fixed_lines = {
            i for i, root in enumerate(R) if not mul(bar(root[:, None, :]), G).sum(axis=0)[2:].any()
        }
        assert len(fixed_lines) == (4 if typ == "ordinary" else 0)
        tests = []
        polys = set()
        for mid, tag in enumerate(added, 1):
            vz = [v0[i] for i in [0, mid, 4]]
            vo = [v1[i] for i in [0, mid, 4]]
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
            assert not set(hits) - set(support), (typ, tag, hits, support)
            assert len(support) == (16 if typ == "ordinary" else 0), (typ, len(support))
            # Apart from the selected W roots that vanish identically,
            # the base-to-middle open access meets no extra mirror.
            identically = [i for i, z in enumerate(vals) if not z[0].any() and not z[1].any()]
            base_zero = {i for i, z in enumerate(vals) if not z[0].any()}
            middle_zero = {i for i, z in enumerate(vals) if not z[1].any()}
            assert base_zero == set(identically) == fixed_lines
            expected_middle = fixed_lines | (
                {i for i, root in enumerate(R) if canonical(root) == canonical(r[tag])}
                if typ == "ordinary"
                else set()
            )
            assert len(expected_middle) == (5 if typ == "ordinary" else 0)
            assert middle_zero == expected_middle, (
                typ,
                tag,
                "non-generic simple foot",
                middle_zero,
                expected_middle,
            )
            for i, z in enumerate(vals):
                if i in identically:
                    continue
                if contains_zero([plane(z[0]), plane(z[1]), plane(z[1])]):
                    assert i in support and not z[1].any(), (typ, tag, "bad access boundary", i)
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
            tests.append(
                {
                    "meridian": tag,
                    "triangle": [0, mid, 4],
                    "support": support,
                    "hits": hits,
                    "identically_zero_on_base_access": identically,
                    "simple_foot_zero_set": sorted(middle_zero),
                    "simple_foot_equals_fixed_W_plus_target": True,
                    "bad": [],
                }
            )
        delta = sp.Rational(1)
        while not all(uniform_sign_margin(pp, delta) > 0 for pp in polys):
            delta /= 10
        for mid, tag in enumerate(added, 1):
            W = [clear(v0[i] + delta * (v1[i] - v0[i])) for i in [0, mid, 4]]
            vals = [
                [np.array([hp(root, v[:, k], G) for k in range(2)], dtype=object) for v in W]
                for root in R
            ]
            sup = {i for i, z in enumerate(vals) if not z[-1].any()}
            hit = {i for i, z in enumerate(vals) if contains_zero([plane(x) for x in z])}
            assert not hit - sup
            assert {i for i, z in enumerate(vals) if not z[0].any()} == fixed_lines
            expected_middle = fixed_lines | (
                {i for i, root in enumerate(R) if canonical(root) == canonical(r[tag])}
                if typ == "ordinary"
                else set()
            )
            assert {i for i, z in enumerate(vals) if not z[1].any()} == expected_middle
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
            len(tests[0]["support"]),
            "uniforms<=",
            delta,
            "polynomials",
            len(polys),
            flush=True,
        )
    out = {
        "verified": True,
        "scope": "Actual f2,e2,d2 meridian access to one A3 Coxeter chart inside the full (f1,e1) braid source. Every N11 ambient trace was exhausted.",
        "basepoint": "p_(f1,e1)(tau9-s*(1+sqrt(3))*theta*(f1+f2)/600)",
        "fixed_marked_normals": fixed,
        "A3_simple_meridians": added,
        "ambient_support": "M + L2(f1,e1) + L3(f2,e2,d2)",
        "ambient_normal_Smith_invariants": prim,
        "local_negative_phase_binding": {
            "old_basis": phase["local_basis"],
            "new_basis": ["f2", "-e2", "d2"],
            "unperturbed_coordinates": encmat(lc0.reshape(3, 4)),
            "parameter_match": "old t = s/100; normal coefficient = -t*(1+sqrt(3))*theta/6",
            "exact_same_L3_phase_and_base_coordinates": True,
        },
        "braid_branch_switch": ["f2", "e2"],
        "orthogonal_branch_switch": ["f2", "e2", "d2", "f2", "e2", "f2"],
        "center": c.tolist(),
        "uniform_radius_sinh_squared": "3/25",
        "exact_vertex_margins": margins,
        "results": results,
        "seconds": time.monotonic() - started,
    }
    (HERE / "braid_source_A3_access.json").write_text(
        json.dumps(out, indent=2, default=lambda x: int(x)) + "\n"
    )
    print("PASS exact braid-source branch access seconds", round(out["seconds"], 3))


if __name__ == "__main__":
    main()
