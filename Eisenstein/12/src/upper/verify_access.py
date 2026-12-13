#!/usr/bin/env python3
"""Exact full-ambient access and constant-normal homotopies for twelve-ball.

The finite enclosure is certified by positive rational forms in all 28
real Allcock coordinates. Inherited enclosures are replayed exactly.
"""

from pathlib import Path
from itertools import combinations
from fractions import Fraction
from math import isqrt
import json, sys, time, math
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form
from verify_embeddings import prepare_twelve, OLD, ar
from exact_geometry_helpers import (
    hp,
    qhp,
    qmul,
    bar,
    clear,
    sign,
    plane,
    contains_zero,
    scalar_tests,
    polynomial_coefficients,
    uniform_sign_margin,
)
from eleven_a_e1_pair_access import enumerate_exact

HERE = Path(__file__).resolve().parent


def main():
    start = time.monotonic()
    kind = sys.argv[1] if len(sys.argv) > 1 else "pair"
    assert kind in ["pair", "a3", "new", "braid"]
    transported = kind in ["pair", "a3"]
    d = prepare_twelve()
    g = d["ag"]
    roots = d["roots"]
    tau = d["tau"]
    base = d["base"]
    nu = d["nu"]
    units = [
        np.array(x, dtype=object) for x in [[1, 0], [0, 1], [-1, -1], [-1, 0], [0, -1], [1, 1]]
    ]
    canonical = lambda v: min(tuple(map(int, ar.mul(v, z).flat)) for z in units)

    def project(v, names):
        vv = np.stack([roots[s] for s in names], axis=1)
        inverse = ar.ez(ar.gram(vv, g)).inv()
        out = v.copy()
        for k in range(2):
            hh = np.array([hp(roots[s], v[:, k], g) for s in names], dtype=object)
            co = np.array(list(inverse * sp.Matrix(list(hh.flat))), dtype=object).reshape(
                len(names), 2
            )
            out[:, k] -= ar.mul(vv, co[None, :, :]).sum(axis=1)
        return out

    oldbase = base.copy()
    for k in range(2):
        oldbase[:, k] += ar.mul(roots["f2"], ar.TH) / sp.Integer(600)
    cases = []
    if kind == "braid":
        tangent = ["a", "b1", "c1", "b2", "c2", "d2", "e2", "b3", "c3", "d3"]
        for root in tangent:
            assert (
                not hp(roots[root], roots["f1"], g).any()
                and not hp(roots[root], roots["e1"], g).any()
            )
        definitions = [
            ("W," + root, ["f1", "e1", root], target) for root in tangent for target in [root, "W"]
        ]
    elif kind == "new":
        definitions = [("e1,e2", ["e1", "e2"], target) for target in ["e1", "e2"]]
    elif kind == "a3":
        definitions = [("f1,e1,d1", ["f1", "e1", "d1"], target) for target in ["f1", "e1", "d1"]]
    else:
        definitions = [
            ("e1," + other, ["e1", other], target)
            for other in d["rr"]
            if other != "e1"
            for target in ["e1", other]
        ]
    for label, apex_names, target in definitions:

        def vertices(v):
            return [
                v,
                project(v, ["f1", "e1"] if target == "W" else [target]),
                project(v, apex_names),
            ]

        z = vertices(tau)
        one = vertices(base)
        if transported:
            z = z + vertices(tau)
            one = vertices(oldbase) + one
        cases.append((label, apex_names, target, z, one))

    q = ar.real_gram(g)
    if transported:
        old = json.loads(
            (
                OLD
                / ("eleven_a_A3_access.json" if kind == "a3" else "eleven_a_e1_pair_access.json")
            ).read_text()
        )
        c = d["apply"](d["a2"], np.array(old["center_Allcock"], dtype=object))
        radius = sp.Rational(old["uniform_radius_sinh_squared"])
    else:
        om = complex(-0.5, np.sqrt(3) / 2)
        gc = np.array(g[:, :, 0], float) + om * np.array(g[:, :, 1], float)

        def cv(v):
            vv = np.array(v[:, 0], float) + np.sqrt(3) * np.array(v[:, 1], float)
            return vv[:, 0] + om * vv[:, 1]

        verts = np.array([cv(v) for _, _, _, z, one in cases for v in z + one])
        norms = np.real(np.einsum("ni,ij,nj->n", verts.conj(), gc, verts))
        assert (norms < 0).all()
        cc = np.mean(verts / np.sqrt(-norms)[:, None], axis=0)
        rc2 = cc.imag / (np.sqrt(3) / 2)
        rc1 = cc.real + rc2 / 2
        c = np.rint(np.stack([rc1, rc2], axis=-1) * 1000000).astype(np.int64).astype(object)
        ce = np.array(c[:, 0], float) + om * np.array(c[:, 1], float)
        radii = abs(verts.conj() @ gc @ ce) ** 2 / (np.real(ce.conj() @ gc @ ce) * norms) - 1
        radius = sp.Rational(math.ceil(float(max(radii)) * 100) + 1, 100)
        print("new enclosure chosen radius", radius, "approx needed", float(max(radii)), flush=True)
    nc = -hp(c, c, g)[0]
    assert hp(c, c, g)[1] == 0 and nc > 0
    numer, denom = int((1 + radius).p), int((1 + radius).q)
    margins = []
    for label, _, _, z, one in cases:
        for v in z + one:
            v = clear(v)
            vv = qhp(v, v, g)
            cv = np.array([hp(c, v[:, k], g) for k in range(2)], dtype=object)
            margin = numer * (-nc) * vv - denom * qmul(cv, bar(cv))
            assert not margin[:, 1].any() and sign(margin[:, 0]) > 0, (label, "radius", margin)
            margins.append(list(map(int, margin[:, 0])))
        for x, y in combinations([clear(v) for v in z + one], 2):
            hh = qhp(x, y, g)
            assert not hh[:, 1].any() and sign(hh[:, 0]) < 0, (label, "real phase")
    print(
        "PASS exact enclosing ball for",
        len(cases),
        "access fans, including transported boundaries.",
        flush=True,
    )

    eb = [np.eye(28, dtype=object)[:, i].reshape(14, 2) for i in range(28)]
    aa = sp.Matrix([[hp(c, v, g)[i] for v in eb] for i in range(2)])
    ff = (
        q
        + sp.Rational(4, 3 * nc)
        * aa.T
        * sp.Matrix([[1, sp.Rational(-1, 2)], [sp.Rational(-1, 2), 1]])
        * aa
    )
    bound = 2 * (1 + 2 * radius)
    if transported:
        # The saved reduction acts in old ambient coordinates; conjugate it.
        old_u = sp.Matrix(old["search_reduction"])
        transform = old_u * ar.ez(d["a2"]).T
        assert all(x.q == 1 for x in transform)
    else:
        ch = np.linalg.cholesky(np.array(ff, dtype=float))
        rounded = sp.Matrix(np.rint(1000000 * ch).astype(np.int64).tolist())
        _, transform = rounded.lll_transform(delta=sp.Rational(3, 4))
    assert abs(transform.det()) == 1
    fr = transform * ff * transform.T
    br = transform * q * transform.T
    lower, dd = fr.LDLdecomposition(hermitian=False)
    upper = lower.T
    assert upper.T * dd * upper == fr and all(dd[i, i] > 0 for i in range(28))
    inv = fr.inv()
    limits = []
    for i in range(28):
        val = bound * inv[i, i]
        rr = isqrt(int(sp.floor(val)))
        limits.append(rr + int(bool(rr * rr < val)))
    zs, nodes = enumerate_exact(
        [[Fraction(x) for x in row] for row in upper.tolist()],
        [Fraction(dd[i, i]) for i in range(28)],
        limits,
        [[int(x) for x in row] for row in br.tolist()],
        Fraction(bound),
        2,
    )
    rootset = set()
    for z in zs:
        r = np.array(list(transform.T * sp.Matrix(z)), dtype=object).reshape(14, 2)
        assert np.array_equal(hp(r, r, g), [3, 0])
        rootset.add(canonical(r))
    assert len(rootset) * 6 == len(zs)
    if transported:
        oldset = {
            canonical(d["apply"](d["a2"], np.array(r, dtype=object))) for r in old["all_root_lines"]
        }
        assert oldset == rootset
    rr = [np.array(v, dtype=object).reshape(14, 2) for v in sorted(rootset)]
    print(
        "PASS complete enumeration:",
        len(zs),
        "real roots,",
        len(rr),
        "mirror lines;",
        nodes,
        "recursion nodes.",
        flush=True,
    )
    fixed = {i for i, r in enumerate(rr) if canonical(r) == canonical(nu)}
    released = {i for i, r in enumerate(rr) if canonical(r) == canonical(roots["f2"])}
    if kind == "braid":
        w_basis = np.stack([roots["f1"], roots["e1"]], axis=1)
        w_inverse = ar.ez(ar.gram(w_basis, g)).inv()
        w_lines = set()
        for i, r in enumerate(rr):
            hh = np.array([hp(roots[s], r, g) for s in ["f1", "e1"]], dtype=object)
            co = np.array(list(w_inverse * sp.Matrix(list(hh.flat))), dtype=object).reshape(2, 2)
            if np.array_equal(ar.mul(w_basis, co[None, :, :]).sum(axis=1), r):
                w_lines.add(i)
        assert len(w_lines) == 4
    records = []
    failures = []
    allpolys = set()
    for label, apex_names, target, z, one in cases:
        all_triples = list(combinations(range(len(z)), 3))
        # The homotopy is contained in the cone over old and new triangles.
        polys = set()
        minus = [2 * x - y for x, y in zip(z, one)]
        for r in rr:
            ev = [
                [np.array([hp(r, v[:, k], g) for k in range(2)], dtype=object) for v in vv]
                for vv in [z, one, minus]
            ]
            for inds in all_triples:
                tests = [scalar_tests([values[i] for i in inds]) for values in ev]
                for cc in zip(*tests):
                    pp = polynomial_coefficients(*cc)
                    if pp is not None:
                        polys.add(pp)
        delta = sp.Rational(1)
        while not all(uniform_sign_margin(pp, delta) > 0 for pp in polys):
            delta /= 10
        allpolys |= polys
        vs = [clear(x + delta * (y - x)) for x, y in zip(z, one)]
        vals = [
            [np.array([hp(r, v[:, k], g) for k in range(2)], dtype=object) for v in vs] for r in rr
        ]
        apex_indices = [2, 5] if transported else [2]
        apex_zero = [
            {i for i, values in enumerate(vals) if not values[k].any()} for k in apex_indices
        ]
        apex = set().union(*apex_zero)
        expected_apex = (
            6
            if kind == "braid"
            else (13 if kind == "a3" else (5 if any(s in ["f1", "d1"] for s in apex_names) else 3))
        )
        assert len(apex_zero[-1]) == expected_apex, (label, "complete new apex", apex_zero)
        if transported:
            assert apex_zero[0] == apex_zero[1] | released
        hits = {
            i
            for i, values in enumerate(vals)
            if any(contains_zero([plane(values[k]) for k in inds]) for inds in all_triples)
        }
        bad = sorted(hits - apex)
        base_indices = [0, 3] if transported else [0]
        basezero = [
            {i for i, values in enumerate(vals) if not values[k].any()} for k in base_indices
        ]
        assert basezero[-1] == fixed, (label, "base", basezero)
        foot_indices = [1, 4] if transported else [1]
        footzero = [
            {i for i, values in enumerate(vals) if not values[k].any()} for k in foot_indices
        ]
        targetset = (
            w_lines
            if target == "W"
            else {i for i, r in enumerate(rr) if canonical(r) == canonical(roots[target])}
        )
        assert footzero[-1] == fixed | targetset, (label, "simple foot")
        sweep_indices = [0, 1, 3, 4] if transported else [0, 1, 1]
        sweep_triples = list(combinations(sweep_indices, 3))
        sweep_hits = {
            i
            for i, values in enumerate(vals)
            if any(contains_zero([plane(values[k]) for k in inds]) for inds in sweep_triples)
        }
        allowed = fixed | targetset | (released if transported else set())
        badsweep = sorted(sweep_hits - allowed)
        support = np.stack([nu] + [roots[s] for s in apex_names], axis=1)
        sn = smith_normal_form(ar.ez(support), domain=sp.ZZ)
        smith = [abs(int(sn[i, i])) for i in range(sn.cols)]
        assert smith == [1] * sn.cols
        if bad or badsweep:
            failures.append(
                {"label": label, "target": target, "bad_hull": bad, "bad_access_sweep": badsweep}
            )
        record = {
            "label": label,
            "target": target,
            "uniform_s_upper": str(delta),
            "support_lines": sorted(apex),
            "apex_zero_sets": [sorted(v) for v in apex_zero],
            "hull_hits": sorted(hits),
            "bad_hull": bad,
            "bad_access_sweep": badsweep,
            "fixed_lines": sorted(fixed),
            "base_zero_sets": [sorted(v) for v in basezero],
            "simple_foot_zero_sets": [sorted(v) for v in footzero],
            "primitive_Smith": smith,
            "sign_polynomial_count": len(polys),
        }
        records.append(record)
        print("FAN", label, "via", target, "s<=", delta, "bad", len(bad), len(badsweep), flush=True)
    result = {
        "verified": not failures,
        "scope": "Exact full ambient enclosure, root enumeration and access-cone homotopy exclusion. Inherited local Coxeter marking is a separate input.",
        "kind": kind,
        "common_base": "tau333-s*(1+sqrt(3))*theta*(f1+f2)/600",
        "center_Allcock": ar.arr(c),
        "uniform_radius_sinh_squared": str(radius),
        "vertex_margins": margins,
        "search_reduction": [[int(x) for x in row] for row in transform.tolist()],
        "positive_LDL_upper": [[str(x) for x in row] for row in upper.tolist()],
        "positive_LDL_diagonal": [str(dd[i, i]) for i in range(28)],
        "coordinate_bounds": limits,
        "ellipsoid_bound": str(bound),
        "real_root_count": len(zs),
        "mirror_count": len(rr),
        "enumeration_nodes": nodes,
        "all_root_lines": [ar.arr(r) for r in rr],
        "fans": records,
        "failures": failures,
        "all_sign_polynomials": [[list(c) for c in pp] for pp in sorted(allpolys)],
        "seconds": time.monotonic() - start,
    }
    (HERE / ("access_" + kind + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    print(
        "DONE",
        kind,
        "verified",
        result["verified"],
        "polys",
        len(allpolys),
        "seconds",
        result["seconds"],
        flush=True,
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
