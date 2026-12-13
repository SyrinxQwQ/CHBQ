#!/usr/bin/env python3
"""Full-ambient access fans for the nine genuine mixed tangential nooses.

The optional --probe only chooses a rational center.  The normal mode
independently checks exact radii and enumerates all ambient roots.
"""

from pathlib import Path
import json, sys, time, math
from fractions import Fraction
from itertools import combinations
from math import isqrt
from sympy.matrices.normalforms import smith_normal_form
import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lattice"))
import lattice_exact as ar
from baby_4l1_q222_lattice import old_model, efromz
from e1_pair_probe import prepare
from e1_pair_access import enumerate_exact
from exact_geometry_helpers import hp, qhp, qmul, bar, sign, plane, contains_zero, clear

NAMES = ["a", "b1", "c1", "d1", "b3", "c3", "d3", "s", "e13"]


def data():
    ag, normal, labels, oldy, _, _, _ = old_model()
    jj, ng, rs, tau, _, _ = prepare()
    emb = np.array(jj["N_columns"], dtype=object)
    tau = np.stack([ar.mm(emb, tau[:, d, None, :])[:, 0] for d in range(2)], axis=1)
    roots = {s: oldy[:, z] for z, s in enumerate(labels)}
    roots["nu2"] = normal[0]
    roots["nu3"] = normal[1]
    lat = json.loads((HERE.parent / "lattice/baby_4l1_q222_lattice.json").read_text())
    iso = np.array(lat["old_3L4_H_to_point_line_E_columns"], dtype=object)
    inv = efromz(ar.ez(iso).inv())
    for name, line in [("s", 9), ("e13", 2)]:
        r = ar.vec(
            14, {0: ar.ONE, **{z + 1: ar.ONE for z in range(13) if (z + line) % 13 in {0, 1, 3, 9}}}
        )
        roots[name] = ar.mm(inv, r[:, None, :])[:, 0]

    def proj(v, names):
        rr = np.stack([roots[s] for s in names], axis=1)
        gi = ar.ez(ar.gram(rr, ag)).inv()
        out = v.copy()
        for d in range(2):
            h = np.array([hp(roots[s], v[:, d], ag) for s in names], dtype=object)
            co = np.array(list(gi * sp.Matrix(list(h.flat))), dtype=object).reshape(len(names), 2)
            out[:, d] -= ar.mul(rr, co[None, :, :]).sum(axis=1)
        return out

    W = ["d2", "c2"]
    q = proj(tau, W)
    cases = []
    for s in NAMES:
        assert not hp(roots[s], roots["d2"], ag).any()
        assert not hp(roots[s], roots["c2"], ag).any()
        p = proj(tau, [s])
        z = proj(q, [s])
        cases.append((s, [tau, p, z], [tau, q, z]))
    return ag, roots, tau, q, cases


def main():
    started = time.time()
    ag, roots, tau, q, cases = data()
    if "--probe" in sys.argv:
        from scipy.optimize import minimize

        om = complex(-0.5, np.sqrt(3) / 2)
        gc = np.array(ag[..., 0], float) + om * np.array(ag[..., 1], float)

        def cx(v):
            a = np.array(v[:, 0], float) + np.sqrt(3) * np.array(v[:, 1], float)
            return a[:, 0] + om * a[:, 1]

        vv = np.array([cx(v) for s, x, y in cases for v in x + y])
        ns = np.real(np.einsum("ni,ij,nj->n", vv.conj(), gc, vv))
        assert (ns < 0).all()

        def obj(x):
            c = x[:14] + 1j * x[14:]
            nc = np.real(c.conj() @ gc @ c)
            if nc >= 0:
                return 1e6 + nc * 1e6
            return float(np.max(abs(vv.conj() @ gc @ c) ** 2 / (nc * ns) - 1))

        c = np.mean(vv / np.sqrt(-ns)[:, None], axis=0)
        z = minimize(
            obj,
            np.r_[c.real, c.imag],
            method="Nelder-Mead",
            options={"maxiter": 20000, "xatol": 1e-9, "fatol": 1e-9},
        )
        c = z.x[:14] + 1j * z.x[14:]
        b = c.imag / (np.sqrt(3) / 2)
        a = c.real + b / 2
        ci = np.rint(np.stack([a, b], axis=-1) * 100000).astype(np.int64)
        cc = ci[:, 0] + om * ci[:, 1]
        radii = abs(vv.conj() @ gc @ cc) ** 2 / (np.real(cc.conj() @ gc @ cc) * ns) - 1
        out = {"center_old_ambient": ci.tolist(), "approx_sinh_squared_radius": float(max(radii))}
        (HERE / "mixed_tangent_fan_center.json").write_text(json.dumps(out, indent=2) + "\n")
        print(out)
        return
    cen = json.loads((HERE / "mixed_tangent_fan_center.json").read_text())
    c = np.array(cen["center_old_ambient"], dtype=object)
    nc = -hp(c, c, ag)[0]
    assert hp(c, c, ag)[1] == 0 and nc > 0
    radius = sp.Rational(1, 10)
    margins = []
    for name, *triangles in cases:
        for tri in triangles:
            for x, y in combinations(tri, 2):
                z = qhp(x, y, ag)
                assert not z[:, 1].any() and sign(z[:, 0]) < 0
            for v in tri:
                vv = qhp(v, v, ag)
                cv = np.array([hp(c, v[:, d], ag) for d in range(2)], dtype=object)
                z = 11 * (-nc) * vv - 10 * qmul(cv, bar(cv))
                assert not z[:, 1].any() and sign(z[:, 0]) > 0, (name, "radius")
                margins.append([str(x) for x in z[:, 0]])
    qreal = ar.real_gram(ag)
    assert qreal.det() == 1
    eb = [np.eye(28, dtype=object)[:, i].reshape(14, 2) for i in range(28)]
    aa = sp.Matrix([[hp(c, v, ag)[i] for v in eb] for i in range(2)])
    ff = (
        qreal
        + sp.Rational(4, 3 * nc)
        * aa.T
        * sp.Matrix([[1, sp.Rational(-1, 2)], [sp.Rational(-1, 2), 1]])
        * aa
    )
    ch = np.linalg.cholesky(np.array(ff, dtype=float))
    rounded = sp.Matrix(np.rint(1000000 * ch).astype(np.int64).tolist())
    _, u = rounded.lll_transform(delta=sp.Rational(3, 4))
    assert abs(u.det()) == 1
    fr = u * ff * u.T
    br = u * qreal * u.T
    ll, dd = fr.LDLdecomposition(hermitian=False)
    upper = ll.T
    assert upper.T * dd * upper == fr and all(dd[i, i] > 0 for i in range(28))
    bound = 2 * (1 + 2 * radius)
    inv = fr.inv()
    limits = []
    for i in range(28):
        val = bound * inv[i, i]
        rr = isqrt(int(sp.floor(val)))
        limits.append(rr + int(bool(rr * rr < val)))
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
    candidates = set()
    for z in zz:
        r = np.array(list(u.T * sp.Matrix(z)), dtype=object).reshape(14, 2)
        assert np.array_equal(hp(r, r, ag), [3, 0])
        candidates.add(canonical(r))
    assert len(candidates) * 6 == len(zz)
    rr = [np.array(x, dtype=object).reshape(14, 2) for x in sorted(candidates)]
    normal_names = ["f1", "nu2", "nu3"]
    normal_columns = np.stack([roots[s] for s in normal_names], axis=1)
    mixed_columns = np.stack([roots[s] for s in normal_names + ["d2", "c2"]], axis=1)
    sm = smith_normal_form(ar.ez(mixed_columns), domain=sp.ZZ)
    assert [abs(int(sm[i, i])) for i in range(10)] == [1] * 10
    fixed = {
        z for z, r in enumerate(rr) if canonical(r) in {canonical(roots[s]) for s in normal_names}
    }
    assert len(fixed) == 3
    records = []
    failures = []
    primitive = []
    for name, *triangles in cases:
        cols = np.concatenate([mixed_columns, roots[name][:, None, :]], axis=1)
        sm = smith_normal_form(ar.ez(cols), domain=sp.ZZ)
        diagonal = [abs(int(sm[i, i])) for i in range(12)]
        assert diagonal == [1] * 12
        primitive.append({"root": name, "complete_normal_type": "L2+4L1", "real_Smith": diagonal})
        for num, tri in enumerate(triangles):
            vals = [
                [np.array([hp(r, v[:, d], ag) for d in range(2)], dtype=object) for v in tri]
                for r in rr
            ]
            apex = {i for i, z in enumerate(vals) if not z[-1].any()}
            hits = {i for i, z in enumerate(vals) if contains_zero([plane(x) for x in z])}
            basezero = {i for i, z in enumerate(vals) if not z[0].any()}
            middlezero = {i for i, z in enumerate(vals) if not z[1].any()}
            assert basezero == fixed and len(apex) == 8
            assert len(middlezero) == (4 if num == 0 else 7)
            if num == 0:
                assert middlezero == fixed | {
                    z for z, r in enumerate(rr) if canonical(r) == canonical(roots[name])
                }
            bad = sorted(hits - apex)
            if bad:
                failures.append({"root": name, "triangle": num, "bad": bad})
            open_crossings = []
            for z, v in enumerate(vals):
                if z in basezero:
                    continue
                if contains_zero([plane(v[0]), plane(v[1]), plane(v[1])]) and v[1].any():
                    open_crossings.append(z)
            assert not open_crossings
            if num == 1:
                tangent_crossings = []
                for z, v in enumerate(vals):
                    if z in middlezero:
                        continue
                    if contains_zero([plane(v[1]), plane(v[2]), plane(v[2])]) and v[2].any():
                        tangent_crossings.append(z)
                assert not tangent_crossings
            records.append(
                {
                    "root": name,
                    "triangle": num,
                    "apex_support": sorted(apex),
                    "hits": sorted(hits),
                    "bad": bad,
                    "base_normal_lines": sorted(basezero),
                    "middle_foot_lines": sorted(middlezero),
                    "open_access_extra_crossings": open_crossings,
                }
            )
    out = {
        "verified": not failures,
        "scope": "Exact complete ambient-root projection fans for W=<d2,c2> and nine old canonical tangential meridians.",
        "normal_pair": ["d2", "c2"],
        "tangent_roots": NAMES,
        "mixed_primitive_real_Smith": [1] * 10,
        "tangent_normal_flags": primitive,
        "center": ar.arr(c),
        "radius_sinh_squared": str(radius),
        "exact_margins": margins,
        "real_root_count": len(zz),
        "mirror_count": len(rr),
        "enumeration_nodes": nodes,
        "all_mirror_roots": [ar.arr(r) for r in rr],
        "triangles": records,
        "failures": failures,
        "basis_reduction": [[int(x) for x in row] for row in u.tolist()],
        "LDL_upper": [[str(x) for x in row] for row in upper.tolist()],
        "LDL_diagonal": [str(dd[i, i]) for i in range(28)],
        "seconds": time.time() - started,
    }
    (HERE / "mixed_tangent_fan.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        "PASS" if out["verified"] else "FAIL",
        len(rr),
        "mirrors",
        nodes,
        "enumeration nodes",
        len(failures),
        "bad triangles",
        out["seconds"],
        "seconds",
    )
    print(failures)


if __name__ == "__main__":
    main()
