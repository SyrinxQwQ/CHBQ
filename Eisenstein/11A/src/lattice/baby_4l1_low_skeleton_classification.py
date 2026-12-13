#!/usr/bin/env python3
"""All root types outside marked-normal enhancement in ball dimensions 0..2.

This classifies root types and possible root-free saturation dimensions, not
arithmetic orbits of marked codes.  The exclusion argument is exhaustive.  An
explicit Eisenstein-compatible gluing into an even unimodular signature(26,2)
lattice is supplied for every surviving type/dimension.  Multiple codes of
the same parameters may give additional marked arithmetic orbits.
"""

from pathlib import Path
from itertools import product
from collections import Counter
import json
import numpy as np
import sympy as sp
from sympy.matrices.normalforms import hermite_normal_form, smith_normal_form
import lattice_exact as ar

HERE = Path(__file__).resolve().parent


def rref3(a):
    a = np.asarray(a, dtype=int).copy() % 3
    if a.ndim == 1:
        a = a.reshape(1, -1)
    r = 0
    for c in range(a.shape[1]):
        js = [j for j in range(r, len(a)) if a[j, c]]
        if not js:
            continue
        j = js[0]
        a[[r, j]] = a[[j, r]]
        a[r] = (int(a[r, c]) * a[r]) % 3
        for j in range(len(a)):
            if j != r and a[j, c]:
                a[j] = (a[j] - int(a[j, c]) * a[r]) % 3
        r += 1
        if r == len(a):
            break
    return a[:r]


def kernel3(a):
    a = rref3(a)
    n = a.shape[1]
    piv = [next(i for i, v in enumerate(row) if v) for row in a]
    out = []
    for j in range(n):
        if j in piv:
            continue
        v = np.zeros(n, dtype=int)
        v[j] = 1
        for row, p in zip(a, piv):
            v[p] = -row[j] % 3
        out.append(v)
    return np.asarray(out, dtype=int).reshape(-1, n)


def words3(g):
    return [
        tuple(int(t) for t in (np.asarray(x, dtype=int) @ g) % 3)
        for x in product(range(3), repeat=len(g))
    ]


def shorten(g, indices):
    indices = sorted(indices)
    coeff = kernel3(g[:, indices].T)
    keep = [j for j in range(g.shape[1]) if j not in indices]
    return rref3((coeff @ g)[:, keep])


def golay():
    c = np.zeros((6, 6), dtype=int)
    c[0, 1:] = 1
    c[1:, 0] = 1
    for i in range(5):
        for j in range(5):
            if i != j:
                c[i + 1, j + 1] = 1 if (i - j) % 5 in (1, 4) else -1
    assert np.array_equal(c @ c.T, 5 * np.eye(6, dtype=int))
    g = np.hstack((np.eye(6, dtype=int), c)) % 3
    assert not (g @ g.T % 3).any()
    assert Counter(sum(t != 0 for t in x) for x in words3(g)) == {0: 1, 6: 264, 9: 440, 12: 24}
    return g


def plane13():
    points = []
    for t in product(range(3), repeat=3):
        if not any(t):
            continue
        first = next(x for x in t if x)
        v = tuple(first * x % 3 for x in t)
        if v not in points:
            points.append(v)
    lines = np.array(
        [[int(sum(x * y for x, y in zip(p, l)) % 3 == 0) for p in points] for l in points]
    )
    g = rref3(lines[1:] - lines[0])
    assert g.shape == (6, 13) and not (g @ g.T % 3).any()
    assert min(sum(t != 0 for t in x) for x in words3(g) if any(x)) == 6
    assert all(any(g[:, j]) for j in range(13))
    return g, points, lines


def griesmer6(k):
    return sum((6 + 3**i - 1) // 3**i for i in range(k))


def exhaustive_parameters():
    allowed = []
    excluded = []
    for r in (11, 12, 13):
        k = 14 - r
        for p, q, b, d in product(range(4, 14), range(4), range(5), range(4)):
            if p + 3 * q + 2 * b + 4 * d != r:
                continue
            m = p + q
            dims = []
            # Root-free F4 glue has distance >=4, so it is zero for b<=3;
            # for b=4, Singleton gives at most dimension one.
            for g2 in range(2 if b == 4 else 1):
                if b - 2 * g2 > k:
                    continue
                for g in range(m // 2 + 1):
                    if m - 2 * g > k:
                        continue
                    if m % 2 == 0 and g == m // 2 and (q - m // 2) % 2:
                        continue
                    z = max(0, g - q)
                    if p < griesmer6(z):
                        continue
                    dims.append((g, g2))
            entry = {
                "rank": r,
                "ball_dimension": 13 - r,
                "p_L1": p,
                "q_L3": q,
                "b_L2": b,
                "d_L4": d,
                "possible_glue_dimensions": dims,
            }
            (allowed if dims else excluded).append(entry)
    assert len(allowed) == 16 and sum(len(x["possible_glue_dimensions"]) for x in allowed) == 18
    assert all(g2 == 0 for x in allowed for g, g2 in x["possible_glue_dimensions"])
    return allowed, excluded


def make_code(p, q, g):
    gg = golay()
    if q == 0:
        if p == 13:
            assert g == 6
            return np.hstack((gg, np.zeros((6, 1), dtype=int)))
        if p == 12 and g == 6:
            return gg
        if p == 12 and g == 5:
            return np.hstack((shorten(gg, [11]), np.zeros((5, 1), dtype=int)))
        if p == 11 and g == 4:
            return np.hstack((shorten(gg, [10, 11]), np.zeros((4, 1), dtype=int)))
        out = shorten(gg, list(range(p, 12)))
        assert out.shape == (g, p)
        return out
    h = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=int)
    if p == 4:
        assert q == g
        return np.hstack((h[:, :q].T, np.eye(q, dtype=int))) % 3
    if p == 5 and q == 2:
        return np.hstack((h[:, :2].T, np.zeros((2, 1), dtype=int), np.eye(2, dtype=int))) % 3
    if p == 6:
        if q == 1:
            return np.array([[1, 1, 1, 1, 1, 1, 0], [1, 1, -1, -1, 0, 0, 1]]) % 3
        assert q == 2 and g == 3
        return (
            np.array(
                [[1, 1, 1, 1, 1, 1, 0, 0], [1, 1, -1, -1, 0, 0, 1, 0], [1, -1, 0, 0, 1, -1, 0, 1]]
            )
            % 3
        )
    assert q == 1 and p in (8, 9, 10)
    # (x,y,y) in Golay is sent to (x,y), replacing two A2 coordinates
    # by one E6 discriminant coordinate.  Its minimum norm is unchanged.
    coeff = kernel3((gg[:, 10] - gg[:, 11]).reshape(1, -1))
    collapsed = rref3((coeff @ gg)[:, :11])
    assert collapsed.shape == (5, 11)
    out = shorten(collapsed, list(range(p, 10)))
    assert out.shape == (g, p + 1)
    return out


def ints(a):
    assert all(sp.Rational(x).q == 1 for x in a)
    return [[int(x) for x in row] for row in a.tolist()]


def quotient_basis(code, weights):
    perp = kernel3(code * np.asarray(weights)[None, :])
    rows = code.copy()
    extra = []
    for v in perp:
        nxt = rref3(np.vstack((rows, v)))
        if len(nxt) > len(rows):
            extra.append(v)
            rows = nxt
    extra = np.asarray(extra, dtype=int).reshape(-1, len(weights))
    assert len(extra) == len(weights) - 2 * len(code)
    return extra


def anti_matrix(target, diag):
    n = len(diag)
    if n == 0:
        return np.zeros((0, 0), dtype=int)
    target = (-np.asarray(target, dtype=int)) % 3
    diag = np.asarray(diag, dtype=int) % 3
    vs = [np.asarray(v, dtype=int) for v in product(range(3), repeat=n) if any(v)]
    chosen = []

    def rec(i):
        if i == n:
            return np.stack(chosen, axis=1)
        for v in vs:
            if int((v * diag) @ v) % 3 != int(target[i, i]):
                continue
            if any(int((u * diag) @ v) % 3 != int(target[j, i]) for j, u in enumerate(chosen)):
                continue
            if len(rref3(np.array(chosen + [v]))) != i + 1:
                continue
            chosen.append(v)
            ans = rec(i + 1)
            if ans is not None:
                return ans
            chosen.pop()
        return None

    ans = rec(0)
    assert ans is not None
    assert not ((ans.T @ np.diag(diag) @ ans - target) % 3).any()
    return ans


def certify(entry, g):
    p, q, b, d = (entry[x] for x in ("p_L1", "q_L3", "b_L2", "d_L4"))
    r = entry["rank"]
    k = 14 - r
    m = p + q
    n3 = m - 2 * g
    code = rref3(make_code(p, q, g))
    assert code.shape == (g, m)
    weights = [1] * p + [2] * q
    assert not ((code * np.array(weights)) @ code.T % 3).any()
    words = words3(code)
    spectrum = Counter(sum(w * (v != 0) for w, v in zip(weights, c)) for c in words)
    assert len(words) == 3**g and min(w for w in spectrum if w) > 0
    assert min(w for w in spectrum if w) >= 6
    assert all(not any(c[:4]) or any(c[4:]) for c in words if any(c))
    # Positive root lattice R in the first r E-coordinates.
    hg = np.zeros((14, 14, 2), dtype=object)
    off = 0
    r3 = []
    r2 = []
    for size in [1] * p + [3] * q + [2] * b + [4] * d:
        hg[off : off + size, off : off + size] = ar.chain(size)
        qi = ar.real_gram(ar.chain(size)).inv()
        v = sp.zeros(28, 1)
        v[2 * off : 2 * (off + size), 0] = qi[:, 0]
        if size in (1, 3):
            r3.append(v)
        if size == 2:
            r2.append(v)
        off += size
    assert off == r
    k3 = []
    k2 = []
    kdiag = []
    if n3 == k:
        # k-1 positive lines and one negative line; make b of the lines
        # twice as long to match the F4 factors.  b <= k-1 in these cases,
        # except k=1,b=1, where the unique line is negative.
        for j in range(k):
            scale = 2 if j < b else 1
            sign = 1 if j < k - 1 else -1
            hg[r + j, r + j] = [3 * scale * sign, 0]
            v = sp.zeros(28, 1)
            v[2 * (r + j) : 2 * (r + j) + 2, 0] = sp.Matrix([sp.Rational(2, 3), sp.Rational(1, 3)])
            k3.append(v)
            kdiag.append(scale * sign)
            if scale == 2:
                t = sp.zeros(28, 1)
                t[2 * (r + j)] = sp.Rational(1, 2)
                k2.append(t)
    else:
        assert (k, n3, b) in [(3, 1, 0), (2, 0, 0)]
        if n3:
            hg[r, r] = [3, 0]
            v = sp.zeros(28, 1)
            v[2 * r : 2 * r + 2, 0] = sp.Matrix([sp.Rational(2, 3), sp.Rational(1, 3)])
            k3 = [v]
            kdiag = [1]
        hpos = r + n3
        hg[hpos, hpos + 1] = ar.TH
        hg[hpos + 1, hpos] = -ar.TH
    form = ar.real_gram(hg)
    om = sp.diag(*([sp.Matrix([[0, -1], [1, -1]])] * 14))
    assert om.T * form * om == form
    assert len(k2) == b
    r3mat = sp.Matrix.hstack(*r3)
    inner = [r3mat * sp.Matrix(row.tolist()) for row in code]
    residue = quotient_basis(code, weights)
    discgram = (residue * np.asarray(weights)) @ residue.T % 3
    anti = anti_matrix(discgram, kdiag)
    outer = []
    for j, u in enumerate(residue):
        a = r3mat * sp.Matrix(u.tolist())
        z = sum((int(anti[t, j]) * k3[t] for t in range(n3)), sp.zeros(28, 1))
        outer.append(a + z)
    for a, z in zip(r2, k2):
        outer.extend([a + z, om * (a + z)])
    glue = inner + outer
    assert all((v.T * form * v)[0] % 2 == 0 for v in glue)
    assert all((u.T * form * v)[0].q == 1 for u in glue for v in glue)
    assert all(x.q == 1 for v in glue for x in form * v)
    mat = sp.eye(28).row_join(sp.Matrix.hstack(*glue))
    integral = 6 * mat
    assert all(x.q == 1 for x in integral)
    basis = hermite_normal_form(integral.applyfunc(lambda x: sp.Integer(int(x)))) / 6
    index = 3 ** (m - g) * 4**b
    assert basis.det() == sp.Rational(1, index)
    bi = basis.inv()
    ambient = basis.T * form * basis
    assert ambient.det() == 1 and all(x.q == 1 for x in ambient)
    assert all(ambient[j, j] % 2 == 0 for j in range(28))
    oo = bi * om * basis
    assert all(x.q == 1 for x in oo)
    assert oo**2 + oo + sp.eye(28) == sp.zeros(28)
    assert oo.T * ambient * oo == ambient
    aa = ambient - ambient * oo
    bb = -ambient - 2 * ambient * oo
    assert all((a + b) % 3 == 0 for a, b in zip(aa, bb))
    # Exact primitive saturation S, its complement K, and marked M=4L1.
    rawS = sp.eye(2 * r).row_join(sp.Matrix.hstack(*(v[: 2 * r, 0] for v in inner)))
    three = 3 * rawS
    assert all(x.q == 1 for x in three)
    sb = hermite_normal_form(three.applyfunc(lambda x: sp.Integer(int(x)))) / 3
    assert sb.det() == sp.Rational(1, 3**g)
    semb = sp.zeros(28, 2 * r)
    semb[: 2 * r, :] = sb
    named = {"M4L1": sp.eye(28)[:, :8], "saturated_positive_S": semb, "K": sp.eye(28)[:, 2 * r :]}
    primitive = {}
    actual_embeddings = {}
    for name, a in named.items():
        e = bi * a
        assert all(x.q == 1 for x in e)
        smith = smith_normal_form(e, domain=sp.ZZ)
        dd = [abs(int(smith[j, j])) for j in range(smith.cols)]
        assert dd == [1] * smith.cols
        primitive[name] = dd
        actual_embeddings[name] = ints(e)
    assert (semb.T * form * semb).det() == 3**n3 * 4**b
    root_count = 6 * p + 72 * q + 24 * b + 240 * d
    key = f"r{r}_L1x{p}_L3x{q}_L2x{b}_L4x{d}_g{g}"
    out = dict(entry)
    out.update(
        {
            "key": key,
            "three_primary_glue_dimension": g,
            "two_primary_glue_dimension": 0,
            "root_free_glue_index": 3**g,
            "saturation_discriminant_order": 3**n3 * 4**b,
            "saturation_discriminant_3_length": n3,
            "saturation_discriminant_F4_length": b,
            "code_generator": code.tolist(),
            "weighted_code_enumerator": dict(sorted(spectrum.items())),
            "complete_positive_root_count": root_count,
            "complete_positive_root_line_count": root_count // 6,
            "ambient_glue_index_over_R_plus_K": index,
            "ambient_E_signature": [13, 1],
            "R_plus_K_E_Gram": ar.arr(hg),
            "primitive_S_basis_in_R": [[str(x) for x in row] for row in sb.tolist()],
            "residual_discriminant_basis": residue.tolist(),
            "three_primary_anti_isometry": anti.tolist(),
            "glue_generators": [[str(x) for x in v] for v in glue],
            "ambient_Z_basis": [[str(x) for x in row] for row in basis.tolist()],
            "ambient_real_Gram": ints(ambient),
            "ambient_order3_matrix": ints(oo),
            "primitive_Smith": primitive,
            "actual_integer_embedding_columns": actual_embeddings,
            "verified": True,
            "orbit_scope": "One explicit marked embedding for this root type and saturation dimension; no uniqueness of code or marked arithmetic orbit is claimed.",
        }
    )
    return out


def main():
    allowed, excluded = exhaustive_parameters()
    results = []
    for e in allowed:
        for g, g2 in e["possible_glue_dimensions"]:
            assert g2 == 0
            result = certify(e, g)
            results.append(result)
            print(
                "PASS", result["key"], "disc", result["saturation_discriminant_order"], flush=True
            )
    pg, points, lines = plane13()
    # Record a second inequivalent root-free code of the same 13L1 type.
    # The first code has a zero coordinate; the projective-plane code has none.
    # Its independent ambient gluing is performed by replacing make_code below.
    old_make = globals()["make_code"]
    globals()["make_code"] = lambda p, q, g: pg.copy()
    try:
        pg_certificate = certify(
            {
                "rank": 13,
                "ball_dimension": 0,
                "p_L1": 13,
                "q_L3": 0,
                "b_L2": 0,
                "d_L4": 0,
                "possible_glue_dimensions": [(6, 0)],
            },
            6,
        )
    finally:
        globals()["make_code"] = old_make
    pg_certificate["key"] = "r13_13L1_projective_plane_code"
    print("PASS", pg_certificate["key"], "different code orbit (no zero coordinate)", flush=True)
    out = {
        "verified": True,
        "classification_scope": "Complete root types and possible root-free saturation dimensions at ranks11,12,13; not complete marked arithmetic orbit enumeration.",
        "all_possible_root_types": allowed,
        "excluded_parameter_types": excluded,
        "number_of_possible_root_types": len(allowed),
        "number_of_type_and_saturation_dimension_cases": len(results),
        "explicit_ambient_embeddings": results,
        "additional_projective_plane_13L1_embedding": pg_certificate,
        "projective_plane_points": points,
        "projective_plane_lines": lines.tolist(),
        "exclusion_argument": [
            "A complete root lattice outside every marked-normal enhancement is pL1+qL3+bL2+dL4, p>=4.",
            "The3-primary saturation is a ternary totally isotropic code C of dimension g with weights1 on L1 and2 on L3; completeness forces every nonzero weighted codeword weight>=6.",
            "The2-primary saturation is an F4-linear code of minimum weight>=4. With b<=4 this is zero unless b=4, in which case its dimension is<=1. All b=4 cases fail the3-primary corank bound.",
            "For E-corank k=14-r, residual3-length p+q-2g<=k and residualF4-length b<=k are necessary.",
            "The kernel of projection C->F3^q has dimension at least g-q and is a ternary length p code of minimum distance>=6. Griesmer gives p>=sum_i ceil(6/3^i).",
            "Exhausting these necessary conditions leaves exactly16root types and18saturation-dimension cases. Every case is realized above by an explicit anti-gluing into the Allcock lattice.",
        ],
        "normal_framing": "In every explicit construction, marked normal1..4 are the first four coordinate L1 factors, in that order, and their8real embedding columns are primitive.",
        "geometric_conclusion": "The normal-enhancement divisor misses strata in ball dimensions2,1,0 of every listed type. Add the closures of every marked arithmetic orbit of the7rank11root types (8type/saturation-dimension families); these closures also contain all listed rank12and13strata.",
        "closure_reduction": [
            {
                "rank12_type": "12L1",
                "rank11_subtype": "11L1",
                "operation": "delete one unmarked L1 factor",
            },
            {
                "rank12_type": "9L1+L3",
                "rank11_subtype": "8L1+L3",
                "operation": "delete one unmarked L1 factor",
            },
            {
                "rank12_type": "6L1+2L3",
                "rank11_subtype": "5L1+2L3",
                "operation": "delete one unmarked L1 factor",
            },
            {
                "rank12_type": "10L1+L2",
                "rank11_subtype": "9L1+L2",
                "operation": "delete one unmarked L1 factor",
            },
            {
                "rank12_type": "4L1+2L3+L2",
                "rank11_subtype": "4L1+L3+2L2",
                "operation": "replace one L3 by its primitive L2 root subspace",
            },
            {
                "rank13_type": "13L1",
                "rank11_subtype": "11L1",
                "operation": "delete two unmarked L1 factors",
            },
            {
                "rank13_type": "10L1+L3",
                "rank11_subtype": "8L1+L3",
                "operation": "delete two unmarked L1 factors",
            },
            {
                "rank13_type": "11L1+L2",
                "rank11_subtype": "9L1+L2",
                "operation": "delete two unmarked L1 factors",
            },
            {
                "rank13_type": "4L1+3L3",
                "rank11_subtype": "4L1+L3+2L2",
                "operation": "replace two L3factors by primitive L2 root subspaces",
            },
        ],
        "not_claimed": [
            "Classification of all marked code or arithmetic embedding orbits",
            "Global covering compatibility after the missing strata are added",
            "The desired2.B lower bound",
        ],
    }
    (HERE / "baby_4l1_low_skeleton_classification.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
    print(
        "PASS exhaustive16root types,18type/dimension cases,19actualambient certificates.",
        flush=True,
    )


if __name__ == "__main__":
    main()
