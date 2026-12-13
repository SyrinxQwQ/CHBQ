#!/usr/bin/env python3
"""Fermat mirror candidates for the 110 HL triangles and 55 orthogonal pairs."""

from pathlib import Path
from fractions import Fraction
import argparse, collections, itertools, json, math, subprocess, sys
import time
import numpy as np
import sympy as sp

D = Path(__file__).resolve().parent
Q = D.parent
sys.path.insert(0, str(Q / "root_orbits"))
import root_invariants as e

pa = argparse.ArgumentParser()
pa.add_argument("family", choices=("triangles", "orthopairs"))
args = pa.parse_args()
raw = np.load(Q / "chart/relative11_model.npz")
cr = raw["integer_basis_coords"]
roots = [
    [e.E(int(cr[2 * j, 2 * i]), int(cr[2 * j + 1, 2 * i])) for j in range(11)] for i in range(16)
]
s = np.array([[1, -1], [0, 1]], dtype=np.int64)
S = s
for _ in range(3):
    S = np.kron(S, s)
G = [[(2 + e.w) * int(S[i, j]) + (1 - e.w) * int(S[j, i]) for j in range(11)] for i in range(11)]


def h(x, y):
    return e.h(x, y, G)


p = [
    e.E(*z)
    for z in json.loads((Q / "relations/marked_kernel_fermat.json").read_text())[
        "fermat_period_E_vector"
    ]
]
assert h(p, p) == e.E(-9)


def add(x, y):
    return [xi + yi for xi, yi in zip(x, y)]


def sub(x, y):
    return [xi - yi for xi, yi in zip(x, y)]


def scale(c, x):
    return [c * z for z in x]


def enc(x):
    return [[[z.a.numerator, z.a.denominator], [z.b.numerator, z.b.denominator]] for z in x]


def enci(x):
    assert all(z.integral() for z in x)
    return [[int(z.a), int(z.b)] for z in x]


def nc(x):
    return np.array([complex(float(z.a)) + np.exp(2j * np.pi / 3) * float(z.b) for z in x])


def plane(z):
    return (2 * z.a - z.b, z.b)


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def contains_zero(v):
    if any(x == (0, 0) for x in v):
        return True
    nums = [cross(v[1], v[2]), cross(v[2], v[0]), cross(v[0], v[1])]
    den = sum(nums)
    if den:
        return all(n * den >= 0 for n in nums)
    return any(
        cross(v[i], v[j]) == 0 and dot(v[i], v[j]) <= 0
        for i, j in itertools.combinations(range(3), 2)
    )


def projection(u, rs, hi):
    pair = [h(r, u) for r in rs]
    coef = [sum((x * y for x, y in zip(row, pair)), e.ZERO) for row in hi]
    return [sum((coef[i] * rs[i][j] for i in range(len(rs))), e.ZERO) for j in range(11)]


def check_stored(rows, local, triangles, hn):
    """Cross-check the retained roots in the original Eisenstein coordinates."""
    basis = [scale(u, r) for r in rs for u in (e.ONE, e.w)]
    span = sp.Matrix([[int(a) for z in v for a in (z.a, z.b)] for v in basis])
    equations = sp.Matrix.hstack(*span.nullspace())
    equations *= sp.ilcm(*[a.q for a in equations])
    annihilator = np.array(equations.tolist(), dtype=object)
    assert span.rank() == 2 * len(rs)
    in_span = np.all((rows.astype(object) @ annihilator) == 0, axis=1)
    assert np.array_equal(np.flatnonzero(in_span), local)
    # Clear denominators in the vertex pairings once. Positive scales preserve cone membership.
    forms = []
    for v in vertices:
        pairs = [plane(h(x, v)) for x in eb]
        den = math.lcm(*(a.denominator for u in pairs for a in u))
        forms.append([[int(den * a) for a in u] for u in pairs])
    pairings = rows.astype(object) @ np.hstack([np.array(m, dtype=object) for m in forms])
    hits = [set(t["hits"]) for t in triangles]
    gram = np.array([[int(z) for z in row] for row in B.tolist()], dtype=object)
    for i, (row, values) in enumerate(zip(rows.astype(object), pairings)):
        assert 3 * (row @ gram @ row) == 2 * hn
        a, b, *feet_pairs = map(tuple, values.reshape(-1, 2))
        for foot, hit in zip(feet_pairs, hits, strict=True):
            assert contains_zero([a, foot, b]) == (i in hit)


def canonical_array(x):
    """One exact integral row per six-unit orbit; no Fraction hot loop."""
    a = x[:, 0::2]
    b = x[:, 1::2]
    first = np.argmax((a != 0) | (b != 0), axis=1)
    ix = np.arange(len(x))
    aa = a[ix, first]
    bb = b[ix, first]
    opts = [(aa, bb), (-bb, aa - bb), (bb - aa, -aa), (-aa, -bb), (bb, bb - aa), (aa - bb, aa)]
    best = np.zeros(len(x), dtype=np.int8)
    lo = aa.copy()
    hi = bb.copy()
    for j, (v, w) in enumerate(opts[1:], 1):
        mask = (v < lo) | ((v == lo) & (w < hi))
        best[mask] = j
        lo[mask] = v[mask]
        hi[mask] = w[mask]
    y = np.empty_like(x)
    for j in range(6):
        ix = np.flatnonzero(best == j)
        A = a[ix]
        B = b[ix]
        C, Dd = [(A, B), (-B, A - B), (B - A, -A), (-A, -B), (B, B - A), (A - B, A)][j]
        y[ix, 0::2] = C
        y[ix, 1::2] = Dd
    return np.unique(y, axis=0)


def integer_pairing(v):
    z = [h(b, v) for b in eb]
    den = sp.ilcm(*[sp.Rational(t).q for a in z for t in (a.a, a.b)])
    return np.array([[int(den * (2 * a.a - a.b)), int(den * a.b)] for a in z], dtype=np.int64)


def cone_zero_batch(v):
    """v has shape (number,3,2), exact oriented planar cones."""
    assert int(np.max(np.abs(v), initial=0)) ** 2 * 12 < 2**62
    cross = lambda a, b: a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    nums = np.stack(
        [cross(v[:, 1], v[:, 2]), cross(v[:, 2], v[:, 0]), cross(v[:, 0], v[:, 1])], axis=1
    )
    positive = np.all(nums >= 0, axis=1) & np.any(nums > 0, axis=1)
    negative = np.all(nums <= 0, axis=1) & np.any(nums < 0, axis=1)
    zeros = np.any(np.all(v == 0, axis=2), axis=1)
    collinear = np.all(nums == 0, axis=1)
    opposite = np.zeros(len(v), dtype=bool)
    for i, j in itertools.combinations(range(3), 2):
        opposite |= np.sum(v[:, i] * v[:, j], axis=1) <= 0
    return positive | negative | zeros | (collinear & opposite)


eb = [
    [e.E(int(i == j), 0) if k == 0 else e.E(0, int(i == j)) for i in range(11)]
    for j in range(11)
    for k in range(2)
]
B = sp.Matrix([[sp.Rational((2 * h(x, y).a - h(x, y).b) / 3) for y in eb] for x in eb])
assert all(z.q == 1 for z in B) and abs(B.det()) == 3
mapping = []
if args.family == "triangles":
    for i, j, k in itertools.combinations(range(16), 3):
        if all(h(roots[a], roots[b]).norm() == 3 for a, b in [(i, j), (i, k), (j, k)]):
            assert (i & j) == i and (j & k) == j
            aa = (j ^ i).bit_count()
            bb = (k ^ j).bit_count()
            mapping.append({"HL_labels": [i + 1, j + 1, k + 1], "type": [aa, bb]})
    assert len(mapping) == 110
    types = sorted(set(tuple(r["type"]) for r in mapping))
    assert types == [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (3, 1)]
else:
    for i, j in itertools.combinations(range(16), 2):
        if h(roots[i], roots[j]) == e.ZERO:
            aa = (i & ~j).bit_count()
            bb = (j & ~i).bit_count()
            aa, bb = sorted((aa, bb))
            assert aa and bb
            mapping.append({"HL_labels": [i + 1, j + 1], "type": [aa, bb]})
    assert len(mapping) == 55
    types = sorted(set(tuple(r["type"]) for r in mapping))
    assert types == [(1, 1), (1, 2), (1, 3), (2, 2)]
file = D / f"normal_center_hl_{args.family}.json"
expected = json.loads(file.read_bytes())
assert mapping == expected["type_mapping"]
out = {"type_mapping": mapping, "types": []}
for (aa, bb), reference in zip(types, expected["types"], strict=True):
    ids = (
        [0, (1 << aa) - 1, (1 << (aa + bb)) - 1]
        if args.family == "triangles"
        else [(1 << aa) - 1, ((1 << bb) - 1) << aa]
    )
    rs = [roots[i] for i in ids]
    hg = [[h(r, s) for s in rs] for r in rs]
    hi = e.inv(hg)
    q = sub(p, projection(p, rs, hi))
    qq = h(q, q)
    assert qq.b == 0 and qq.a < 0
    feet = [sub(p, scale(h(r, p) / 3, r)) for r in rs]
    vertices = [p, q] + feet
    for foot in feet:
        for v, w in [(p, foot), (foot, q), (p, q)]:
            assert h(v, w).b == 0 and h(v, w).a < 0
    pp = -h(p, p).a
    cv = nc(p) / math.sqrt(float(pp)) + nc(q) / math.sqrt(float(-qq.a))
    c = [
        e.E(
            int(round(1000 * (z.real + z.imag / math.sqrt(3)))),
            int(round(1000 * 2 * z.imag / math.sqrt(3))),
        )
        for z in cv
    ]
    cc = h(c, c)
    assert cc.b == 0 and cc.a < 0
    cn = -cc.a
    losses = [float(h(c, v).norm() / (cc.a * h(v, v).a) - 1) for v in vertices]
    radius = sp.Rational(math.floor(20 * max(losses)) + 1, 20)
    margins = [(1 + Fraction(radius)) * cc.a * h(v, v).a - h(c, v).norm() for v in vertices]
    assert min(margins) > 0
    A = sp.Matrix([[sp.Rational(getattr(h(c, v), field)) for v in eb] for field in ["a", "b"]])
    F = B + sp.Rational(4, 3 * cn) * (
        A.T * sp.Matrix([[1, sp.Rational(-1, 2)], [sp.Rational(-1, 2), 1]]) * A
    )
    assert F.det() == 3
    # Any unimodular reduction enumerates the same lattice. Reuse the given
    # integral basis and reconstruct its exact form and enumeration bounds.
    U = sp.Matrix(reference["LLL_rows"])
    assert all(u.is_Integer for u in U)
    assert abs(U.det()) == 1
    FR, BR = U * F * U.T, U * B * U.T
    L, DD = FR.LDLdecomposition(hermitian=False)
    upper = L.T
    assert upper.T * DD * upper == FR
    bound = 4 + 8 * radius
    finv = FR.inv()
    M = []
    for i in range(22):
        x = bound * finv[i, i]
        n = math.isqrt(int(sp.floor(x)))
        M.append(n + int(bool(n * n < x)))
    assert (
        sum(abs(BR[i, j]) * M[i] * M[j] for i, j in itertools.product(range(22), repeat=2)) < 2**62
    )
    du = [[format(float(upper[i, j]), ".17g") for j in range(22)] for i in range(22)]
    dd = [format(float(DD[i, i]), ".17g") for i in range(22)]
    error = sp.Rational(0)
    gamma = sp.Rational(1, 10**12)
    for i in range(22):
        level = sum(abs(upper[i, j]) * M[j] for j in range(i, 22))
        delta = sum(
            abs(upper[i, j] - sp.Rational(du[i][j])) * M[j] for j in range(i, 22)
        ) + gamma * (level + 1)
        errd = abs(DD[i, i] - sp.Rational(dd[i]))
        error += (
            errd * (level + delta) ** 2
            + DD[i, i] * (2 * level * delta + delta**2)
            + gamma * (DD[i, i] * (level + delta) ** 2 + 1)
        )
    assert error < sp.Rational(1, 10**7)
    stem = f"normal_center_hl_{args.family[:-1]}_{aa}_{bb}"
    path = D / (stem + "_ball.txt")
    path.write_text(
        " ".join(map(str, M))
        + "\n"
        + " ".join(dd)
        + "\n"
        + "\n".join(" ".join(r) for r in du)
        + "\n"
        + "\n".join(" ".join(map(str, r)) for r in BR.tolist())
        + "\n"
    )
    rec = {
        "type": [aa, bb],
        "HL_representative": [i + 1 for i in ids],
        "root_Gram": [
            [[[z.a.numerator, z.a.denominator], [z.b.numerator, z.b.denominator]] for z in row]
            for row in hg
        ],
        "joint_foot": enc(q),
        "joint_foot_norm": str(qq.a),
        "center_T": enci(c),
        "radius_bound": str(radius),
        "radius_margins": [str(z) for z in margins],
        "norm6_ellipsoid_bound": str(bound),
        "LLL_rows": [[int(z) for z in row] for row in U.tolist()],
        "LDL_upper": [[str(z) for z in row] for row in upper.tolist()],
        "LDL_diagonal": [str(DD[i, i]) for i in range(22)],
        "coordinate_bounds": list(map(int, M)),
        "roundoff_error_bound": str(error),
        "enumerations": [],
    }
    print(
        "TYPE",
        aa,
        bb,
        "labels",
        rec["HL_representative"],
        "qnorm",
        qq.a,
        "radius",
        radius,
        flush=True,
    )
    for hn in [3, 6]:
        bnd = sp.Rational(hn, 3) * (2 + 4 * radius)
        vp = D / (stem + f"_norm{hn}_vectors.txt")
        stats = subprocess.check_output(
            [
                str(D / "central_word_fan_enum"),
                str(path),
                str(vp),
                str(2 * hn // 3),
                format(float(bnd) + 1e-6, ".6f"),
            ],
            text=True,
        ).strip()
        print("  enumerated norm", hn, stats, flush=True)
        y = np.loadtxt(vp, dtype=np.int64).reshape(-1, 22)
        umax = int(np.max(np.abs(np.array(U, dtype=np.int64))))
        ymax = int(np.max(np.abs(y)))
        assert 22 * umax * ymax < 2**50
        x = y @ np.array(U, dtype=np.int64)
        del y
        assert int(np.max(np.abs(x))) ** 2 * sum(abs(int(t)) for t in B) < 2**62
        assert np.all(np.sum((x @ np.array(B, dtype=np.int64)) * x, axis=1) == 2 * hn // 3)
        x = canonical_array(x)
        assert len(x) * 6 == int(stats.split()[2])
        # Exact projection residual, with one common positive denominator.
        residual = []
        for v in eb:
            z = sub(v, projection(v, rs, hi))
            residual.append([t for a in z for t in (a.a, a.b)])
        den = sp.ilcm(*[sp.Rational(z).q for row in residual for z in row])
        res = np.array([[int(den * z) for z in row] for row in residual], dtype=np.int64)
        assert 22 * int(np.max(np.abs(x))) * int(np.max(np.abs(res))) < 2**62
        local = np.flatnonzero(~np.any(x @ res, axis=1)).tolist()
        vals = []
        for v in vertices:
            mat = integer_pairing(v)
            assert 22 * int(np.max(np.abs(x))) * int(np.max(np.abs(mat))) < 2**50
            vals.append(x @ mat)
        basezero = np.flatnonzero(~np.any(vals[0], axis=1)).tolist()
        qzero = np.flatnonzero(~np.any(vals[1], axis=1)).tolist()
        tris = []
        for ind, foot in enumerate(feet):
            hits = np.flatnonzero(
                cone_zero_batch(np.stack([vals[0], vals[ind + 2], vals[1]], axis=1))
            ).tolist()
            tris.append(
                {
                    "root_label": ids[ind] + 1,
                    "hits": hits,
                    "outside_local": sorted(set(hits) - set(local)),
                    "outside_local_and_base": sorted(set(hits) - set(local) - set(basezero)),
                    "foot_path_hits": np.flatnonzero(
                        cone_zero_batch(np.stack([vals[0], vals[ind + 2], vals[ind + 2]], axis=1))
                    ).tolist(),
                }
            )
        relevant = sorted(
            set(local)
            | set(basezero)
            | set(qzero)
            | set(itertools.chain.from_iterable(t["hits"] + t["foot_path_hits"] for t in tris))
        )
        remap = {j: i for i, j in enumerate(relevant)}
        for t in tris:
            for key in ["hits", "outside_local", "outside_local_and_base", "foot_path_hits"]:
                t[key] = [remap[j] for j in t[key]]
        check_stored(x[relevant], [remap[j] for j in local], tris, hn)
        rec["enumerations"].append(
            {
                "norm": hn,
                "statistics": list(map(int, stats.split())),
                "root_count": len(x),
                "stored_root_count": len(relevant),
                "stored_root_original_indices": relevant,
                "roots_T": x[relevant].reshape(-1, 11, 2).tolist(),
                "vector_file": vp.name,
                "local_root_indices": [remap[j] for j in local],
                "Fermat_base_zero_indices": [remap[j] for j in basezero],
                "joint_foot_zero_indices": [remap[j] for j in qzero],
                "triangles": tris,
            }
        )
        print(
            "  norm",
            hn,
            "roots",
            len(x),
            "stored",
            len(relevant),
            "local",
            len(local),
            "basezero",
            len(basezero),
            "qzero",
            len(qzero),
            "outside",
            [len(t["outside_local"]) for t in tris],
            flush=True,
        )
    out["types"].append(rec)
file.write_text(json.dumps(out, indent=2) + "\n")
print("Verified", len(mapping), args.family)
