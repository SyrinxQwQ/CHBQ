#!/usr/bin/env python3
"""Exact long linking of a delta HL path relative to its short Fermat path."""

from pathlib import Path
import argparse, json
from fractions import Fraction
import numpy as np

P = Path(__file__).resolve().parent
Q = P.parent
DR = Q / "roots"
ap = argparse.ArgumentParser()
ap.add_argument("--delta", type=int, choices=range(5), required=True)
args = ap.parse_args()
delta = args.delta
stem = P / f"normal_geometry_delta{delta}_linking"
raw = np.load(Q / "chart/relative11_model.npz")
C = raw["integer_basis_coords"].astype(object)
f = json.load(open(P / "marked_kernel_fermat.json"))
ga = json.load(open(DR / "normal_geometry_common_gauge.json"))
S = np.ones((1, 1), dtype=object)
for _ in range(5):
    S = np.kron(S, np.array([[1, -1], [0, 1]], dtype=object))
B = (S + S.T)[:22, :22]
O = np.kron(np.eye(11, dtype=object), np.array([[0, -1], [1, -1]], dtype=object))
I = np.eye(22, dtype=object)
p = np.array(f["fermat_period_real_vector"], dtype=object)
den = int(ga["integer_common_denominator"])
eps = Fraction(1, den)
pg = np.array(ga["integer_basepoint_real"], dtype=object)
v = pg - den * p
roots = np.load(P / f"normal_center_delta{delta}_long_candidates_roots.npy", mmap_mode="r")


def h(x, y):
    b0 = x @ B @ y
    b1 = x @ B @ O @ y
    return np.array([b0 - b1, -b0 - 2 * b1], dtype=object)


def em(z, v):
    return z[0] * v + z[1] * (O @ v)


def bar(z):
    return np.array([z[0] - z[1], -z[1]], dtype=object)


T = []
for i in range(16):
    r, t = C[:, 2 * i], C[:, 2 * i + 1]
    g = (I - np.outer(t, t @ B)) @ (I - np.outer(r, r @ B))
    T.append(g @ g)


def vertices(base, closing):
    g = I.copy()
    vv = [base]
    mm = [I]
    for j in f["delta_words"][delta][::-1]:
        r = C[:, 2 * j - 2]
        foot = 3 * base - em(h(r, base), r)
        vv.append(g @ foot)
        # The foot is a linear operator in the base.
        F = 3 * I - np.outer(r, r @ B - r @ B @ O) - np.outer(O @ r, -r @ B - 2 * r @ B @ O)
        mm.append(g @ F)
        g = g @ T[j - 1]
        vv.append(g @ base)
        mm.append(g.copy())
    if closing:
        a = -bar(h(g @ base, base))
        vv.append(em(a, base))
    vv.append(base)
    return vv, mm, g


old, mm, G = vertices(p, False)
exact, _, _ = vertices(pg, True)
cert = json.load(open(P / f"normal_center_delta{delta}_long_candidates.json"))
cen = np.array(cert["center_T_real_integer"], dtype=object)
cn = -int(h(cen, cen)[0])
rad = Fraction(cert["sinh_radius_squared"])
for x in exact[:-2]:
    z = h(cen, x)
    nn = z[0] * z[0] - z[0] * z[1] + z[1] * z[1]
    assert (1 + rad) * cn * (-h(x, x)[0]) - nn > 0
V = np.column_stack(old)
PA = np.array(B @ V - B @ O @ V, dtype=np.int64)
PB = np.array(-B @ V - 2 * B @ O @ V, dtype=np.int64)
EX = np.column_stack(exact)
EA = B @ EX - B @ O @ EX
EB = -B @ EX - 2 * B @ O @ EX


def wind_one(points):
    assert np.array_equal(points[0], points[-1])
    wi = 0
    for (a, b), (c, d) in zip(points[:-1], points[1:]):
        if a == b == 0 or c == d == 0:
            return None
        cr = a * d - c * b
        dot = 2 * a * c - a * d - b * c + 2 * b * d
        if cr == 0 and dot < 0:
            return None
        if b <= 0 < d and cr > 0:
            wi += 1
        elif d <= 0 < b and cr < 0:
            wi -= 1
    return wi


oldD = wind_one(np.array([h(p, x) for x in old], dtype=object))
exactD = wind_one(np.array([h(p, x) for x in exact], dtype=object))
assert oldD is not None and exactD == oldD
# A uniform estimate proves that every old polygon avoiding the origin
# remains so under the whole chosen displacement. Nonzero determinants are
# integers; collinear same-ray edges have endpoints of Eisenstein norm>=1.
maxroot = np.max(np.abs(roots), axis=0).astype(object)
AA = max(
    sum(maxroot[i] * abs(int(a)) for i, a in enumerate(col)) for col in np.column_stack((PA, PB)).T
)
dirv = np.column_stack([M @ v for M in mm] + [v])
DA = B @ dirv - B @ O @ dirv
DB = -B @ dirv - 2 * B @ O @ dirv
DD = max(sum(maxroot[i] * abs(a) for i, a in enumerate(col)) for col in np.column_stack((DA, DB)).T)
pert = eps * DD
assert pert < Fraction(1, 100 * (int(AA) + 1)), (pert, AA)
assert Fraction(*ga["uniform_sinh_squared_distance_bound"]) < Fraction(1, 54)
assert 12 * (2 * eps * AA * DD + eps * eps * DD * DD) < Fraction(1, 2)
exceptional = []
nonzero = []
zero_count = 0
checked = 0
for start in range(0, len(roots), 20000):
    rr = np.asarray(roots[start : start + 20000])
    a = rr @ PA
    b = rr @ PB
    c = a[:, 1:]
    d = b[:, 1:]
    a0 = a[:, :-1]
    b0 = b[:, :-1]
    cross = a0 * d - c * b0
    dot = 2 * a0 * c - a0 * d - b0 * c + 2 * b0 * d
    bad = np.any((a == 0) & (b == 0), axis=1) | np.any((cross == 0) & (dot < 0), axis=1)
    wi = (
        np.sum((b0 <= 0) & (d > 0) & (cross > 0), axis=1)
        - np.sum((d <= 0) & (b0 > 0) & (cross < 0), axis=1)
        - oldD
    )
    for k in np.flatnonzero(bad):
        exceptional.append(start + int(k))
    for k in np.flatnonzero((wi != 0) & ~bad):
        nonzero.append({"index": start + int(k), "winding": int(wi[k])})
    zero_count += int(np.count_nonzero((wi == 0) & ~bad))
    checked += len(rr)
print(
    "candidate polygons",
    checked,
    "old exceptional",
    len(exceptional),
    "old regular nonzero",
    len(nonzero),
    flush=True,
)
np.savez_compressed(
    Path(str(stem) + "_checkpoint.npz"),
    exceptional=exceptional,
    regular_nonzero_indices=[x["index"] for x in nonzero],
    regular_nonzero_windings=[x["winding"] for x in nonzero],
    zero_count=zero_count,
)
bad = []
for position, k in enumerate(exceptional):
    r = np.array(roots[k], dtype=object)
    vals = np.stack((r @ EA, r @ EB), axis=1)
    wi = wind_one(vals)
    if wi is None:
        bad.append({"index": k, "root_T_real": roots[k].tolist()})
        continue
    wi -= exactD
    if wi:
        nonzero.append({"index": k, "winding": int(wi)})
    else:
        zero_count += 1
    if position % 1000 == 0:
        print("exact exceptional progress", position, "bad", len(bad), flush=True)
for x in nonzero:
    x["root_T_real"] = roots[x["index"]].tolist()
out = {
    "delta": delta,
    "verified": not bool(bad),
    "scope": f"The closed comparison of the actual16-letter delta{delta} HL path with the unique short geodesic to its arithmetic endpoint. This is not by itself the PGL48 or nonlocal68 relator.",
    "common_gauge_file": str(DR / "normal_geometry_common_gauge.json"),
    "candidate_certificate": f"normal_center_delta{delta}_long_candidates.json",
    "candidate_count": len(roots),
    "nonvanishing_denominator_winding": exactD,
    "old_regular_polygon_stability_bound": str(pert),
    "old_pairing_coefficient_bound": int(AA),
    "direction_pairing_coefficient_bound": str(DD),
    "exceptional_old_polygon_count": len(exceptional),
    "all_generic_polygons_regular": not bool(bad),
    "bad_polygons": bad,
    "zero_winding_count": zero_count,
    "nonzero_windings": nonzero,
}
stem.with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
print(
    "exact nonzero count",
    len(nonzero),
    "zero",
    zero_count,
    "bad",
    len(bad),
    "denominator",
    exactD,
    flush=True,
)
print(
    "winding distribution",
    {i: sum(x["winding"] == i for x in nonzero) for i in sorted({x["winding"] for x in nonzero})},
    flush=True,
)
