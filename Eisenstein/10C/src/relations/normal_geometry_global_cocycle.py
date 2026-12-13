#!/usr/bin/env python3
"""Actual long linking of a complete global source relator.

Replace each 16-letter delta by its unique short geodesic, add the
already certified delta-error loops after their exact prefix transports,
and enumerate all long mirrors meeting the remaining small polygon.
No short delta is assumed to be the canonical lift of an odd inertia.
"""

from pathlib import Path
from fractions import Fraction
import argparse, json, math, subprocess
import numpy as np
import sympy as sp
from scipy.linalg import null_space
from scipy.optimize import minimize

P = Path(__file__).resolve().parent
Q = P.parent
DR = Q / "roots"
ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--reuse", action="store_true")
ap.add_argument("--prepare-only", action="store_true")
args = ap.parse_args()
name = args.name
stem = P / f"normal_geometry_{name}_cocycle"
f = json.load(open(P / "marked_kernel_fermat.json"))
ga = json.load(open(DR / "normal_geometry_common_gauge.json"))
raw = np.load(Q / "chart/relative11_model.npz")
C = raw["integer_basis_coords"].astype(object)
S = np.ones((1, 1), dtype=object)
for _ in range(5):
    S = np.kron(S, np.array([[1, -1], [0, 1]], dtype=object))
BN = (S + S.T)[:22, :22]
B = sp.Matrix(BN.tolist())
O = np.kron(np.eye(11, dtype=object), np.array([[0, -1], [1, -1]], dtype=object))
I = np.eye(22, dtype=object)
p = np.array(f["fermat_period_real_vector"], dtype=object)
pg = np.array(ga["integer_basepoint_real"], dtype=object)
den = int(ga["integer_common_denominator"])
omega = np.exp(2j * np.pi / 3)


def h(x, y):
    b0 = x @ BN @ y
    b1 = x @ BN @ O @ y
    return np.array([b0 - b1, -b0 - 2 * b1], dtype=object)


def en(z):
    return z[0] * z[0] - z[0] * z[1] + z[1] * z[1]


def em(z, x):
    return z[0] * x + z[1] * (O @ x)


def eb(z):
    return np.array([z[0] - z[1], -z[1]], dtype=object)


def ep(x, y):
    return np.array(
        [x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0] - x[1] * y[1]], dtype=object
    )


def comp(x):
    return np.array(x[::2], dtype=float) + omega * np.array(x[1::2], dtype=float)


def canon(x):
    x = np.asarray(x, dtype=object)
    first = next(i for i in range(11) if x[2 * i] != 0 or x[2 * i + 1] != 0)
    y = O @ x
    z = O @ y
    return min(
        (tuple(map(int, v)) for v in (x, y, z, -x, -y, -z)),
        key=lambda v: (v[2 * first], v[2 * first + 1]),
    )


T = []
R = []
for j in range(16):
    r, t = C[:, 2 * j], C[:, 2 * j + 1]
    g = (I - np.outer(t, t @ BN)) @ (I - np.outer(r, r @ BN))
    T.append(g)
    R.append(g @ g)
D = []
for w in f["delta_words"]:
    g = I.copy()
    for j in w[::-1]:
        g = g @ R[j - 1]
    d = O @ g
    assert np.array_equal(d @ p, p) and np.array_equal(d @ d @ d, I)
    D.append(d)
if name == "PGL48":
    tokens = [("d", 0, 1)] * 3
elif name == "projective80":
    tokens = [("d", i, 1) for i in range(5)]
elif name.startswith("nonlocal_"):
    i = int(name.split("_")[1]) - 1
    assert 0 <= i < 16
    tokens = [
        ("n", i, -1),
        ("d", 0, 1),
        ("n", i, -1),
        ("d", 0, 1),
        ("n", i, 1),
        ("d", 0, -1),
        ("n", i, 1),
        ("d", 0, -1),
    ]
else:
    raise ValueError(name)
execution = tokens[::-1]
errors = {}
for _, i, _ in (t for t in execution if t[0] == "d"):
    if i not in errors:
        data = json.load(open(P / f"normal_geometry_delta{i}_linking.json"))
        assert data["verified"]
        errors[i] = data["nonzero_windings"]

# Every short-delta endpoint is phase-aligned to its start. Its positive
# scalar leading term is L0, since the normalized D_i fixes p_F exactly.
L0 = int(-h(p, p)[0]) * den * den
g = I.copy()
phase = np.array([1, 0], dtype=object)
phase_den = 1
old = [p]
exact = [pg]
scaled_exact = [np.array([Fraction(x, den) for x in pg], dtype=object)]
geometric = [pg]
delta_sum = {}
transports = []


def append(raw_point, old_point):
    x = em(phase, raw_point)
    old.append(old_point)
    exact.append(x)
    geometric.append(raw_point)
    scaled_exact.append(np.array([Fraction(v, phase_den * den) for v in x], dtype=object))


for typ, i, sgn in execution:
    if typ == "n":
        r = C[:, 2 * i]
        fp = 3 * p - em(h(r, p), r)
        fq = 3 * pg - em(h(r, pg), r)
        append(g @ fq, g @ fp)
        g = g @ (R[i] if sgn == 1 else T[i])
        append(g @ pg, g @ p)
    else:
        d = D[i] if sgn == 1 else D[i] @ D[i]
        carrier = g if sgn == 1 else g @ d
        for item in errors[i]:
            key = canon(carrier @ np.array(item["root_T_real"], dtype=object))
            delta_sum[key] = delta_sum.get(key, 0) + sgn * item["winding"]
        transports.append(
            {"delta": i, "sign": sgn, "carrier_T_real": np.array(carrier, dtype=int).tolist()}
        )
        a = -eb(h(pg, d @ pg))
        phase = ep(phase, a)
        phase_den *= L0
        g = g @ d
        append(g @ pg, g @ p)
assert np.array_equal(g, I), (name, g.tolist())
old.append(p)
exact.append(pg)
scaled_exact.append(np.array([Fraction(x, den) for x in pg], dtype=object))

# A rational center, strict rational radius, and a complete underlying
# 22-dimensional lattice enumeration cover the short polygon.
H = np.array([[comp(h(I[:, 2 * i], I[:, 2 * j]))[0] for j in range(11)] for i in range(11)])
if name in ("PGL48", "projective80"):
    center = p.copy()
    rad = Fraction(1, 64)
else:
    pc = comp(p) / 3
    E = null_space((pc.conj() @ H)[None, :])
    ee = E.conj().T @ H @ E
    val, ev = np.linalg.eigh(ee)
    E = E @ ev @ np.diag(1 / np.sqrt(val))
    vv = np.column_stack([comp(x) for x in old])
    ww = (E.conj().T @ H @ (vv / (-(pc.conj() @ H @ vv)))).T
    wn = 1 - np.sum(abs(ww) ** 2, axis=1)

    def dst(x):
        z = x[:10] + 1j * x[10:20]
        return abs(1 - ww.conj() @ z) ** 2 / ((1 - np.vdot(z, z).real) * wn) - 1

    z = np.mean(ww, axis=0)
    xx = np.r_[z.real, z.imag, 1.0]
    res = minimize(
        lambda x: x[20],
        xx,
        method="SLSQP",
        constraints=[
            {"type": "ineq", "fun": lambda x: x[20] - dst(x)},
            {"type": "ineq", "fun": lambda x: 0.98 - np.sum(x[:20] ** 2)},
        ],
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    z = res.x[:10] + 1j * res.x[10:20]
    cc = pc + E @ z
    center = (
        np.rint(
            1000000 * np.column_stack((cc.real + cc.imag / np.sqrt(3), 2 * cc.imag / np.sqrt(3)))
        )
        .astype(np.int64)
        .flatten()
        .astype(object)
    )
    nc0 = -int(h(center, center)[0])
    mr = max(Fraction(en(h(center, x)), nc0 * (-h(x, x)[0])) - 1 for x in geometric)
    rad = Fraction(math.floor(mr * 64) + 1, 64)
nc = -int(h(center, center)[0])
assert nc > 0
margins = [(1 + rad) * nc * (-h(x, x)[0]) - en(h(center, x)) for x in geometric]
assert min(margins) > 0
bound = 4 + 8 * rad
Ac = sp.Matrix([h(center, I[:, i]).tolist() for i in range(22)]).T
F = (
    B
    + sp.Rational(4, 3 * nc)
    * Ac.T
    * sp.Matrix([[1, sp.Rational(-1, 2)], [sp.Rational(-1, 2), 1]])
    * Ac
)
assert F.det() == 3
ch = np.linalg.cholesky(np.array(F, dtype=float))
_, U = sp.Matrix(np.rint(1000000 * ch).astype(np.int64).tolist()).lll_transform(
    delta=sp.Rational(3, 4)
)
assert abs(U.det()) == 1
FR, BR = U * F * U.T, U * B * U.T
ld, DD = FR.LDLdecomposition(hermitian=False)
upper = ld.T
assert upper.T * DD * upper == FR and all(DD[i, i] > 0 for i in range(22))
FI = FR.inv()
M = []
for i in range(22):
    t = sp.Rational(bound.numerator, bound.denominator) * FI[i, i]
    n = math.isqrt(int(sp.floor(t)))
    M.append(n if n * n == t else n + 1)
assert sum(abs(BR[i, j]) * M[i] * M[j] for i in range(22) for j in range(22)) < 2**62
us = [[format(float(upper[i, j]), ".17g") for j in range(22)] for i in range(22)]
ds = [format(float(DD[i, i]), ".17g") for i in range(22)]
error = sp.Rational(0)
gamma = sp.Rational(1, 10**12)
for i in range(22):
    level = sum(abs(upper[i, j]) * M[j] for j in range(i, 22))
    de = sum(abs(upper[i, j] - sp.Rational(us[i][j])) * M[j] for j in range(i, 22)) + gamma * (
        level + 1
    )
    error += (
        abs(DD[i, i] - sp.Rational(ds[i])) * (level + de) ** 2
        + DD[i, i] * (2 * level * de + de**2)
        + gamma * (DD[i, i] * (level + de) ** 2 + 1)
    )
assert error < sp.Rational(1, 10**7)
infile = Path(str(stem) + "_ball.txt")
vecfile = Path(str(stem) + "_vectors.txt")
statfile = Path(str(stem) + "_enum.txt")
infile.write_text(
    " ".join(map(str, M))
    + "\n"
    + " ".join(ds)
    + "\n"
    + "\n".join(" ".join(r) for r in us)
    + "\n"
    + "\n".join(" ".join(map(str, r)) for r in BR.tolist())
    + "\n"
)
certificate = {
    "name": name,
    "source_tokens": tokens,
    "source_execution_reversed": True,
    "center_T_real": list(map(int, center)),
    "radius_sinh_squared": str(rad),
    "norm6_ellipsoid_bound": str(bound),
    "vertex_margin_minimum": str(min(margins)),
    "LLL_rows": U.tolist(),
    "LDL_upper": [[str(x) for x in row] for row in upper.tolist()],
    "LDL_diagonal": [str(DD[i, i]) for i in range(22)],
    "coordinate_bounds": M,
    "roundoff_bound": str(error),
    "delta_transports": transports,
}
certificate["LLL_rows"] = [[int(x) for x in row] for row in certificate["LLL_rows"]]
Path(str(stem) + "_prepare.json").write_text(json.dumps(certificate, indent=2) + "\n")
print(
    name,
    "short radius",
    rad,
    "norm6 bound",
    bound,
    "delta-error nonzero roots",
    sum(v != 0 for v in delta_sum.values()),
    flush=True,
)
if args.prepare_only:
    raise SystemExit
if args.reuse:
    stat = statfile.read_text().strip()
else:
    stat = subprocess.check_output(
        [
            str(DR / "central_word_fan_enum"),
            str(infile),
            str(vecfile),
            "4",
            format(float(bound) + 1e-6, ".6f"),
        ],
        text=True,
    ).strip()
    statfile.write_text(stat + "\n")
Ut = np.array(U.T, dtype=np.int64)
chunks = []
count = 0
with vecfile.open() as stream:
    while True:
        lines = []
        for _ in range(100000):
            line = stream.readline()
            if not line:
                break
            lines.append(line)
        if not lines:
            break
        zz = np.fromstring(" ".join(lines), sep=" ", dtype=np.int64).reshape(-1, 22)
        rr = zz @ Ut.T
        ab = rr.reshape(-1, 11, 2)
        first = np.argmax(np.any(ab != 0, axis=2), axis=1)
        ab = ab[np.arange(len(rr)), first]
        aa, bb = ab[:, 0], ab[:, 1]
        keep = np.ones(len(rr), dtype=bool)
        for cc, dd0 in [(-bb, aa - bb), (bb - aa, -aa), (-aa, -bb), (bb, bb - aa), (aa - bb, aa)]:
            keep &= (aa < cc) | ((aa == cc) & (bb <= dd0))
        rr = rr[keep]
        assert np.all(np.sum((rr @ np.array(BN, dtype=np.int64)) * rr, axis=1) == 4)
        chunks.append(rr)
        count += len(zz)
roots = np.concatenate(chunks)
assert len(roots) * 6 == count == int(stat.split()[2])
np.save(Path(str(stem) + "_roots.npy"), roots)
print("enumeration", stat, "candidate lines", len(roots), flush=True)


def wind(points):
    assert np.array_equal(points[0], points[-1])
    n = 0
    for (a, b), (c, d) in zip(points[:-1], points[1:]):
        if a == b == 0 or c == d == 0:
            return None
        cross = a * d - c * b
        dot = 2 * a * c - a * d - b * c + 2 * b * d
        if cross == 0 and dot < 0:
            return None
        if b <= 0 < d and cross > 0:
            n += 1
        elif d <= 0 < b and cross < 0:
            n -= 1
    return n


V = np.column_stack(old)
PA = np.array(BN @ V - BN @ O @ V, dtype=np.int64)
PB = np.array(-BN @ V - 2 * BN @ O @ V, dtype=np.int64)
EX = np.column_stack(exact)
EA = BN @ EX - BN @ O @ EX
EB = -BN @ EX - 2 * BN @ O @ EX
oldD = wind(np.array([h(p, x) for x in old], dtype=object))
exactD = wind(np.array([h(p, x) for x in exact], dtype=object))
assert oldD is not None and exactD == oldD
maxroot = np.max(np.abs(roots), axis=0).astype(object)
AA = max(
    sum(maxroot[i] * abs(int(a)) for i, a in enumerate(col)) for col in np.column_stack((PA, PB)).T
)
DV = np.column_stack([x - y for x, y in zip(scaled_exact, old)])
DA = BN @ DV - BN @ O @ DV
DB = -BN @ DV - 2 * BN @ O @ DV
DDiff = max(
    sum(maxroot[i] * abs(x) for i, x in enumerate(col)) for col in np.column_stack((DA, DB)).T
)
assert 12 * (2 * AA * DDiff + DDiff * DDiff) < Fraction(1, 2)
assert DDiff < Fraction(1, 100 * (int(AA) + 1))
assert 16 * (int(AA) + 1) ** 2 < 2**62
exceptional = []
short = {}
zero = 0
for start in range(0, len(roots), 20000):
    rr = roots[start : start + 20000]
    a = rr @ PA
    b = rr @ PB
    c = a[:, 1:]
    d = b[:, 1:]
    a0 = a[:, :-1]
    b0 = b[:, :-1]
    cr = a0 * d - c * b0
    dot = 2 * a0 * c - a0 * d - b0 * c + 2 * b0 * d
    bad = np.any((a == 0) & (b == 0), axis=1) | np.any((cr == 0) & (dot < 0), axis=1)
    wi = (
        np.sum((b0 <= 0) & (d > 0) & (cr > 0), axis=1)
        - np.sum((d <= 0) & (b0 > 0) & (cr < 0), axis=1)
        - oldD
    )
    exceptional.extend(start + int(k) for k in np.flatnonzero(bad))
    for k in np.flatnonzero((wi != 0) & ~bad):
        short[tuple(map(int, rr[k]))] = int(wi[k])
    zero += int(np.count_nonzero((wi == 0) & ~bad))
print("short old-exceptional", len(exceptional), "regular nonzero", len(short), flush=True)
bad = []
for pos, k in enumerate(exceptional):
    r = roots[k].astype(object)
    vals = np.stack((r @ EA, r @ EB), axis=1)
    wi = wind(vals)
    if wi is None:
        bad.append({"index": k, "root_T_real": roots[k].tolist()})
        continue
    wi -= exactD
    if wi:
        short[tuple(map(int, r))] = int(wi)
    else:
        zero += 1
    if pos % 1000 == 0:
        print("short exact", pos, "bad", len(bad), flush=True)
total = delta_sum.copy()
for k, v in short.items():
    total[k] = total.get(k, 0) + v
total = {k: v for k, v in total.items() if v}
certificate.update(
    {
        "verified": not bool(bad),
        "enumeration_stats": list(map(int, stat.split())),
        "candidate_count": len(roots),
        "short_denominator_winding": exactD,
        "short_regular_stability_bound": str(DDiff),
        "old_pairing_bound": int(AA),
        "short_exceptional_count": len(exceptional),
        "short_bad_polygons": bad,
        "short_zero_count": zero,
        "short_nonzero_windings": [
            {"root_T_real": list(k), "winding": v} for k, v in sorted(short.items())
        ],
        "nonzero_windings": [
            {"root_T_real": list(k), "winding": v} for k, v in sorted(total.items())
        ],
    }
)
stem.with_suffix(".json").write_text(json.dumps(certificate, indent=2) + "\n")
print(
    "FINAL",
    name,
    "short nonzero",
    len(short),
    "total nonzero",
    len(total),
    "bad",
    len(bad),
    flush=True,
)
if bad:
    raise SystemExit(2)

# The six marked sheets of each T-long mirror, with the fixed normal frame.
states = raw["states"].astype(int)
lookup = {tuple(v): i for i, v in enumerate(states)}
zeta = np.array(
    json.load(open(DR / "normal_center_common_gauge.json"))["radical_generator_mod_theta"],
    dtype=int,
)
table = np.zeros(len(states), dtype=np.uint8)
inactive = 0
for k, value in total.items():
    if value % 2 == 0:
        continue
    r = np.array(k, dtype=np.int64)
    u = (r[::2] + r[1::2]) % 3
    if any(np.array_equal(u, t * zeta % 3) for t in range(3)):
        inactive += 1
        continue
    for sign in (1, 2):
        for shift, bit in ((0, 3), (1, 2), (2, 1)):
            alpha = tuple((sign * u + shift * zeta) % 3)
            table[lookup[alpha]] ^= bit
np.save(Path(str(stem) + "_table.npy"), table)
certificate["normal_table_distribution"] = {
    str(i): int(np.count_nonzero(table == i)) for i in range(4)
}
certificate["radical_only_inactive_odd_mirrors"] = inactive
stem.with_suffix(".json").write_text(json.dumps(certificate, indent=2) + "\n")
print(
    "marked table distribution",
    certificate["normal_table_distribution"],
    "inactive",
    inactive,
    flush=True,
)
