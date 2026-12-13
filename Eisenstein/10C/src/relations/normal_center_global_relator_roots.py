#!/usr/bin/env python3
"""Complete T-norm6 candidates for delta-word correction loops.

The optimized centers are choices only. All containment and ellipsoid
roundoff bounds are certified rationally before lattice enumeration.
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
a = argparse.ArgumentParser()
a.add_argument("--delta", type=int, default=0)
a.add_argument("--reuse", action="store_true")
a.add_argument("--prepare-only", action="store_true")
a = a.parse_args()
raw = np.load(Q / "chart/relative11_model.npz")
C = raw["integer_basis_coords"].astype(object)
S = np.ones((1, 1), dtype=object)
for _ in range(5):
    S = np.kron(S, np.array([[1, -1], [0, 1]], dtype=object))
B = sp.Matrix(((S + S.T)[:22, :22]).tolist())
BN = np.array(B.tolist(), dtype=object)
O = np.kron(np.eye(11, dtype=object), np.array([[0, -1], [1, -1]], dtype=object))
I = np.eye(22, dtype=object)
f = json.load(open(P / "marked_kernel_fermat.json"))
gau = json.load(open(DR / "normal_center_common_gauge.json"))
p = np.array(f["fermat_period_real_vector"], dtype=object)
pe = np.array(
    [Fraction(*y) for x in gau["displaced_E_coordinates_Qomega"] for y in x], dtype=object
)
omega = np.exp(2j * np.pi / 3)


def hc(x, y):
    b0 = x @ BN @ y
    b1 = x @ BN @ O @ y
    return np.array([b0 - b1, -b0 - 2 * b1], dtype=object)


def norm(z):
    return z[0] * z[0] - z[0] * z[1] + z[1] * z[1]


def em(z, v):
    return z[0] * v + z[1] * (O @ v)


def comp(v):
    return np.array(v[::2], dtype=float) + omega * np.array(v[1::2], dtype=float)


T = []
for i in range(16):
    r, t = C[:, 2 * i], C[:, 2 * i + 1]
    g = (I - np.outer(t, t @ BN)) @ (I - np.outer(r, r @ BN))
    T.append(g @ g)


def vertices(w, base):
    g = I.copy()
    out = [base]
    for j in w[::-1]:
        r = C[:, 2 * (abs(j) - 1)]
        foot = 3 * base - em(hc(r, base), r)
        out.append(g @ foot)
        g = g @ (T[j - 1] if j > 0 else T[-j - 1] @ T[-j - 1])
        out.append(g @ base)
    return out, g


vv0, G = vertices(f["delta_words"][a.delta], p)
vv, _ = vertices(f["delta_words"][a.delta], pe)
H = np.array([[comp(hc(I[:, 2 * i], I[:, 2 * j]))[0] for j in range(11)] for i in range(11)])
pc = comp(p) / 3
E = null_space((pc.conj() @ H)[None, :])
vvE = E.conj().T @ H @ E
vals, EV = np.linalg.eigh(vvE)
E = E @ EV @ np.diag(1 / np.sqrt(vals))
w = np.column_stack([comp(v) for v in vv0])
den = -(pc.conj() @ H @ w)
w = (E.conj().T @ H @ (w / den)).T
vnorm = 1 - np.sum(abs(w) ** 2, axis=1)


def dist(x):
    z = x[:10] + 1j * x[10:20]
    return abs(1 - w.conj() @ z) ** 2 / ((1 - np.vdot(z, z).real) * vnorm) - 1


z = np.mean(w, axis=0)
x = np.r_[z.real, z.imag, 3.0]
res = minimize(
    lambda x: x[20],
    x,
    method="SLSQP",
    constraints=[
        {"type": "ineq", "fun": lambda x: x[20] - dist(x)},
        {"type": "ineq", "fun": lambda x: 0.98 - np.sum(x[:20] ** 2)},
    ],
    options={"ftol": 1e-12, "maxiter": 1000},
)
z = res.x[:10] + 1j * res.x[10:20]
cc = pc + E @ z
c = (
    np.rint(1000000 * np.column_stack((cc.real + cc.imag / np.sqrt(3), 2 * cc.imag / np.sqrt(3))))
    .astype(np.int64)
    .flatten()
    .astype(object)
)
nc = -int(hc(c, c)[0])
assert nc > 0 and hc(c, c)[1] == 0
maxrad = max(Fraction(norm(hc(c, v)), nc * (-hc(v, v)[0])) - 1 for v in vv)
rad = Fraction(math.floor(maxrad * 32) + 1, 32)
# Strict vertex margin implies all geodesic segments and sufficiently small
# true meridian detours lie inside this ball. Its geodesic closing segment does too.
margins = [(1 + rad) * nc * (-hc(v, v)[0]) - norm(hc(c, v)) for v in vv]
assert min(margins) > 0
bound = 4 + 8 * rad
Ac = sp.Matrix([hc(c, I[:, i]).tolist() for i in range(22)]).T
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
L, DD = FR.LDLdecomposition(hermitian=False)
upper = L.T
assert upper.T * DD * upper == FR and all(DD[i, i] > 0 for i in range(22))
Fi = FR.inv()
M = []
for i in range(22):
    val = sp.Rational(bound.numerator, bound.denominator) * Fi[i, i]
    n = math.isqrt(int(sp.floor(val)))
    M.append(n if n * n == val else n + 1)
assert sum(abs(BR[i, j]) * M[i] * M[j] for i in range(22) for j in range(22)) < 2**62
u = [[format(float(upper[i, j]), ".17g") for j in range(22)] for i in range(22)]
dd = [format(float(DD[i, i]), ".17g") for i in range(22)]
err = sp.Rational(0)
gamma = sp.Rational(1, 10**12)
for i in range(22):
    level = sum(abs(upper[i, j]) * M[j] for j in range(i, 22))
    de = sum(abs(upper[i, j] - sp.Rational(u[i][j])) * M[j] for j in range(i, 22)) + gamma * (
        level + 1
    )
    err += (
        abs(DD[i, i] - sp.Rational(dd[i])) * (level + de) ** 2
        + DD[i, i] * (2 * level * de + de**2)
        + gamma * (DD[i, i] * (level + de) ** 2 + 1)
    )
assert err < sp.Rational(1, 10**7)
stem = P / f"normal_center_delta{a.delta}_long_candidates"
infile = stem.with_suffix(".txt")
vecfile = Path(str(stem) + "_vectors.txt")
infile.write_text(
    " ".join(map(str, M))
    + "\n"
    + " ".join(dd)
    + "\n"
    + "\n".join(" ".join(r) for r in u)
    + "\n"
    + "\n".join(" ".join(map(str, r)) for r in BR.tolist())
    + "\n"
)
out = {
    "delta": a.delta,
    "source_word": f["delta_words"][a.delta],
    "source_word_executed_in_reverse": True,
    "positive_deck_is_raw_inverse": True,
    "common_gauge_file": str(DR / "normal_center_common_gauge.json"),
    "center_T_real_integer": list(map(int, c)),
    "center_h_norm": -nc,
    "sinh_radius_squared": str(rad),
    "max_vertex_sinh_squared": str(maxrad),
    "strict_vertex_margin_minimum": str(min(margins)),
    "norm6_ellipsoid_bound": str(bound),
    "LLL_rows": [[int(x) for x in row] for row in U.tolist()],
    "LDL_upper": [[str(x) for x in row] for row in upper.tolist()],
    "LDL_diagonal": [str(DD[i, i]) for i in range(22)],
    "coordinate_bounds": M,
    "roundoff_error_bound": str(err),
    "scope": "Complete candidates for the actual16-meridian delta path closed by the short geodesic from its endpoint to its start. This script does not yet evaluate linking numbers.",
}
print("delta", a.delta, "radius", rad, "norm6 bound", bound, "exact margin positive", flush=True)
stem.with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
if a.prepare_only:
    raise SystemExit
statfile = Path(str(stem) + "_enum.txt")
if a.reuse:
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
print("stats", stat, flush=True)
Ut = np.array(U.T, dtype=np.int64)
chunks = []
total = 0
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
        pair = rr.reshape(-1, 11, 2)
        first = np.argmax(np.any(pair != 0, axis=2), axis=1)
        ab = pair[np.arange(len(rr)), first]
        aa, bb = ab[:, 0], ab[:, 1]
        keep = np.ones(len(rr), dtype=bool)
        for cc, dd0 in [(-bb, aa - bb), (bb - aa, -aa), (-aa, -bb), (bb, bb - aa), (aa - bb, aa)]:
            keep &= (aa < cc) | ((aa == cc) & (bb <= dd0))
        rr = rr[keep]
        assert np.all(np.sum((rr @ np.array(B.tolist(), dtype=np.int64)) * rr, axis=1) == 4)
        chunks.append(rr)
        total += len(zz)
roots = np.concatenate(chunks)
assert len(roots) * 6 == int(stat.split()[2]) and total == int(stat.split()[2])
out["enumeration_stats"] = list(map(int, stat.split()))
out["candidate_count"] = len(roots)
np.save(Path(str(stem) + "_roots.npy"), roots)
stem.with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
print("complete mirror lines", len(roots), flush=True)
