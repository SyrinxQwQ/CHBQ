#!/usr/bin/env python3
"""Exact calibration of relative-mark radical shifts against old ambient normals."""

from pathlib import Path
from fractions import Fraction
import itertools, json, sys, numpy as np

D = Path(__file__).resolve().parent
Q = D.parent
P = Q / "chart/seed12_matching"
sys.path.insert(0, str(Q / "root_orbits"))
import root_invariants as e

raw = np.load(Q / "chart/relative11_model.npz")
cr = raw["integer_basis_coords"]
rr = [[e.E(int(cr[2 * j, 2 * i]), int(cr[2 * j + 1, 2 * i])) for j in range(11)] for i in range(16)]
data = json.loads((P / "fermat_sign_reduced.json").read_text())
ids = [i - 1 for i in data["selected_12_HL_labels"]]
ss = [[e.E(*z) for z in r] for r in data["selected_12_roots_in_standard_N"]]


def columns(vs):
    return [list(z) for z in zip(*vs)]


def mv(a, v):
    return [sum((x * y for x, y in zip(row, v)), e.ZERO) for row in a]


def mm(a, b):
    return columns([mv(a, v) for v in columns(b)])


def dec(z):
    return e.E(Fraction(*z[0]), Fraction(*z[1]))


def enc(z):
    return [[z.a.numerator, z.a.denominator], [z.b.numerator, z.b.denominator]]


for inds in itertools.combinations(range(12), 11):
    try:
        ri = e.inv(columns([rr[ids[i]] for i in inds]))
    except (StopIteration, ZeroDivisionError):
        continue
    F = mm(columns([ss[i] for i in inds]), ri)
    break
else:
    raise RuntimeError("rank<11")
assert all(mv(F, rr[i]) == v for i, v in zip(ids, ss))
p = [
    e.E(*z)
    for z in json.loads((Q / "relations/marked_kernel_fermat.json").read_text())[
        "fermat_period_E_vector"
    ]
]
assert mv(F, p) == [dec(z) for z in data["Fermat_in_standard_Qomega"]]
s = np.array([[1, -1], [0, 1]], dtype=np.int64)
S = s
for _ in range(3):
    S = np.kron(S, s)
GT = [[(2 + e.w) * int(S[i, j]) + (1 - e.w) * int(S[j, i]) for j in range(11)] for i in range(11)]
cols = columns(F)
assert [[e.h(x, y, e.G) for y in cols] for x in cols] == GT
Finv = e.inv(F)
alpha = raw["states"][27050].astype(np.int64)
zeta = np.array([0, 0, 0, 0, 0, 1, 2, 0, 0, 2, 1])
assert not np.any(zeta @ raw["form"] % 3)
records = []
axis = {}
for i in range(3):
    B = [e.ZERO] * 11
    B[3 * i] = e.E(2)
    B[3 * i + 1] = -e.th
    B[3 * i + 2] = e.E(-1)
    assert e.h(B, B, e.G) == e.E(6)
    u = mv(Finv, B)
    assert all(z.integral() for z in u)
    ub = np.array([e.modtheta(z) for z in u])
    matches = [
        (s, c) for s in [1, 2] for c in range(3) if np.array_equal(ub, (s * alpha + c * zeta) % 3)
    ]
    assert len(matches) == 1
    sg, c = matches[0]
    t = c * sg % 3
    assert t not in axis
    axis[t] = i + 1
    records.append(
        {
            "old_normal_axis": i + 1,
            "B_N": [[int(z.a), int(z.b)] for z in B],
            "B_T": [[int(z.a), int(z.b)] for z in u],
            "B_T_modtheta": ub.tolist(),
            "alpha_coefficient": sg,
            "radical_coefficient": c,
            "radical_to_alpha_ratio": t,
        }
    )
out = {
    "scope": "Exact isometry obtained directly from the12 final labelled roots and Fermat point, including every arithmetic reduction. No homotopy claim is used.",
    "independent_HL_columns": [ids[i] + 1 for i in inds],
    "T_to_final_N_Qomega": [[enc(z) for z in row] for row in F],
    "base_raw_mark": 27050,
    "base_alpha": alpha.tolist(),
    "radical_zeta": zeta.tolist(),
    "normal_axis_by_c_over_s": axis,
    "records": records,
}
(D / "normal_center_axis_calibration.json").write_text(json.dumps(out, indent=2) + "\n")
print("PASS exact12-root+Fermat isometry and all3 long axes")
print("c/s -> old normal axis:", axis)
for r in records:
    print(r["old_normal_axis"], r["alpha_coefficient"], r["radical_coefficient"], r["B_T_modtheta"])
