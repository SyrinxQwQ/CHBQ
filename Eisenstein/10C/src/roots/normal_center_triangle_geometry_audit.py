#!/usr/bin/env python3
"""Additional independent coverage check for the 110 perturbed cone fans.

The candidate-cone continuity test alone would not exclude a mirror
outside the original enumeration ball.  This verifies every perturbed
vertex remains strictly inside that same ball.  Convexity then covers
the whole fan, and exact source-mirror checks justify the collapsed
ordinary detours used only to calculate long linking numbers.
"""

from pathlib import Path
import argparse, itertools, json
import numpy as np
import sympy as sp

D = Path(__file__).resolve().parent
Q = D.parent
pa = argparse.ArgumentParser()
pa.add_argument("--refined-gauge", action="store_true")
args = pa.parse_args()
raw = np.load(Q / "chart/relative11_model.npz")
R = np.array(raw["integer_basis_coords"], dtype=np.int64)
s = np.array([[1, -1], [0, 1]], dtype=np.int64)
S = s
for _ in range(4):
    S = np.kron(S, s)
B = (S + S.T)[:22, :22]
Om = np.kron(np.eye(11, dtype=np.int64), np.array([[0, -1], [1, -1]], dtype=np.int64))
Bo = B @ Om
I = np.eye(22, dtype=np.int64)
p = np.array(
    json.loads((Q / "relations/marked_kernel_fermat.json").read_text())[
        "fermat_period_real_vector"
    ],
    dtype=np.int64,
)
den = 319**20
v = np.array([319 ** (j // 2) if j % 2 == 0 else 0 for j in range(22)], dtype=object)
tag = "normal_center"
if args.refined_gauge:
    w = np.array(
        [319 ** (j // 2) * ((j // 2) + 1 if j % 2 == 0 else (j // 2) ** 2 + 17) for j in range(22)],
        dtype=object,
    )
    v = 319**60 * v + w
    den = 319**80
    tag = "normal_geometry"


def H(x, y):
    b0 = int(x @ B @ y)
    b1 = int(x @ Bo @ y)
    return (b0 - b1, -b0 - 2 * b1)


def norm(z):
    return z[0] * z[0] - z[0] * z[1] + z[1] * z[1]


def plane(z):
    return (2 * z[0] - z[1], z[1])


def zero_on_segment(a, b):
    a, b = plane(a), plane(b)
    return a[0] * b[1] - a[1] * b[0] == 0 and a[0] * b[0] + a[1] * b[1] <= 0


feet = []
for i in range(16):
    r = R[:, 2 * i]
    t = R[:, 2 * i + 1]
    ha = r @ B - r @ Bo
    hb = -r @ B - 2 * r @ Bo
    feet.append(3 * I - np.outer(r, ha) - np.outer(t, hb))
types = json.loads((D / "normal_center_hl_triangles.json").read_text())["types"]
data = {}
for rec in types:
    labels = rec["HL_representative"]
    C = sp.Matrix(np.column_stack([R[:, 2 * (a - 1) + j] for a in labels for j in range(2)]))
    Pq = sp.eye(22) - C * (C.T * sp.Matrix(B) * C).inv() * C.T * sp.Matrix(B)
    L = int(sp.ilcm(3, *[z.q for z in Pq]))
    qmat = np.array(L * Pq, dtype=np.int64)
    mats = [L * I, qmat, *[(L // 3) * feet[a - 1] for a in labels]]
    roots = np.array(
        next(x for x in rec["enumerations"] if x["norm"] == 3)["roots_T"], dtype=np.int64
    ).reshape(-1, 22)
    data[tuple(rec["type"])] = (rec, mats, roots, L)
records = []
for tr in json.loads((D / "normal_center_hl_symmetry.json").read_text())["transports"]:
    rec, mats, roots, L = data[tuple(tr["type"])]
    M = np.array(tr["isometry_real_matrix"], dtype=np.int64)
    J = np.linalg.matrix_power(Om, (-tr["point_phase_index"]) % 3) @ M
    assert np.array_equal(J @ p, p)
    pp = den * p.astype(object) + J @ v
    verts = [mat @ pp for mat in mats]
    c = np.array(rec["center_T"], dtype=np.int64).reshape(22)
    cc = H(c, c)[0]
    assert H(c, c)[1] == 0 and cc < 0
    rad = sp.Rational(rec["radius_bound"])
    margins = []
    for z in verts:
        zz = H(z, z)
        assert zz[1] == 0 and zz[0] < 0
        margin = (int(rad.p) + int(rad.q)) * cc * zz[0] - int(rad.q) * norm(H(c, z))
        assert margin > 0
        margins.append(str(margin))
    # The ball boundary margin is now strict at all five perturbed vertices.
    # Pairings of p/foot/q stay real negative because they are orthogonal
    # projections onto a positive rank-three subspace.
    for foot in verts[2:]:
        for a, b in [(verts[0], foot), (foot, verts[1]), (verts[0], verts[1])]:
            z = H(a, b)
            assert z[1] == 0 and z[0] < 0
    # All source norm-three mirrors which could meet these corridors were
    # already enumerated.  The endpoint lies only on its intended mirror.
    for i, foot in enumerate(verts[2:]):
        expected = rec["HL_representative"][i] - 1
        r = R[:, 2 * expected]
        own = []
        for j, u in enumerate(roots):
            if zero_on_segment(H(u, verts[0]), H(u, foot)):
                assert H(u, foot) == (0, 0)
                # Same Eisenstein line: the two real root planes have rank two.
                rank = sp.Matrix(np.column_stack([r, Om @ r, u, Om @ u])).rank()
                assert rank == 2
                own.append(j)
        assert len(own) == 1
    records.append(
        {
            "HL_labels": tr["HL_labels"],
            "type": tr["type"],
            "all_five_vertices_strictly_inside_original_enumeration_ball": True,
            "strict_integer_ball_margins": margins,
            "three_negative_real_projection_triangles": True,
            "all_source_tails_meet_only_their_own_norm3_endpoint": True,
        }
    )
out = {
    "verified": True,
    "ordered_triangle_count": len(records),
    "records": records,
    "scope": "Completes the finite-candidate coverage argument at the actual common microdisplacement. Together with the exact polygon no-long-zero checks, permits arbitrarily small genuine positive detours at each source root foot.",
}
assert len(records) == 110
(D / f"{tag}_triangle_geometry_audit.json").write_text(json.dumps(out, indent=2) + "\n")
print(
    "PASS all550 perturbed vertices in their original exact balls;330 real cone fans;330 source tails with only the intended norm3 endpoint."
)
