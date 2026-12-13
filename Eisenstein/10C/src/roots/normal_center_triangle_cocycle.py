#!/usr/bin/env python3
"""Actual long linking numbers of selected marked HL triangle cells.

Use the common rational Fermat gauge.  For long linking, a sufficiently
small ordinary triflection detour contracts to its root foot whenever
that foot misses the long arrangement.  This gives an exact rational
polygon.  Complete norm-six mirror enumeration, six normal-plane ball
covers, and a uniform rational perturbation margin justify the candidate
list; no matrix identity is used as a replacement for a geometric cell.
"""

from pathlib import Path
from collections import Counter
import argparse, itertools, json, time
import numpy as np
import sympy as sp

D = Path(__file__).resolve().parent
Q = D.parent
pa = argparse.ArgumentParser()
pa.add_argument("--target", type=int, default=814311)
pa.add_argument("--all-source", action="store_true")
pa.add_argument("--refined-gauge", action="store_true")
args = pa.parse_args()
started = time.time()
raw = np.load(Q / "chart/relative11_model.npz")
R = np.array(raw["integer_basis_coords"], dtype=np.int64)
s = np.array([[1, -1], [0, 1]], dtype=np.int64)
S = s
for _ in range(4):
    S = np.kron(S, s)
B = (S + S.T)[:22, :22]
Om = np.kron(np.eye(11, dtype=np.int64), np.array([[0, -1], [1, -1]], dtype=np.int64))
I = np.eye(22, dtype=np.int64)
Bo = B @ Om
units = [I, Om, Om @ Om, -I, -Om, -Om @ Om]
p = np.array(
    json.loads((Q / "relations/marked_kernel_fermat.json").read_text())[
        "fermat_period_real_vector"
    ],
    dtype=np.int64,
)
base = 319
den = base**20
v = np.array([base ** (j // 2) if j % 2 == 0 else 0 for j in range(22)], dtype=object)
gauge_tag = "normal_center"
gauge_label = "p_F+319^-20*(1,319,...,319^10)"
if args.refined_gauge:
    w = np.array(
        [
            base ** (j // 2) * ((j // 2) + 1 if j % 2 == 0 else (j // 2) ** 2 + 17)
            for j in range(22)
        ],
        dtype=object,
    )
    v = base**60 * v + w
    den = base**80
    gauge_tag = "normal_geometry"
    gauge_label = "p_F+319^-20*v+319^-80*w;v_j=319^j;w_j=319^j*((j+1)+omega*(j^2+17))"
zeta = np.array([0, 0, 0, 0, 0, 1, 2, 0, 0, 2, 1], dtype=np.int64)
powers = 3 ** np.arange(11, dtype=np.int64)
states = raw["states"].copy()
states[[0, 27050]] = states[[27050, 0]]
alpha = states[0]
rawgens = []
feet = []
for i in range(16):
    r = R[:, 2 * i]
    t = R[:, 2 * i + 1]
    g = (I - np.outer(t, t @ B)) @ (I - np.outer(r, r @ B))
    assert np.array_equal(g @ g @ g, I)
    rawgens.append(g)
    ha = r @ B - r @ Bo
    hb = -r @ B - 2 * r @ Bo
    K = 3 * I - np.outer(r, ha) - np.outer(t, hb)
    feet.append(K)
    assert np.array_equal(K @ g, K)
rawgens = np.array(rawgens)
feet = np.array(feet)
types = json.loads((D / "normal_center_hl_triangles.json").read_text())["types"]
sym = json.loads((D / "normal_center_hl_symmetry.json").read_text())["transports"]
sym = {tuple(x["HL_labels"]): x for x in sym}
proof = json.loads((Q / "chart/seed12_matching/selected_central_provenance.json").read_text())
target = next(t for t in proof["targets"] if t["SLP_word"] == args.target)
cells = [c for c in target["two_cells"] if 120 <= c["kind"] < 230]


def canon(x):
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
    for j, (A, C) in enumerate(opts[1:], 1):
        mask = (A < lo) | ((A == lo) & (C < hi))
        best[mask] = j
        lo[mask] = A[mask]
        hi[mask] = C[mask]
    y = np.empty_like(x)
    for j in range(6):
        idx = np.flatnonzero(best == j)
        A = a[idx]
        C = b[idx]
        E, F = [(A, C), (-C, A - C), (C - A, -A), (-A, -C), (C, C - A), (A - C, A)][j]
        y[idx, 0::2] = E
        y[idx, 1::2] = F
    return np.unique(y, axis=0)


def reduce_matrix(M):
    out = (M[0::2, 0::2] + M[1::2, 0::2]) % 3
    assert np.array_equal((M[0::2, 1::2] + M[1::2, 1::2]) % 3, out)
    return out


def wordmat(word):
    W = I.copy()
    for x in word:
        W = W @ np.linalg.matrix_power(rawgens[abs(x) - 1], 1 if x > 0 else 2)
    return W


def relator(labels):
    a, b, c = labels
    return [c, b, a, c, -b, -c, -a, -b]


def polygon(labels, pbar):
    prefix = I.copy()
    points = []
    prefixes = []
    for x in relator(labels)[::-1]:
        i = abs(x) - 1
        P = prefix.copy()
        points.extend([3 * (P @ pbar), P @ feet[i] @ pbar])
        # Positive geometric meridians have omega eigenvalue.  Source words
        # use the opposite multiplication, so reverse the whole source word.
        prefix = P @ np.linalg.matrix_power(rawgens[i], 2 if x > 0 else 1)
        prefixes.append((i, P, prefix.copy()))
    assert np.array_equal(prefix, I)
    return np.column_stack(points), prefixes


def link(rows, points):
    if not len(rows):
        return [], []
    X = (3 * (rows @ B)) @ points
    Y = (-rows @ B - 2 * (rows @ Bo)) @ points
    zero = (X == 0) & (Y == 0)
    assert not np.any(zero), ("a polygon vertex lies on a long mirror", np.argwhere(zero).tolist())
    forbidden = set()
    for a, b in zip(X.flat, Y.flat):
        if a and b % a == 0:
            forbidden.add(int(b // a))
    k = next(j for j in itertools.count(1) if j not in forbidden)
    height = Y - k * X
    assert np.all(height != 0)
    w = np.zeros(len(rows), dtype=np.int64)
    clear = []
    for j in range(points.shape[1]):
        jj = (j + 1) % points.shape[1]
        cr = X[:, j] * Y[:, jj] - Y[:, j] * X[:, jj]
        dt = X[:, j] * X[:, jj] + Y[:, j] * Y[:, jj]
        bad = (cr == 0) & (dt <= 0)
        assert not np.any(bad), (
            "long mirror crosses a geodesic tail",
            j,
            np.flatnonzero(bad).tolist(),
        )
        w += ((height[:, j] < 0) & (height[:, jj] > 0) & (cr > 0)).astype(np.int64)
        w -= ((height[:, jj] < 0) & (height[:, j] > 0) & (cr < 0)).astype(np.int64)
        clear.append(int(np.count_nonzero(cr == 0)))
    return w.tolist(), {
        "ray_slope": k,
        "segment_count": points.shape[1],
        "all_vertices_and_segments_avoid_long_mirrors": True,
        "collinear_nonzero_segments": clear,
    }


prepared = {}
for rec in types:
    typ = tuple(rec["type"])
    labels = rec["HL_representative"]
    en = next(x for x in rec["enumerations"] if x["norm"] == 6)
    stored = np.array(en["roots_T"], dtype=np.int64).reshape(-1, 22)
    _, prefixes = polygon(labels, p.astype(object))
    allrows = []
    foot_hits = {t["root_label"] - 1: stored[t["hits"]] for t in en["triangles"]}
    for i, P, Next in prefixes:
        rows = foot_hits[i]
        allrows.extend([rows @ P.T, rows @ Next.T])
    rows = canon(np.concatenate(allrows))
    classes = (rows[:, 0::2] + rows[:, 1::2]) % 3
    keys = classes @ powers
    lookup = {}
    for i, key in enumerate(keys):
        lookup.setdefault(int(key), []).append(i)
    # The residual q lies in the common orthogonal complement.  All
    # denominators are cleared once for the separation certificate.
    C = sp.Matrix(np.column_stack([R[:, 2 * (a - 1) + j] for a in labels for j in range(2)]))
    Pq = sp.eye(22) - C * (C.T * sp.Matrix(B) * C).inv() * C.T * sp.Matrix(B)
    L = int(sp.ilcm(3, *[z.q for z in Pq]))
    qmat = np.array(L * Pq, dtype=np.int64)
    mats = [L * I, qmat, *[(L // 3) * feet[a - 1] for a in labels]]
    U = np.array(rec["LLL_rows"], dtype=object)
    coord = np.array(rec["coordinate_bounds"], dtype=object)
    bounds = coord @ np.abs(U)
    coeff = np.stack([3 * B, -B - 2 * Bo], axis=0)
    old = [m @ p for m in mats]
    M0 = max(int(bounds @ np.abs(coeff[k] @ z)) for k in range(2) for z in old)
    assert M0 > 0
    prepared[typ] = dict(
        rec=rec,
        labels=labels,
        rows=rows,
        lookup=lookup,
        mats=mats,
        bounds=bounds,
        coeff=coeff,
        M0=M0,
    )
    print(
        "Prepared",
        typ,
        "complete fan candidates",
        len(rows),
        "enumerated ball roots",
        en["root_count"],
        flush=True,
    )

if args.all_source:
    state_lookup = {int(a @ powers): i for i, a in enumerate(states)}
    family_codes = [3, 1, 2]  # families0,1,2 are normal axes nu3,nu1,nu2
    all_codes = np.zeros((110, len(states)), dtype=np.uint8)
    records = []
    for number, (labels, tr) in enumerate(sorted(sym.items())):
        typ = tuple(tr["type"])
        obj = prepared[typ]
        rows = obj["rows"]
        M = np.array(tr["isometry_real_matrix"], dtype=np.int64)
        Minv = np.array(sp.Matrix(M).inv(), dtype=np.int64)
        assert np.array_equal(M @ Minv, I)
        phase = tr["point_phase_index"]
        assert phase < 3
        J = np.linalg.matrix_power(Om, (-phase) % 3) @ M
        assert np.array_equal(J @ p, p)
        vnew = J @ v
        pbar = den * p.astype(object) + vnew
        Cmax = max(
            int(obj["bounds"] @ np.abs(obj["coeff"][k] @ (mat @ vnew)))
            for k in range(2)
            for mat in obj["mats"]
        )
        assert 6 * obj["M0"] * Cmax < den
        points, _ = polygon(obj["labels"], pbar)
        values, audit = link(rows, points)
        values = np.array(values, dtype=np.int64)
        nz = np.flatnonzero(values)
        originals = rows[nz] @ Minv.T
        for u, value in zip(originals, values[nz]):
            uv = (u[0::2] + u[1::2]) % 3
            for sign in [1, -1]:
                for c in range(3):
                    eta = (sign * uv + c * zeta) % 3
                    idx = state_lookup.get(int(eta @ powers))
                    assert idx is not None
                    if value & 1:
                        all_codes[number, idx] ^= family_codes[(-c) % 3]
        nonzero_marks = np.flatnonzero(all_codes[number])
        record = {
            "source_kind": 120 + number,
            "source_labels": list(labels),
            "type": list(typ),
            "complete_fan_candidate_count": len(rows),
            "nonzero_long_winding_count": len(nz),
            "nonzero_long_roots_T": originals.reshape(-1, 11, 2).tolist(),
            "nonzero_long_windings": values[nz].tolist(),
            "nonzero_mark_count": len(nonzero_marks),
            "nonzero_mark_histogram": {
                str(c): int(np.count_nonzero(all_codes[number] == c)) for c in [1, 2, 3]
            },
            "polygon_audit": audit,
            "complete_candidate_margin": {"M0": obj["M0"], "C": Cmax, "epsilon_denominator": den},
        }
        records.append(record)
        (D / f"{gauge_tag}_all_triangles.json").write_text(
            json.dumps(
                {
                    "completed": len(records),
                    "total": 110,
                    "source_kind_offset": 120,
                    "common_gauge": gauge_label,
                    "central_code_convention": "nu1=1,nu2=2,nu3=3; relative families0,1,2 map to3,1,2.",
                    "records": records,
                    "seconds": time.time() - started,
                },
                indent=2,
            )
            + "\n"
        )
        np.savez_compressed(
            D / f"{gauge_tag}_all_triangles.npz",
            central_codes=all_codes[: len(records)],
            source_kinds=np.arange(120, 120 + len(records)),
            base_mark=alpha,
            radical=zeta,
        )
        print(
            "ALL TRIANGLE",
            number + 1,
            "/110",
            "labels",
            labels,
            "nonzero mirrors",
            len(nz),
            "nonzero marks",
            len(nonzero_marks),
            "seconds",
            round(time.time() - started, 2),
            flush=True,
        )
    # Recheck all200 independently traced target cells against the whole
    # marked cochain and its already recorded transported-frame answer.
    previous = json.loads((D / f"normal_center_triangle_cocycle_{args.target}.json").read_text())
    total_code = 0
    for c in previous["cells"]:
        code = 0
        for family, bit in enumerate(c["normal_parities_by_base_relative_radical_family"]):
            if bit:
                code ^= family_codes[family]
        assert int(all_codes[c["kind"] - 120, c["mark"]]) == code
        total_code ^= code
    print(
        "PASS all110 triangle relations at all177144 markings;200-cell independent agreement; total",
        total_code,
        flush=True,
    )
    raise SystemExit(0)

out = []
total = np.zeros(3, dtype=np.int64)
for number, cell in enumerate(cells):
    labels = tuple(sorted(set(map(abs, cell["original_word"]))))
    tr = sym[labels]
    typ = tuple(tr["type"])
    obj = prepared[typ]
    assert cell["original_word"] == relator(labels)
    M = np.array(tr["isometry_real_matrix"], dtype=np.int64)
    phase = tr["point_phase_index"]
    assert phase < 3
    Minv = np.array(sp.Matrix(M).inv(), dtype=np.int64)
    assert np.array_equal(M @ Minv, I)
    J = np.linalg.matrix_power(Om, (-phase) % 3) @ M
    assert np.array_equal(J @ p, p)
    vnew = J @ v
    pbar = den * p.astype(object) + vnew
    eta = states[cell["mark"]]
    neweta = reduce_matrix(M) @ eta % 3
    selected = set()
    for sign in [1, -1]:
        for c in range(3):
            selected.update(obj["lookup"].get(int(((sign * neweta + c * zeta) % 3) @ powers), []))
    selected = sorted(selected)
    rows = obj["rows"][selected]
    # A convex hull of integral planar points of coordinate size <=M0
    # missing zero has distance >=1/(3*M0).  Each coordinate moves by
    # at most epsilon*C. Thus 6*M0*C<den preserves all exclusions.
    Cmax = max(
        int(obj["bounds"] @ np.abs(obj["coeff"][k] @ (mat @ vnew)))
        for k in range(2)
        for mat in obj["mats"]
    )
    assert 6 * obj["M0"] * Cmax < den
    points, _ = polygon(obj["labels"], pbar)
    values, audit = link(rows, points)
    W = wordmat(cell["base_to_cell_word"])
    assert np.array_equal(reduce_matrix(W) @ eta % 3, alpha)
    details = []
    bits = np.zeros(3, dtype=np.int64)
    for row, value in zip(rows, values):
        original = Minv @ row
        baseu = W @ original
        uv = (baseu[0::2] + baseu[1::2]) % 3
        matches = [
            (sign, c)
            for sign in [1, -1]
            for c in range(3)
            if np.array_equal(uv, (sign * alpha + c * zeta) % 3)
        ]
        assert len(matches) == 1
        sign, c = matches[0]
        family = (sign * c) % 3
        bits[family] ^= value & 1
        if value:
            details.append(
                {
                    "root_T": original.reshape(11, 2).tolist(),
                    "winding": value,
                    "transported_root_T": baseu.reshape(11, 2).tolist(),
                    "base_relative_radical_family": family,
                }
            )
    total ^= bits
    out.append(
        {
            "cell_id": cell["cell_id"],
            "kind": cell["kind"],
            "mark": cell["mark"],
            "source_labels": list(labels),
            "type": list(typ),
            "candidate_long_mirrors": len(rows),
            "nonzero_windings": details,
            "normal_parities_by_base_relative_radical_family": bits.tolist(),
            "polygon_audit": audit,
            "complete_candidate_margin": {
                "M0": obj["M0"],
                "C": Cmax,
                "epsilon_denominator": den,
                "six_M0_C_less_than_epsilon_denominator": True,
            },
        }
    )
    if number % 20 == 0 or number + 1 == len(cells):
        print(
            "CELL",
            number + 1,
            "/",
            len(cells),
            "kind",
            cell["kind"],
            "mark",
            cell["mark"],
            "candidates",
            len(rows),
            "nonzero",
            len(details),
            "bits",
            bits.tolist(),
            "running",
            total.tolist(),
            flush=True,
        )
    result = {
        "SLP_target": args.target,
        "verified_cells": len(out),
        "total_triangle_cells": len(cells),
        "common_gauge": gauge_label,
        "base_mark": alpha.tolist(),
        "base_radical_generator": zeta.tolist(),
        "family_definition": "u mod theta = sign*(alpha + family*zeta); family=0,1,2. Normal nu labels require the independent S3 calibration.",
        "triangle_normal_parity_sum_by_relative_family": total.tolist(),
        "cells": out,
        "seconds": time.time() - started,
        "scope": "Actual closed positive-geometric ball paths with source words executed in reverse. Complete long divisor linking for the listed triangle cells; no assertion yet about the other TC cells or the global central extension.",
    }
    (D / f"{gauge_tag}_triangle_cocycle_{args.target}.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
print(
    "PASS",
    len(out),
    "triangle cells; total family parity",
    total.tolist(),
    "seconds",
    time.time() - started,
    flush=True,
)
