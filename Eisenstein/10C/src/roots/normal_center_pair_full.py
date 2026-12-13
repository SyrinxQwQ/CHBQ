#!/usr/bin/env python3
"""Complete120-pair normal cochain on all177144 relative states.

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
from fractions import Fraction
import numpy as np
import sympy as sp

D = Path(__file__).resolve().parent
Q = D.parent
pa = argparse.ArgumentParser()
pa.add_argument("--target", type=int, default=814311)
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
selected_cells = [c for c in target["two_cells"] if c["kind"] < 120]
cells = []
for kind, (a, b) in enumerate(itertools.combinations(range(1, 17), 2)):
    i, j = a - 1, b - 1
    word = [a, b, a, -b, -a, -b] if (i & j) == i else [a, b, -a, -b]
    cells.append({"kind": kind, "original_word": word})
assert len(cells) == 120
if args.refined_gauge:
    w = np.array(
        [
            base ** (j // 2) * ((j // 2 + 1) if j % 2 == 0 else ((j // 2) ** 2 + 17))
            for j in range(22)
        ],
        dtype=object,
    )
    v = base**60 * v + w
    den = base**80
orthtypes = json.loads((D / "normal_center_hl_orthopairs.json").read_text())["types"]
fermat = json.loads((Q / "relations/marked_kernel_fermat.json").read_text())
delta = np.array(fermat["delta_integral_matrices"], dtype=np.int64)
symall = json.loads((D / "normal_center_hl_symmetry.json").read_text())
perms = {
    tuple(x["bit_permutation"]): np.array(x["real_matrix"], dtype=np.int64)
    for x in symall["tensor_permutations"]
}
axis = {
    int(k): v
    for k, v in json.loads((D / "normal_center_axis_calibration.json").read_text())[
        "normal_axis_by_c_over_s"
    ].items()
}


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


def phase(x, y):
    return next(k for k, u in enumerate(units) if np.array_equal(u @ x, y))


def relator(labels):
    a, b = labels
    i, j = a - 1, b - 1
    return [a, b, a, -b, -a, -b] if (i & j) == i else [a, b, -a, -b]


def polygon(word, pbar):
    prefix = I.copy()
    points = []
    prefixes = []
    for x in word[::-1]:
        i = abs(x) - 1
        P = prefix.copy()
        points.extend([3 * (P @ pbar), P @ feet[i] @ pbar])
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


def hermitian_pair(x, y):
    a = x @ B @ y
    b = x @ Bo @ y
    return a - b, -a - 2 * b


def norm_e(z):
    a, b = z
    return a * a - a * b + b * b


def certify_shifted_ball(obj, pbar):
    """Do not infer completeness merely from the unperturbed ball."""
    c = np.array(obj["rec"]["center_T"], dtype=object).reshape(22)
    cc, ci = hermitian_pair(c, c)
    assert ci == 0 and cc < 0
    radius = Fraction(obj["rec"]["radius_bound"])
    margins = []
    for mat in obj["mats"]:
        x = mat @ pbar
        xx, xi = hermitian_pair(x, x)
        assert xi == 0 and xx < 0
        margin = (1 + radius) * cc * xx - norm_e(hermitian_pair(c, x))
        assert margin > 0
        margins.append(margin)
    return {
        "all_shifted_vertices_strictly_inside_original_enumeration_ball": True,
        "minimum_positive_margin": str(min(margins)),
    }


trirecs = {tuple(x["type"]): x for x in types}
ortrecs = {tuple(x["type"]): x for x in orthtypes}
transports = {}
for labels in sorted(set(tuple(sorted(set(map(abs, c["original_word"])))) for c in cells)):
    a, b = labels
    i, j = a - 1, b - 1
    if (i & j) == i:
        options = [x for labs, x in sym.items() if set(labels) <= set(labs)]
        tr = min(
            options,
            key=lambda x: next(
                en["root_count"]
                for en in trirecs[tuple(x["type"])]["enumerations"]
                if en["norm"] == 6
            ),
        )
        M = np.array(tr["isometry_real_matrix"], dtype=np.int64)
        ph = tr["point_phase_index"]
        rec = trirecs[tuple(tr["type"])]
        kind = "comparable"
        lm = dict(zip(tr["HL_labels"], tr["target_HL_labels"]))
        newlabs = [lm[a], lm[b]]
    else:
        common = i & j
        A = [k for k in range(4) if (i & ~j) >> k & 1]
        C = [k for k in range(4) if (j & ~i) >> k & 1]
        swap = len(A) > len(C)
        if swap:
            A, C = C, A
        aa, bb = len(A), len(C)
        rest = [k for k in range(4) if k not in A + C]
        order = A + C + rest
        pi = [order.index(k) for k in range(4)]
        shift = I.copy()
        for bit in range(4):
            if common >> bit & 1:
                shift = shift @ np.linalg.matrix_power(delta[4 - bit], 2)
        M = perms[tuple(pi)] @ shift
        ph = phase(p, M @ p)
        rec = ortrecs[(aa, bb)]
        kind = "orthogonal"
        newlabs = rec["HL_representative"][::-1] if swap else rec["HL_representative"]
        lm = {a: newlabs[0], b: newlabs[1]}
    assert np.array_equal(M.T @ B @ M, B) and np.array_equal(M @ Om, Om @ M) and ph < 3
    for old, new in zip(labels, newlabs):
        phase(R[:, 2 * (new - 1)], M @ R[:, 2 * (old - 1)])
    word = relator(labels)
    newword = [(1 if x > 0 else -1) * lm[abs(x)] for x in word]
    key = (kind, tuple(rec["type"]), tuple(newword))
    transports[labels] = dict(M=M, phase=ph, rec=rec, key=key, word=word, newword=newword)

prepared = {}
for tr in transports.values():
    typ = tr["key"]
    if typ in prepared:
        continue
    rec = tr["rec"]
    labels = rec["HL_representative"]
    en = next(x for x in rec["enumerations"] if x["norm"] == 6)
    stored = np.array(en["roots_T"], dtype=np.int64).reshape(-1, 22)
    _, prefixes = polygon(tr["newword"], p.astype(object))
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

# The unpermuted raw generators fix the radical vector individually.
assert all(np.array_equal(reduce_matrix(g) @ zeta % 3, zeta) for g in rawgens)
state_by_key = np.full(3**11, -1, dtype=np.int64)
state_by_key[states @ powers] = np.arange(len(states))
assert len(states) == 177144
cochain = np.zeros((120, len(states)), dtype=np.uint8)
records = []
nonzero_roots = []
offsets = [0]
stem = "normal_center_pair_full" + ("_refined" if args.refined_gauge else "_original")
for number, cell in enumerate(cells):
    labels = tuple(sorted(set(map(abs, cell["original_word"]))))
    tr = transports[labels]
    obj = prepared[tr["key"]]
    M = tr["M"]
    Minv = np.array(sp.Matrix(M).inv(), dtype=np.int64)
    J = np.linalg.matrix_power(Om, (-tr["phase"]) % 3) @ M
    assert np.array_equal(J @ p, p)
    vnew = J @ v
    pbar = den * p.astype(object) + vnew
    Cmax = max(
        int(obj["bounds"] @ np.abs(obj["coeff"][k] @ (mat @ vnew)))
        for k in range(2)
        for mat in obj["mats"]
    )
    assert 6 * obj["M0"] * Cmax < den
    ball_audit = certify_shifted_ball(obj, pbar)
    points, _ = polygon(tr["newword"], pbar)
    rows = obj["rows"]
    values, audit = link(rows, points)
    values = np.array(values, dtype=np.int64)
    qbar = obj["mats"][1] @ pbar
    frame = [hermitian_pair(qbar, points[:, j]) for j in range(points.shape[1])]
    assert len(set(frame)) == 1 and frame[0][0] < 0 and frame[0][1] == 0
    original = rows @ Minv.T
    uv = (original[:, 0::2] + original[:, 1::2]) % 3
    odd = np.flatnonzero(values % 2)
    for sign in [1, -1]:
        for c in range(3):
            eta = (sign * uv[odd] + c * zeta) % 3
            states_here = state_by_key[eta @ powers]
            assert np.all(states_here >= 0)
            # eta=sign*u+c*zeta => u=sign*eta-sign*c*zeta;
            # hence c'/s'=-c, independently of sign or root-unit representative.
            family = (-c) % 3
            bit = 1 << (axis[family] - 1)
            np.bitwise_xor.at(cochain[number], states_here, np.uint8(bit))
    for ind in np.flatnonzero(values):
        nonzero_roots.append(np.r_[original[ind], values[ind]])
    offsets.append(len(nonzero_roots))
    record = {
        "kind": number,
        "HL_labels": list(labels),
        "original_word": cell["original_word"],
        "representative_word": tr["newword"],
        "candidate_long_mirrors": len(rows),
        "nonzero_integer_winding_mirrors": int(np.count_nonzero(values)),
        "nonzero_marked_cells": int(np.count_nonzero(cochain[number])),
        "marked_value_counts": {
            str(i): int(np.count_nonzero(cochain[number] == i)) for i in range(8)
        },
        "polygon_audit": audit,
        "shifted_ball_audit": ball_audit,
        "six_M0_C_less_than_epsilon_denominator": True,
        "projective_frame_pairing_is_constant_negative_real": True,
    }
    records.append(record)
    print(
        "PAIR",
        number + 1,
        "/120 labels",
        labels,
        "roots",
        len(rows),
        "nonzero winding",
        record["nonzero_integer_winding_mirrors"],
        "nonzero cells",
        record["nonzero_marked_cells"],
        "seconds",
        round(time.time() - started, 2),
        flush=True,
    )
    result = {
        "verified_pair_types": len(records),
        "states": len(states),
        "common_gauge": "pF+319^-20*v+319^-80*w" if args.refined_gauge else "pF+319^-20*v",
        "v_coordinates": "v_j=319^j",
        "w_coordinates": "w_j=319^j*((j+1)+omega*(j^2+17))",
        "normal_axis_calibration": axis,
        "cochain_encoding": "uint8 bits0,1,2 are physical old normals nu1,nu2,nu3; quotient A=(x1+x3,x2+x3)",
        "positive_source_word_execution": "reverse letters, positive omega triflections",
        "root_family_rule": "eta=sign*u+c*zeta contributes old normal axis corresponding to (-c)mod3",
        "records": records,
        "seconds": time.time() - started,
        "scope": "Complete actual long-divisor2-cochain for all120 HL pair source cells and all177144 marked objects. Other relation families and global extension compatibility are separate.",
    }
    (D / (stem + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    if (number + 1) % 10 == 0 or number == 119:
        np.savez_compressed(
            D / (stem + ".npz"),
            normal_bits=cochain,
            nonzero_winding_roots=np.array(nonzero_roots, dtype=np.int64).reshape(-1, 23),
            root_offsets=np.array(offsets, dtype=np.int64),
        )
old = json.loads((D / "normal_center_pair_cocycle_814311.json").read_text())
oldbyid = {c["cell_id"]: c for c in old["cells"]}
for cell in selected_cells:
    oldbits = oldbyid[cell["cell_id"]]["normal_parities_by_base_relative_radical_family"]
    expected = 0
    for family, value in enumerate(oldbits):
        expected ^= int(value) << (axis[family] - 1)
    assert int(cochain[cell["kind"], cell["mark"]]) == expected, (
        "old selected certificate changed",
        cell["cell_id"],
    )
result["all328_previous_selected_cell_values_preserved"] = True
result["nonzero_marked_cells_total"] = int(np.count_nonzero(cochain))
(D / (stem + ".json")).write_text(json.dumps(result, indent=2) + "\n")
print(
    "PASS full120x177144 pair cochain; nonzero cells",
    result["nonzero_marked_cells_total"],
    "old328preserved; seconds",
    time.time() - started,
    flush=True,
)
