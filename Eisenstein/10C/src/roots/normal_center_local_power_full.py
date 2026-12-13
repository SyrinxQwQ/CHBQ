#!/usr/bin/env python3
"""All valid local power-cell normal values on the177144 marked objects.

The complete120-pair certificate proves every standard HL stem and foot
is regular for every inherited long mirror. Thus the local models apply
at the actual chosen feet, not merely at an unspecified generic point.
"""

from pathlib import Path
import itertools, json, sys
from fractions import Fraction
import numpy as np

D = Path(__file__).resolve().parent
Q = D.parent
raw = np.load(Q / "chart/relative11_model.npz")
R = raw["integer_basis_coords"].astype(np.int64)
states = raw["states"].copy()
states[[0, 27050]] = states[[27050, 0]]
alpha = states[0]
zeta = np.array([0, 0, 0, 0, 0, 1, 2, 0, 0, 2, 1])
pk = 3 ** np.arange(11, dtype=np.int64)
state_by_key = np.full(3**11, -1, dtype=np.int64)
state_by_key[states @ pk] = np.arange(len(states))
axis = {
    int(k): v
    for k, v in json.loads((D / "normal_center_axis_calibration.json").read_text())[
        "normal_axis_by_c_over_s"
    ].items()
}
full = json.loads((D / "normal_center_pair_full_refined.json").read_text())
assert full["verified_pair_types"] == 120
assert all(
    x["polygon_audit"]["all_vertices_and_segments_avoid_long_mirrors"] for x in full["records"]
)
s = np.array([[1, -1], [0, 1]], dtype=np.int64)
S = s
for _ in range(4):
    S = np.kron(S, s)
B = (S + S.T)[:22, :22]
O = np.kron(np.eye(11, dtype=np.int64), np.array([[0, -1], [1, -1]], dtype=np.int64))
I = np.eye(22, dtype=np.int64)
gens = []
feet = []
for j in range(16):
    r = R[:, 2 * j]
    t = R[:, 2 * j + 1]
    g = (I - np.outer(t, t @ B)) @ (I - np.outer(r, r @ B))
    gens.append(g)
    ha = r @ B - r @ B @ O
    hb = -r @ B - 2 * r @ B @ O
    K = 3 * I - np.outer(r, ha) - np.outer(t, hb)
    feet.append(K)
    assert np.array_equal(g @ K, K)


def modm(g):
    return (g[0::2, 0::2] + g[1::2, 0::2]) % 3


g3 = np.array([modm(g) for g in gens])
assert all(np.array_equal(g @ zeta % 3, zeta) for g in g3)
# Reverse source words begin with -b and end with +a. The first and last
# tails are therefore the original b and a standard tails, respectively.
covered = set()
for rec in full["records"]:
    a, b = rec["HL_labels"]
    word = rec["original_word"]
    rev = word[::-1]
    assert rev[0] == -b and rev[-1] == a
    prefix = I.copy()
    for letter in rev[:-1]:
        prefix = prefix @ np.linalg.matrix_power(gens[abs(letter) - 1], 2 if letter > 0 else 1)
    assert np.array_equal(prefix @ feet[a - 1], feet[a - 1]) and np.array_equal(
        prefix @ np.linalg.matrix_power(gens[a - 1], 2), I
    )
    covered.update([a, b])
assert covered == set(range(1, 17))
normal = np.zeros((16, len(states)), dtype=np.uint8)
orders = np.full_like(normal, 3)
special_records = []
for j in range(16):
    fixed = np.all((states @ g3[j].T) % 3 == states, axis=1)
    orders[j, fixed] = 2
    delta = (R[0::2, 2 * j] + R[1::2, 2 * j]) % 3
    for sign in [1, -1]:
        for c in range(3):
            eta = (sign * delta + c * zeta) % 3
            index = int(state_by_key[eta @ pk])
            assert index >= 0 and fixed[index]
            orders[j, index] = 1
            family = (-c) % 3
            missing = axis[family]
            normal[j, index] = 7 ^ (1 << (missing - 1))
            special_records.append(
                {
                    "HL_label": j + 1,
                    "mark": index,
                    "relative_class": eta.tolist(),
                    "relative_family": family,
                    "omitted_normal_axis": missing,
                    "normal_mask": int(normal[j, index]),
                }
            )
assert np.count_nonzero(normal) == 96
# Ordinary square and moving cube records in the earlier certificate
# must agree exactly with this complete classification.
old = json.loads((D / "normal_center_power_cells_814311.json").read_text())
for r in old["cells"]:
    j = r["HL_label"] - 1
    k = r["mark"]
    assert orders[j, k] == r["power"] and normal[j, k] == 0
# New provenance records provide independent based special tests.
proof = json.loads((Q / "chart/seed12_matching/special_local_provenance.json").read_text())
special_checks = []
for target in proof["targets"]:
    for c in target["two_cells"]:
        if c["kind"] < 248:
            continue
        word = c["original_word"]
        label = word[0]
        assert word == [label] * len(word)
        assert int(orders[label - 1, c["mark"]]) == len(word)
        if len(word) == 1:
            W = np.eye(11, dtype=np.int64)
            for x in c["base_to_cell_word"]:
                W = W @ np.linalg.matrix_power(g3[abs(x) - 1], 1 if x > 0 else 2) % 3
            eta = states[c["mark"]]
            assert np.array_equal(W @ eta % 3, alpha)
            d = (R[0::2, 2 * (label - 1)] + R[1::2, 2 * (label - 1)]) % 3
            u = W @ d % 3
            matches = [
                (sg, k)
                for sg in [1, -1]
                for k in range(3)
                if np.array_equal(u, (sg * alpha + k * zeta) % 3)
            ]
            assert len(matches) == 1
            sg, k = matches[0]
            family = (sg * k) % 3
            bit = 7 ^ (1 << (axis[family] - 1))
            assert bit == int(normal[label - 1, c["mark"]])
            special_checks.append(
                {
                    "SLP_target": target["SLP_word"],
                    "cell_id": c["cell_id"],
                    "HL_label": label,
                    "mark": c["mark"],
                    "normal_mask": bit,
                    "normal_bits": [(bit >> i) & 1 for i in range(3)],
                }
            )
out = {
    "states": len(states),
    "HL_generators": 16,
    "standard_stems_and_feet_all_long_regular": True,
    "actual_geometry_source": "normal_center_pair_full_refined.json; all120 full T-norm6 closed-path candidate sets",
    "normal_values": "ordinary square000; moving cube000; special onefold complementary pair of the c/s-calibrated normal axis",
    "valid_power_counts": {str(k): int(np.count_nonzero(orders == k)) for k in [1, 2, 3]},
    "special_cells": special_records,
    "based_special_provenance_checks": special_checks,
    "scope": "Complete normal values for the valid local1/2/3 power-cell family on all177144 objects. The special value is the L3+L1/S4xS2 local Coxeter normal relation, not a claimed global inertia injection.",
}
# One independent integral-lattice check of the new special relation.
# Here the two supporting ambient normal axes are read directly in N,
# rather than inferred from the preceding relative-family formula.
sys.path.insert(0, str(Q / "root_orbits"))
import root_invariants as e

cal = json.loads((D / "normal_center_axis_calibration.json").read_text())
F = [[e.E(Fraction(*z[0]), Fraction(*z[1])) for z in row] for row in cal["T_to_final_N_Qomega"]]
t = next(t for t in proof["targets"] if t["SLP_word"] == 436639)
c = next(c for c in t["two_cells"] if c["original_word"] == [13] and c["mark"] == 5027)
W = I.astype(object)
for x in c["base_to_cell_word"]:
    W = W @ np.linalg.matrix_power(gens[abs(x) - 1].astype(object), 1 if x > 0 else 2)
ur = W @ R[:, 24]
ut = [e.E(int(a), int(b)) for a, b in ur.reshape(11, 2)]
un = [sum((x * y for x, y in zip(row, ut)), e.ZERO) for row in F]
assert all(x.integral() for x in un) and e.h(un, un, e.G) == e.E(3)
assert all((e.h(un, x, e.G) / 3).integral() for x in e.ee)
d = [e.modtheta(un[3 * i]) for i in range(3)]
support = sum((1 << i) for i, x in enumerate(d) if x)
assert support == 3
out["independent_special436639_integral_N_check"] = {
    "root_N": [[int(x.a), int(x.b)] for x in un],
    "discriminant_support_coordinates": d,
    "normal_mask": support,
    "norm": 3,
    "pairing_ideal": "3E",
}
(D / "normal_center_local_power_full.json").write_text(json.dumps(out, indent=2) + "\n")
np.savez_compressed(
    D / "normal_center_local_power_full.npz", normal_bits=normal, valid_power=orders
)
print("PASS complete local powers", out["valid_power_counts"], "special checks", special_checks)
